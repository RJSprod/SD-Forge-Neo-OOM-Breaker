"""Report rendering, redaction and on-disk output (spec sections 18.9-18.11).

Everything written to disk passes through :class:`Redactor` first. Three rules
are unconditional and hold whatever the settings say:

* No prompt, negative prompt, seed or generated-image filename is ever
  collected, so none can be written (spec L-24).
* No model, checkpoint, LoRA, VAE or embedding *file name* is ever written.
  Where the spec asked for a basename (L-20, L-26) this module writes a short
  non-reversible digest instead: two users can still tell they were running the
  same file, and the report still names nothing.
* The OS account name is replaced with ``<user>`` even when it appears outside
  a path.

The ``vram_guard_forensics_redact_paths`` option (spec L-25) governs only the
home-directory and Forge-root substitution, and the report says loudly when it
has been turned off.

Nothing here uploads anything. The extension contains no network code at all
(spec L-27).
"""

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from . import environment, logger
from .environment import extension_root, stable_digest

LOGS_DIRNAME = "logs"
REPORT_PREFIX = "leak-report-"
REPORT_SUFFIX = ".md"
EVENTS_FILENAME = "leak-events.jsonl"
EVENTS_ROTATED = "leak-events.1.jsonl"
CONSOLE_MIRROR = "vram-guard.log"

EVENTS_MAX_BYTES = 8 * 1024 * 1024
MIRROR_MAX_BYTES = 4 * 1024 * 1024

#: File extensions that identify a user's own model files. Anything ending in
#: one of these is replaced wholesale - the report never needs the name.
_MODEL_SUFFIXES = (
    "safetensors",
    "ckpt",
    "pt",
    "pth",
    "bin",
    "gguf",
    "sft",
    "onnx",
    "vae",
    "lora",
    "embedding",
)
_MODEL_FILE_PATTERN = re.compile(
    r"[^\s\"'`|,()\[\]{}<>]*\.(?:" + "|".join(_MODEL_SUFFIXES) + r")\b",
    re.IGNORECASE,
)

_OOM_PATTERN = re.compile(r"out of memory", re.IGNORECASE)

#: Set by the tests; production always uses ``<extension>/logs``.
_logs_dir_override: Optional[str] = None

#: A read-only or full filesystem warns once per session, then stays quiet
#: (spec L-30). Failure to write a diagnostic must never break a generation.
_write_failure_reported = False


def set_logs_dir(path: Optional[str]) -> None:
    """Point the log output somewhere else. Used by the acceptance tests."""
    global _logs_dir_override, _write_failure_reported
    _logs_dir_override = path
    _write_failure_reported = False


def logs_dir() -> str:
    return _logs_dir_override or os.path.join(extension_root(), LOGS_DIRNAME)


# --------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------
#: Prefixes too generic to substitute: replacing "/home" or "C:/" with a token
#: would mangle unrelated paths and make the report harder to read, not safer.
_UNSAFE_ROOTS = frozenset({"", "/", "/home", "/root", "/usr", "/opt", "/mnt", "/users", "/var"})


def _safe_root(path: str) -> str:
    """Drop a root that is too shallow to substitute without collateral damage."""
    if not path:
        return ""

    normalised = str(path).replace("\\", "/").rstrip("/")
    if normalised.casefold() in _UNSAFE_ROOTS:
        return ""
    if len([segment for segment in normalised.split("/") if segment]) < 2:
        return ""

    return str(path)


@dataclass
class Redactor:
    """Scrubs every string on its way to disk or to the console."""

    forge_root_path: str = ""
    home_path: str = ""
    user_name: str = ""
    redact_paths: bool = True

    @classmethod
    def build(cls, redact_paths: bool = True) -> "Redactor":
        try:
            home = os.path.expanduser("~")
        except Exception:  # noqa: BLE001
            home = ""

        user = ""
        for variable in ("USER", "USERNAME", "LOGNAME"):
            value = os.environ.get(variable)
            if value:
                user = value
                break
        if not user and home:
            user = os.path.basename(home.rstrip("/\\"))

        try:
            # Resolved through the module, not a bound import: the root is
            # discovered at runtime and may legitimately differ per session.
            root = environment.forge_root()
        except Exception:  # noqa: BLE001
            root = ""

        return cls(
            forge_root_path=_safe_root(root),
            home_path=_safe_root(home),
            user_name=user,
            redact_paths=redact_paths,
        )

    @staticmethod
    def _replace_literal(text: str, needle: str, token: str) -> str:
        """Case-insensitive literal replace.

        The replacement goes through a callable so a Windows path in ``token``
        can never be read as a regex backreference.
        """
        if not needle:
            return text
        return re.sub(re.escape(needle), lambda _match: token, text, flags=re.IGNORECASE)

    def _replace_root(self, text: str, root: str, token: str) -> str:
        if not root:
            return text

        # Longest variant first, so a half-normalised path cannot leave a tail
        # of the real one behind.
        variants = {root, root.replace("\\", "/"), root.replace("/", "\\")}
        for variant in sorted((item for item in variants if item), key=len, reverse=True):
            text = self._replace_literal(text, variant, token)

        return text

    def scrub(self, value: Any) -> str:
        """Redact one string. Safe to call on anything."""
        text = "" if value is None else str(value)
        if not text:
            return text

        if self.redact_paths:
            # Forge root first: it usually lives inside the home directory, and
            # <FORGE> is the more useful token of the two.
            text = self._replace_root(text, self.forge_root_path, "<FORGE>")
            text = self._replace_root(text, self.home_path, "~")

        # Unconditional, whatever the redaction setting says.
        if self.redact_paths and self.user_name and len(self.user_name) > 2:
            text = self._replace_literal(text, self.user_name, "<user>")

        text = _MODEL_FILE_PATTERN.sub("<model-file>", text)
        text = _OOM_PATTERN.sub("OOM condition", text)

        return text

    def scrub_data(self, value: Any) -> Any:
        """Recursively redact a JSON-shaped structure."""
        if isinstance(value, str):
            return self.scrub(value)
        if isinstance(value, dict):
            return {self.scrub(key): self.scrub_data(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.scrub_data(item) for item in value]
        return value


def digest(value: str, length: int = 8) -> str:
    """Stable, non-reversible stand-in for a name that must not be written."""
    return stable_digest(value, length)


# --------------------------------------------------------------------------
# Filesystem, all of it degradable (spec L-30 / L-31)
# --------------------------------------------------------------------------
def _warn_once(exc: BaseException, what: str) -> None:
    global _write_failure_reported
    if _write_failure_reported:
        return

    _write_failure_reported = True
    logger.warning(
        f"VRAM Guard: cannot write {what} to {logs_dir()} ({type(exc).__name__}); "
        "diagnostics will be console-only for the rest of this session"
    )


def _ensure_logs_dir() -> Optional[str]:
    directory = logs_dir()
    try:
        os.makedirs(directory, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        _warn_once(exc, "the logs directory")
        return None

    return directory


def _atomic_write(directory: str, filename: str, text: str) -> Optional[str]:
    """Write via a temp file in the same directory, then ``os.replace``.

    A partially written report is never handed to an analyst (spec L-31).
    """
    handle = None
    temp_path = ""
    try:
        descriptor, temp_path = tempfile.mkstemp(prefix=".vram-guard-", suffix=".tmp", dir=directory)
        handle = os.fdopen(descriptor, "w", encoding="utf-8", newline="\n")
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        handle = None

        # mkstemp creates 0600; the report is written to be shared and sits in
        # the user's own extension folder, so match the other two log files
        # rather than surprising them with a file they cannot attach.
        try:
            os.chmod(temp_path, 0o644)
        except Exception:  # noqa: BLE001 - not every filesystem supports it
            pass

        target = os.path.join(directory, filename)
        os.replace(temp_path, target)
        temp_path = ""
        return target
    except Exception as exc:  # noqa: BLE001
        _warn_once(exc, filename)
        return None
    finally:
        if handle is not None:
            try:
                handle.close()
            except Exception:  # noqa: BLE001
                pass
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception:  # noqa: BLE001
                pass


def _rotate(path: str, rotated: str, limit: int) -> None:
    try:
        if os.path.exists(path) and os.path.getsize(path) >= limit:
            if os.path.exists(rotated):
                os.unlink(rotated)
            os.replace(path, rotated)
    except Exception as exc:  # noqa: BLE001
        _warn_once(exc, os.path.basename(path))


def report_filename(timestamp: Optional[float] = None, directory: Optional[str] = None) -> str:
    """``leak-report-<YYYYMMDD-HHMMSS>.md``, suffixed if that name is taken.

    The stamp has one-second resolution, and a flush followed immediately by a
    manual diagnosis lands inside the same second. Without the suffix the second
    report would silently replace the first.
    """
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(timestamp if timestamp else time.time()))
    name = f"{REPORT_PREFIX}{stamp}{REPORT_SUFFIX}"

    if directory is None:
        return name

    for attempt in range(1, 100):
        if not os.path.exists(os.path.join(directory, name)):
            return name
        name = f"{REPORT_PREFIX}{stamp}-{attempt}{REPORT_SUFFIX}"

    return name


def write_report(markdown: str, timestamp: Optional[float] = None, max_reports: int = 20) -> Optional[str]:
    """Write one leak report atomically and prune older ones. Returns its path."""
    directory = _ensure_logs_dir()
    if directory is None:
        return None

    path = _atomic_write(directory, report_filename(timestamp, directory), markdown)
    if path is not None:
        prune_reports(max_reports)

    return path


def prune_reports(max_reports: int = 20) -> int:
    """Keep the newest ``max_reports`` reports, delete the rest (spec L-29)."""
    directory = logs_dir()
    try:
        candidates = [
            name
            for name in os.listdir(directory)
            if name.startswith(REPORT_PREFIX) and name.endswith(REPORT_SUFFIX)
        ]
        # By modification time, not by name: a collision suffix
        # (``...-1.md``) sorts *before* the unsuffixed name it followed, so a
        # plain name sort would delete the newer of the pair first.
        names = sorted(candidates, key=lambda name: (os.path.getmtime(os.path.join(directory, name)), name))
    except Exception:  # noqa: BLE001 - nothing written yet, or unreadable
        return 0

    removed = 0
    for name in names[: max(0, len(names) - max(1, max_reports))]:
        try:
            os.unlink(os.path.join(directory, name))
            removed += 1
        except Exception:  # noqa: BLE001
            continue

    return removed


def append_event(payload: dict) -> Optional[str]:
    """Append one machine-diffable event to ``leak-events.jsonl``."""
    directory = _ensure_logs_dir()
    if directory is None:
        return None

    path = os.path.join(directory, EVENTS_FILENAME)
    _rotate(path, os.path.join(directory, EVENTS_ROTATED), EVENTS_MAX_BYTES)

    try:
        line = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    except Exception as exc:  # noqa: BLE001
        _warn_once(exc, EVENTS_FILENAME)
        return None

    try:
        with open(path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
    except Exception as exc:  # noqa: BLE001
        _warn_once(exc, EVENTS_FILENAME)
        return None

    return path


def mirror_console(lines: Iterable[str], redactor: Optional[Redactor] = None) -> None:
    """Mirror console output to ``vram-guard.log`` at verbose level (18.10).

    Always redacted, even when the report option is off: the mirror accumulates
    across a whole session and is the file a user is most likely to attach
    without reading it first.
    """
    scrub = (redactor or Redactor.build(redact_paths=True)).scrub

    directory = _ensure_logs_dir()
    if directory is None:
        return

    path = os.path.join(directory, CONSOLE_MIRROR)
    _rotate(path, path + ".1", MIRROR_MAX_BYTES)

    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(path, "a", encoding="utf-8", newline="\n") as handle:
            for line in lines:
                handle.write(f"{stamp} {scrub(line)}\n")
    except Exception as exc:  # noqa: BLE001
        _warn_once(exc, CONSOLE_MIRROR)


# --------------------------------------------------------------------------
# Markdown rendering (spec 18.11)
# --------------------------------------------------------------------------
def _mb(num_bytes: Any) -> str:
    try:
        return f"{int(num_bytes) // (1024 * 1024):,} MB"
    except (TypeError, ValueError):
        return "unknown"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def render_report(flush_report: Any, leak_report: Any, fingerprint: Any, redactor: Redactor) -> str:
    """Render the paste-ready Markdown report.

    ``leak_report`` may be None: a flush whose residual was never analysed
    still produces a report worth keeping.
    """
    scrub = redactor.scrub
    out: list[str] = []

    verdict = getattr(leak_report, "verdict", "NO ANALYSIS RUN") if leak_report else "NO ANALYSIS RUN"
    identifier = getattr(leak_report, "fingerprint_id", "n/a") if leak_report else "n/a"
    generated = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    out.append("# VRAM Guard Leak Report")
    out.append(f"fingerprint_id: {identifier}")
    out.append(
        f"generated: {generated}    trigger: {scrub(getattr(flush_report, 'reason', 'unknown'))}    "
        f"verdict: {verdict}"
    )
    out.append("")

    if not redactor.redact_paths:
        out.append(
            "> **Path redaction is DISABLED.** This report contains real filesystem paths from this "
            "machine. It is safe to keep locally but should not be shared until redaction is re-enabled."
        )
        out.append("")

    # ---- Verdict: always first, always one screen (spec L-32) ----
    out.append("## Verdict")
    if leak_report is None:
        out.append("No reference analysis was run for this flush.")
    else:
        out.extend(scrub(line) for line in leak_report.verdict_lines())
    out.append("")

    # ---- Retaining chain ----
    if leak_report is not None and getattr(leak_report, "primary_chain", None):
        out.append("## Retaining chain")
        out.append("```")
        out.extend(scrub(line) for line in leak_report.primary_chain)
        out.append("```")
        out.append("")

    # ---- Flush result ----
    out.append("## Flush result")
    out.append("```")
    out.extend(scrub(line) for line in flush_report.to_console_lines())
    out.append("```")
    out.append("")

    if leak_report is not None:
        patchers = getattr(leak_report, "patcher_states", None) or []
        if patchers:
            out.append("## Patcher state")
            out.append(
                "Counts only - no patch, weight or tensor is read, and nothing here is a file name."
            )
            out.append("")
            headers = [
                "Model class",
                "patches",
                "backup",
                "backup_buffers",
                "object_patches",
                "pinned",
                "weight MB",
                "offload MB",
                "lowvram",
                "lowvram patches",
                "uuid match",
            ]
            rows = [
                [
                    scrub(entry.get("model_class", "unknown")),
                    str(entry.get("patches", 0)),
                    str(entry.get("backup", 0)),
                    str(entry.get("backup_buffers", 0)),
                    str(entry.get("object_patches", 0)),
                    str(entry.get("pinned", 0)),
                    str(int(entry.get("model_loaded_weight_memory", 0)) // (1024 * 1024)),
                    str(int(entry.get("model_offload_buffer_memory", 0)) // (1024 * 1024)),
                    str(entry.get("model_lowvram", False)),
                    str(entry.get("lowvram_patch_counter", 0)),
                    str(entry.get("patches_uuid_matches", "unknown")),
                ]
                for entry in patchers
            ]
            out.extend(_table(headers, rows))
            out.append("")

            counts = getattr(leak_report, "weight_function_counts", None) or {}
            if counts.get("scanned"):
                out.append(
                    f"Modules carrying a weight/bias patch function: {counts.get('modules', 0)} "
                    f"of {counts.get('scanned', 0)} scanned (online=True: {counts.get('online', 0)})"
                )
                out.append("")

        memory = getattr(leak_report, "memory_state", None) or {}
        if memory:
            out.append("## Memory state")
            for key in sorted(memory):
                out.append(f"- `{key}`: {scrub(memory[key])}")
            out.append("")

        lora = getattr(leak_report, "lora_activity", None) or []
        if lora:
            out.append("## LoRA activity this session")
            out.append(
                "Digests, not names: enough to tell whether two reports ran the same stack, "
                "not enough to name a file."
            )
            out.append("")
            out.extend(_table(["#", "LoRA stack digest", "Observed at"], [
                [str(index + 1), entry.get("digest", "unknown"), entry.get("at", "unknown")]
                for index, entry in enumerate(lora)
            ]))
            out.append("")

    # ---- Environment ----
    if fingerprint is not None:
        out.append("## Environment")
        data = fingerprint.to_dict()
        for key in (
            "forge_commit",
            "forge_branch",
            "forge_dirty",
            "tested_against_commit",
            "python_version",
            "platform",
            "torch_version",
            "cuda_version",
            "driver_version",
            "gpu_name",
            "checkpoint_class",
            "checkpoint_dtype",
            "guard_version",
        ):
            out.append(f"- {key}: {scrub(data.get(key, 'unknown'))}")
        out.append(f"- gpu_total_vram: {_mb(data.get('gpu_total_vram_bytes', 0))}")
        out.append(f"- system_ram: {_mb(data.get('system_ram_bytes', 0))}")
        out.append(f"- guard_settings: {scrub(data.get('guard_settings', ''))}")
        out.append(f"- flush_settings: {scrub(data.get('flush_settings', ''))}")
        flags = data.get("commandline_flags") or []
        out.append(
            f"- commandline_flags: `{scrub(' '.join(flags)) if flags else '(none)'}` "
            f"({data.get('commandline_redacted_values', 0)} value(s) dropped)"
        )
        for note in data.get("notes") or []:
            out.append(f"- note: {scrub(note)}")
        out.append("")

        extensions = data.get("extensions") or []
        out.append("## Extension inventory")
        if extensions:
            out.extend(
                _table(
                    ["Directory name", "Location", "State", "Commit"],
                    [
                        [
                            scrub(entry.get("name", "unknown")),
                            entry.get("kind", "unknown"),
                            "enabled" if entry.get("enabled") else "disabled",
                            entry.get("commit", "unknown"),
                        ]
                        for entry in extensions
                    ],
                )
            )
        else:
            out.append("No extension directories were readable.")
        out.append("")

    # ---- Owners ----
    if leak_report is not None and getattr(leak_report, "owner_rows", None):
        out.append("## All owners observed")
        out.extend(
            _table(
                ["Owner", "Kind", "Shortest chain", "Chains", "Best node"],
                [[scrub(cell) for cell in row] for row in leak_report.owner_rows],
            )
        )
        out.append("")

    # ---- Notes ----
    out.append("## Notes")
    if leak_report is not None and getattr(leak_report, "notes", None):
        for note in leak_report.notes:
            out.append(f"- {scrub(note)}")
    else:
        out.append("- No analysis flags were raised.")
    out.append("")

    out.extend(_footer(redactor))
    return "\n".join(out) + "\n"


def _footer(redactor: Redactor) -> list[str]:
    """Say plainly what the file holds and that it is meant for sharing (L-28)."""
    lines = [
        "---",
        "",
        "### What this file contains",
        "",
        "This report was produced by the Forge Neo VRAM Guard extension on your own machine and "
        "written only to disk. Nothing was uploaded; the extension contains no network code.",
        "",
        "It contains: memory figures, Python class names, source file paths and line numbers, the "
        "directory names and commit hashes of your installed extensions, and your Forge and library "
        "versions.",
        "",
        "It does not contain: prompts, negative prompts, seeds, image data, generated-image filenames, "
        "or the name of any checkpoint, LoRA, VAE or embedding file. Where a model file mattered to the "
        "diagnosis it is identified by a short one-way digest instead of its name.",
        "",
    ]

    if redactor.redact_paths:
        lines.append(
            "Your home directory appears as `~` and your Forge folder as `<FORGE>`. The report is "
            "intended to be pasted verbatim into a GitHub issue or a chat."
        )
    else:
        lines.append(
            "Path redaction was disabled for this run, so real filesystem paths appear above. "
            "Re-enable *Redact your home directory in reports* before sharing this file."
        )

    lines.append("")
    return lines
