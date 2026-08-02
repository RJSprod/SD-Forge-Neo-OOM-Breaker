"""Environment fingerprint and extension inventory (spec section 18.8).

Every leak report opens with a deterministic block so that two users hitting
the same bug produce comparable evidence. The inventory - each extension's
directory name, enabled state and exact commit - is the fingerprint key: a
suspect's name is only actionable when the commit it was running is known.

Privacy: nothing here reads a prompt, a seed, an image filename or a model
file path. ``COMMANDLINE_ARGS`` keeps its flag names but every non-numeric
value is dropped, which is strictly stronger than the spec's "redact any
path-bearing argument" (spec L-21 / L-24).
"""

import hashlib
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from . import TESTED_FORGE_NEO_COMMIT

UNKNOWN = "unknown"

#: Overall wall-clock ceiling for the whole environment sweep. A fingerprint is
#: nice to have; it must never be why a report takes a minute to write.
_SWEEP_BUDGET_S = 6.0
_GIT_TIMEOUT_S = 3.0

#: Command-line flags whose value is a path or another user-chosen string. The
#: value is dropped for *every* flag anyway; this set only exists so the report
#: can say "present" without implying the value was inspected.
_EXTENSION_DIRS = ("extensions", "extensions-builtin")


@dataclass
class ExtensionRecord:
    """One entry of the inventory (spec L-22)."""

    name: str
    kind: str
    enabled: bool
    commit: str = UNKNOWN

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "enabled": self.enabled, "commit": self.commit}


@dataclass
class EnvironmentFingerprint:
    """The deterministic block every report opens with (spec L-21 / L-22)."""

    forge_root: str = ""
    forge_commit: str = UNKNOWN
    forge_branch: str = UNKNOWN
    forge_dirty: str = UNKNOWN
    tested_against_commit: str = TESTED_FORGE_NEO_COMMIT

    python_version: str = ""
    platform_name: str = ""
    torch_version: str = UNKNOWN
    cuda_version: str = UNKNOWN
    driver_version: str = UNKNOWN

    gpu_name: str = UNKNOWN
    gpu_total_vram_bytes: int = 0
    system_ram_bytes: int = 0

    commandline_flags: list[str] = field(default_factory=list)
    commandline_redacted_values: int = 0

    checkpoint_class: str = UNKNOWN
    checkpoint_dtype: str = UNKNOWN

    guard_version: str = UNKNOWN
    guard_settings: str = ""
    flush_settings: str = ""

    extensions: list[ExtensionRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "forge_root": self.forge_root,
            "forge_commit": self.forge_commit,
            "forge_branch": self.forge_branch,
            "forge_dirty": self.forge_dirty,
            "tested_against_commit": self.tested_against_commit,
            "python_version": self.python_version,
            "platform": self.platform_name,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "driver_version": self.driver_version,
            "gpu_name": self.gpu_name,
            "gpu_total_vram_bytes": self.gpu_total_vram_bytes,
            "system_ram_bytes": self.system_ram_bytes,
            "commandline_flags": list(self.commandline_flags),
            "commandline_redacted_values": self.commandline_redacted_values,
            "checkpoint_class": self.checkpoint_class,
            "checkpoint_dtype": self.checkpoint_dtype,
            "guard_version": self.guard_version,
            "guard_settings": self.guard_settings,
            "flush_settings": self.flush_settings,
            "extensions": [record.to_dict() for record in self.extensions],
            "notes": list(self.notes),
        }


# --------------------------------------------------------------------------
# Roots
# --------------------------------------------------------------------------
def extension_root() -> str:
    """Absolute path of this extension's own directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def forge_root() -> str:
    """Best guess at the Forge checkout root.

    Preferred source is Forge's own ``modules.paths_internal.script_path``;
    otherwise the extension sits at ``<FORGE>/extensions/<name>``, so two
    levels up from ``extension_root()`` is the checkout.
    """
    for module_name, attribute in (
        ("modules.paths_internal", "script_path"),
        ("modules.paths", "script_path"),
        ("modules.shared", "script_path"),
    ):
        try:
            module = __import__(module_name, fromlist=[attribute])
            value = getattr(module, attribute, None)
            if value:
                return os.path.abspath(str(value))
        except Exception:  # noqa: BLE001 - outside Forge this is expected
            continue

    # Only trust the layout guess when the layout is actually there. A checkout
    # that is not installed under ``extensions/`` would otherwise hand back an
    # arbitrary ancestor directory, and every path in the report would then be
    # measured against the wrong root.
    parent = os.path.dirname(extension_root())
    if os.path.basename(parent).casefold() in ("extensions", "extensions-builtin"):
        return os.path.dirname(parent)

    return ""


# --------------------------------------------------------------------------
# Git, without shelling out where it can be avoided
# --------------------------------------------------------------------------
def _read_text(path: str, limit: int = 4096) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read(limit).strip()
    except Exception:  # noqa: BLE001 - a missing or unreadable file is "unknown"
        return ""


def _git_dir(repo_root: str) -> str:
    if not repo_root:
        # Never fall through to a relative ".git": that would read whatever
        # repository the process happens to be running from.
        return ""

    candidate = os.path.join(repo_root, ".git")
    if os.path.isdir(candidate):
        return candidate

    # A worktree or submodule: ``.git`` is a file containing "gitdir: <path>".
    pointer = _read_text(candidate, 1024)
    if pointer.startswith("gitdir:"):
        target = pointer.split(":", 1)[1].strip()
        if not os.path.isabs(target):
            target = os.path.join(repo_root, target)
        if os.path.isdir(target):
            return target

    return ""


def read_git_head(repo_root: str) -> tuple[str, str]:
    """``(commit, branch)`` read straight off disk. No subprocess, no network."""
    git_dir = _git_dir(repo_root)
    if not git_dir:
        return UNKNOWN, UNKNOWN

    head = _read_text(os.path.join(git_dir, "HEAD"), 1024)
    if not head:
        return UNKNOWN, UNKNOWN

    if not head.startswith("ref:"):
        return (head[:40] or UNKNOWN), "detached"

    ref = head.split(":", 1)[1].strip()
    branch = ref.rsplit("/", 1)[-1] or UNKNOWN

    commit = _read_text(os.path.join(git_dir, *ref.split("/")), 128)
    if commit:
        return commit[:40], branch

    for line in _read_text(os.path.join(git_dir, "packed-refs"), 1 << 20).splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == ref:
            return parts[0][:40], branch

    return UNKNOWN, branch


def _git_dirty(repo_root: str) -> str:
    """Whether the checkout has uncommitted changes. Needs git; may be unknown."""
    if not repo_root or not os.path.isdir(repo_root):
        return UNKNOWN

    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except Exception:  # noqa: BLE001 - no git on PATH, or it hung
        return UNKNOWN

    if completed.returncode != 0:
        return UNKNOWN

    return "dirty" if completed.stdout.strip() else "clean"


# --------------------------------------------------------------------------
# Command line (spec L-21)
# --------------------------------------------------------------------------
def _is_safe_value(token: str) -> bool:
    """Numbers and simple enum-like words are safe; anything else is a value."""
    if not token:
        return False
    stripped = token.replace(".", "", 1).replace("-", "", 1)
    return stripped.isdigit()


def summarise_commandline(argv: Optional[list[str]] = None) -> tuple[list[str], int]:
    """``(flags, redacted_value_count)``.

    Flag *names* are kept because they change memory behaviour and are the
    whole point of the fingerprint. Every value that is not plainly numeric is
    dropped rather than redacted in place: a path, a model name or a server
    hostname can never survive this function, whatever the flag was called.
    """
    tokens = list(argv) if argv is not None else list(sys.argv[1:])

    flags: list[str] = []
    redacted = 0

    for token in tokens:
        text = str(token)
        if text.startswith("-"):
            if "=" in text:
                name, _, value = text.partition("=")
                if _is_safe_value(value):
                    flags.append(text)
                else:
                    flags.append(f"{name}=<redacted>")
                    redacted += 1
            else:
                flags.append(text)
        elif _is_safe_value(text):
            flags.append(text)
        else:
            redacted += 1

    return flags, redacted


# --------------------------------------------------------------------------
# Extension inventory (spec L-22)
# --------------------------------------------------------------------------
def _disabled_names() -> set:
    try:
        from modules import shared

        return {str(name) for name in (getattr(shared.opts, "disabled_extensions", None) or [])}
    except Exception:  # noqa: BLE001 - outside Forge nothing is disabled
        return set()


def collect_extensions(root: Optional[str] = None, deadline: Optional[float] = None) -> list[ExtensionRecord]:
    """Every directory under ``extensions/`` and ``extensions-builtin/``."""
    base = root or forge_root()
    if not base:
        # An unknown Forge root must not turn into a relative "extensions/"
        # lookup against whatever directory the process was started in.
        return []

    disabled = _disabled_names()
    records: list[ExtensionRecord] = []

    for kind in _EXTENSION_DIRS:
        directory = os.path.join(base, kind)
        try:
            entries = sorted(os.listdir(directory))
        except Exception:  # noqa: BLE001 - the directory may simply not exist
            continue

        for name in entries:
            path = os.path.join(directory, name)
            if not os.path.isdir(path) or name.startswith("."):
                continue

            commit = UNKNOWN
            if deadline is None or time.monotonic() < deadline:
                head, _branch = read_git_head(path)
                if head != UNKNOWN:
                    commit = head[:7]

            records.append(
                ExtensionRecord(
                    name=name,
                    kind=kind,
                    enabled=name not in disabled and not os.path.exists(os.path.join(path, ".disabled")),
                    commit=commit,
                )
            )

    return records


# --------------------------------------------------------------------------
# Torch / GPU / host
# --------------------------------------------------------------------------
def _describe_torch(fingerprint: EnvironmentFingerprint) -> None:
    try:
        import torch
    except Exception:  # noqa: BLE001 - no Torch: the rest of the report stands
        fingerprint.notes.append("torch is not importable; GPU fields unavailable")
        return

    fingerprint.torch_version = str(getattr(torch, "__version__", UNKNOWN))

    version_module = getattr(torch, "version", None)
    fingerprint.cuda_version = str(getattr(version_module, "cuda", None) or UNKNOWN)

    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return

    try:
        if not cuda.is_available():
            fingerprint.notes.append("no CUDA device is available")
            return
    except Exception:  # noqa: BLE001
        return

    try:
        fingerprint.gpu_name = str(cuda.get_device_name(0))
    except Exception:  # noqa: BLE001
        pass

    try:
        properties = cuda.get_device_properties(0)
        fingerprint.gpu_total_vram_bytes = int(getattr(properties, "total_memory", 0) or 0)
    except Exception:  # noqa: BLE001
        pass

    for attribute in ("driver_version", "_driver_version"):
        value = getattr(cuda, attribute, None)
        if value:
            try:
                fingerprint.driver_version = str(value() if callable(value) else value)
            except Exception:  # noqa: BLE001
                pass
            break


def _system_ram_bytes() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages) * int(page_size)
    except Exception:  # noqa: BLE001 - not POSIX, or the names are missing
        pass

    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
        return int(status.ullTotalPhys)
    except Exception:  # noqa: BLE001
        return 0


def _describe_checkpoint(fingerprint: EnvironmentFingerprint) -> None:
    """Architecture class and dtype only - never a checkpoint file name.

    ``type(...).__name__`` comes from Forge's own source, so it identifies the
    architecture in play (``KModel``, ``IntegratedAutoencoderKL``) without ever
    naming the file the user loaded (spec L-24 / L-26).
    """
    try:
        from modules import shared

        model = getattr(shared, "sd_model", None)
        if model is None:
            return

        unet = getattr(getattr(model, "forge_objects", None), "unet", None)
        target = getattr(unet, "model", None) or model
        fingerprint.checkpoint_class = type(target).__name__

        for attribute in ("computation_dtype", "storage_dtype", "dtype"):
            value = getattr(target, attribute, None)
            if value is not None:
                fingerprint.checkpoint_dtype = str(value)
                break
    except Exception:  # noqa: BLE001 - outside Forge, or mid-checkpoint-swap
        return


def _guard_version() -> str:
    """This extension's own commit - the version that matters in a bug report."""
    text = _read_text(os.path.join(extension_root(), "metadata.ini"), 8192)
    for line in text.splitlines():
        if line.strip().lower().startswith("version"):
            _, _, value = line.partition("=")
            if value.strip():
                return value.strip()

    # Commit only, not the branch: a local branch name is user-chosen text and
    # the commit already identifies the code exactly.
    commit, _branch = read_git_head(extension_root())
    if commit != UNKNOWN:
        return commit[:7]

    return UNKNOWN


def collect(guard_settings_summary: str = "", flush_settings_summary: str = "") -> EnvironmentFingerprint:
    """Build the fingerprint. Never raises; missing fields stay ``unknown``."""
    deadline = time.monotonic() + _SWEEP_BUDGET_S
    fingerprint = EnvironmentFingerprint()

    try:
        root = forge_root()
        fingerprint.forge_root = root
        fingerprint.forge_commit, fingerprint.forge_branch = read_git_head(root)
        fingerprint.forge_dirty = _git_dirty(root)

        fingerprint.python_version = platform.python_version()
        fingerprint.platform_name = f"{platform.system()} {platform.release()} ({platform.machine()})"
        fingerprint.system_ram_bytes = _system_ram_bytes()

        _describe_torch(fingerprint)
        _describe_checkpoint(fingerprint)

        fingerprint.commandline_flags, fingerprint.commandline_redacted_values = summarise_commandline()
        fingerprint.guard_version = _guard_version()
        fingerprint.guard_settings = guard_settings_summary
        fingerprint.flush_settings = flush_settings_summary

        fingerprint.extensions = collect_extensions(root, deadline=deadline)
        if time.monotonic() >= deadline:
            fingerprint.notes.append("extension inventory hit its time budget; some commits are unknown")
    except Exception as exc:  # noqa: BLE001 - a partial fingerprint beats none
        fingerprint.notes.append(f"fingerprint incomplete: {type(exc).__name__}")

    return fingerprint


# --------------------------------------------------------------------------
# Stable cross-user identifier (spec L-23)
# --------------------------------------------------------------------------
def fingerprint_id(
    suspect: str,
    chain_signature: str,
    retained_class: str,
    forge_commit: str,
) -> str:
    """Short hash of the parts that make two users' reports the same bug.

    Deliberately built only from non-identifying inputs: an owner name, a
    chain of node *types*, a Python class name and a public commit hash.
    """
    material = "\x1f".join(
        (
            suspect or UNKNOWN,
            chain_signature or "",
            retained_class or UNKNOWN,
            forge_commit or UNKNOWN,
        )
    )
    return hashlib.sha256(material.encode("utf-8", "replace")).hexdigest()[:8]


def stable_digest(value: str, length: int = 8) -> str:
    """Non-reversible short digest used wherever a name must not be written."""
    return hashlib.sha256(str(value).encode("utf-8", "replace")).hexdigest()[:length]


def describe_bytes(num_bytes: Any) -> str:
    try:
        value = int(num_bytes)
    except (TypeError, ValueError):
        return UNKNOWN

    return f"{value // (1024 * 1024):,} MB"
