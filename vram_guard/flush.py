"""Deep VRAM flush (spec section 17).

A stronger, *measured* reclaim sequence than Forge's own. Three defects it
works around, all present in the ``neo`` backend:

(a) ``modules/sd_models.py::unload_model_weights()`` calls ``soft_empty_cache()``
    and *then* ``gc.collect()``. Whatever that final collect frees stays parked
    in Torch's caching allocator with no later ``empty_cache()`` to hand it back.
(b) ``free_memory()`` only flushes unconditionally when at least one model was
    actually popped; when nothing unloads - precisely the stuck-model case - a
    heuristic can decline to flush at all.
(c) One ``gc.collect()`` is structurally too few: ``ModelPatcher.__del__`` and
    the ``weakref.finalize`` callbacks on ``LoadedModel`` run *during* a pass,
    so objects that only become unreachable because a finalizer ran are not
    collected until the next one.

Ordering and safety (spec 17.5): this module imports nothing from ``guard.py``
and ``guard.py`` must never import it. The sequence synchronises CUDA and
unloads models, which is exactly what spec G-3 forbids under a live sampling
stack. Legal call sites are ``task_integration._run_cleanup()``, the manual UI
action, and an explicit user call.

``deep_flush()`` never raises (spec F-9). Every stage is individually guarded;
an exception escaping into ``Task.work`` would kill Forge's single worker
thread for the rest of the session.
"""

import gc
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from . import MB, logger
from .settings import (
    LOG_LEVEL_SILENT,
    LOG_LEVEL_SUMMARY,
    LOG_LEVEL_VERBOSE,
    FlushSettings,
    read_flush_settings,
)

#: Used only when the settings read itself fails; they mirror settings.DEFAULTS.
DEFAULT_MAX_GC_PASSES = 3
DEFAULT_RESIDUAL_THRESHOLD_BYTES = 512 * MB

REASON_GUARD_ABORT = "guard-abort"
REASON_MANUAL = "manual"
REASON_API = "api"
REASON_FORGE_SIGNAL = "forge-leak-signal"

OUTCOME_OK = "ok"
OUTCOME_PARTIAL = "partial"
OUTCOME_SKIPPED_CONCURRENT = "skipped_concurrent"
OUTCOME_NOT_APPLICABLE = "not_applicable"

STAGE_MEASURE_BEFORE = "measure-before"
STAGE_QUIESCE = "quiesce"
STAGE_UNLOAD = "unload"
STAGE_COLLECT_BEFORE_RELEASE = "collect-before-release"
STAGE_RELEASE_FIRST = "release-first"
STAGE_COLLECT_AFTER_RELEASE = "collect-after-release"
STAGE_RELEASE_SECOND = "release-second"
STAGE_MEASURE_AFTER = "measure-after"
STAGE_INSPECT_MODELS = "inspect-models"

#: Forge's ``memory_management.is_oom()`` string-matches on this phrase, so no
#: message this extension produces may contain it (spec F-17, extending NG-1).
_OOM_PHRASE = "out of memory"
_OOM_REPLACEMENT = "OOM condition"

#: Only one flush at a time. A concurrent caller gets a report marked
#: ``skipped_concurrent`` rather than queueing behind a multi-second reclaim
#: (spec F-10).
_flush_lock = threading.Lock()

#: Set by ``forensics`` at import time. ``flush.py`` deliberately does not
#: import ``forensics``: the flush is independently useful and ships alone
#: (spec section 19, stage 1).
_forensics_hook: Optional[Callable[["FlushReport"], None]] = None

#: Called during stage 0 so forensics can weakly capture the models that are
#: *about* to be unloaded. Weak handles live in the forensics module, never on
#: the FlushReport (spec F-13).
_capture_hook: Optional[Callable[[], Any]] = None


def register_forensics_hook(hook: Optional[Callable[["FlushReport"], None]]) -> None:
    """Register the callable invited when residual memory exceeds threshold."""
    global _forensics_hook
    _forensics_hook = hook


def register_capture_hook(hook: Optional[Callable[[], Any]]) -> None:
    """Register the stage-0 weak capture of the currently loaded models."""
    global _capture_hook
    _capture_hook = hook


def sanitize(text: str) -> str:
    """Strip the phrase Forge's OOM detector string-matches on (spec F-17)."""
    if not text:
        return ""

    lowered = text.lower()
    if _OOM_PHRASE not in lowered:
        return text

    result: list[str] = []
    index = 0
    while True:
        found = lowered.find(_OOM_PHRASE, index)
        if found < 0:
            result.append(text[index:])
            break
        result.append(text[index:found])
        result.append(_OOM_REPLACEMENT)
        index = found + len(_OOM_PHRASE)

    return "".join(result)


def _mb(num_bytes: float) -> int:
    return int(math.floor(num_bytes / MB))


@dataclass
class FlushReport:
    """What one flush did, in numbers (spec 17.6).

    Holds only primitives and strings. It must never reference a model, a
    patcher, a tensor or a ``LoadedModel``: a diagnostic that pins the object
    it is diagnosing is itself a leak (spec F-13).
    """

    reason: str
    started_at: float = 0.0
    duration_s: float = 0.0
    outcome: str = OUTCOME_OK

    driver_free_before_bytes: int = 0
    driver_free_after_bytes: int = 0
    driver_total_bytes: int = 0
    forge_free_before_bytes: int = 0
    forge_free_after_bytes: int = 0
    torch_reserved_before_bytes: int = 0
    torch_reserved_after_bytes: int = 0
    pinned_host_before_bytes: int = 0
    pinned_host_after_bytes: int = 0

    gc_passes: list[int] = field(default_factory=list)
    stage_failures: list[tuple[str, str]] = field(default_factory=list)

    models_before: list[str] = field(default_factory=list)
    models_after: list[str] = field(default_factory=list)
    dead_models_after: list[str] = field(default_factory=list)

    reclaimed_bytes: int = 0
    residual_bytes: int = 0
    residual_threshold_bytes: int = 0
    residual_over_threshold: bool = False
    context_overhead_estimate_bytes: int = 0

    device_type: str = "unknown"
    forensics_invited: bool = False
    leak_report_path: Optional[str] = None

    # -- derived ----------------------------------------------------------
    def finalise(self, threshold_bytes: int) -> None:
        """Stage 7/8: compute the deltas and the assessment (spec F-4)."""
        self.reclaimed_bytes = self.driver_free_after_bytes - self.driver_free_before_bytes
        self.residual_bytes = self.torch_reserved_after_bytes
        self.residual_threshold_bytes = threshold_bytes
        self.residual_over_threshold = (
            self.outcome not in (OUTCOME_SKIPPED_CONCURRENT, OUTCOME_NOT_APPLICABLE)
            and self.residual_bytes > threshold_bytes
        )

        # Whatever the driver reports as neither free nor held by Torch: the
        # CUDA context, its kernels and workspaces, plus anything another
        # process on this GPU is holding. Estimated, and labelled as such
        # everywhere it is shown (spec F-4).
        overhead = self.driver_total_bytes - self.driver_free_after_bytes - self.torch_reserved_after_bytes
        self.context_overhead_estimate_bytes = max(0, overhead)

        if self.stage_failures and self.outcome == OUTCOME_OK:
            self.outcome = OUTCOME_PARTIAL

    def to_console_lines(self) -> list[str]:
        """The block spec 17.8 shows, minus anything the run did not produce."""
        if self.outcome == OUTCOME_SKIPPED_CONCURRENT:
            return [f"VRAM Guard deep flush ({self.reason}) skipped: another flush is already running"]

        if self.outcome == OUTCOME_NOT_APPLICABLE:
            return [
                f"VRAM Guard deep flush ({self.reason}) skipped the CUDA stages: "
                f"device is {self.device_type}; models were unloaded and objects collected"
            ]

        lines = [
            f"VRAM Guard deep flush ({self.reason}) completed in {self.duration_s:.2f}s",
            f"Reclaimed: {_mb(self.reclaimed_bytes)} MB    "
            f"Residual: {_mb(self.residual_bytes)} MB    "
            f"Threshold: {_mb(self.residual_threshold_bytes)} MB",
            f"Driver-free: {_mb(self.driver_free_before_bytes)} MB -> {_mb(self.driver_free_after_bytes)} MB    "
            f"Torch reserved: {_mb(self.torch_reserved_before_bytes)} MB -> "
            f"{_mb(self.torch_reserved_after_bytes)} MB",
        ]

        if self.pinned_host_after_bytes:
            lines.append(
                f"Pinned host memory: {_mb(self.pinned_host_after_bytes)} MB "
                "(system RAM; not released by cache flush)"
            )

        if self.gc_passes:
            collected = ", ".join(str(count) for count in self.gc_passes)
            lines.append(f"GC passes: {len(self.gc_passes)} (collected {collected})")

        if self.models_after:
            lines.append(f"Models still loaded: {', '.join(self.models_after)}")
        if self.dead_models_after:
            lines.append(
                f"Models DEAD (raw model outlived its patcher): {', '.join(self.dead_models_after)}"
            )

        for stage, message in self.stage_failures:
            lines.append(f"Stage failed: {stage} - {message}")

        if self.residual_over_threshold:
            # Spec F-5 / F-6: state the deltas, never claim a restored
            # pre-initialisation baseline, and be explicit that GC cannot
            # reach what is left.
            lines.append(
                f"Residual is above threshold: {_mb(self.residual_bytes)} MB is held by a live "
                "reference that garbage collection cannot reach."
            )
            lines.append(
                "A process restart is the only in-session remedy; the CUDA context itself "
                f"(estimated {_mb(self.context_overhead_estimate_bytes)} MB) never returns before process exit."
            )

        if self.leak_report_path:
            lines.append(f"Leak attribution report written to: {self.leak_report_path}")

        return [sanitize(line) for line in lines]

    def to_status_line(self) -> str:
        """Single line for the Gradio result box (spec F-15)."""
        return " | ".join(self.to_console_lines())

    def to_dict(self) -> dict:
        return {
            "reason": self.reason,
            "started_at": self.started_at,
            "duration_s": round(self.duration_s, 4),
            "outcome": self.outcome,
            "device_type": self.device_type,
            "driver_free_before_bytes": self.driver_free_before_bytes,
            "driver_free_after_bytes": self.driver_free_after_bytes,
            "driver_total_bytes": self.driver_total_bytes,
            "forge_free_before_bytes": self.forge_free_before_bytes,
            "forge_free_after_bytes": self.forge_free_after_bytes,
            "torch_reserved_before_bytes": self.torch_reserved_before_bytes,
            "torch_reserved_after_bytes": self.torch_reserved_after_bytes,
            "pinned_host_before_bytes": self.pinned_host_before_bytes,
            "pinned_host_after_bytes": self.pinned_host_after_bytes,
            "gc_passes": list(self.gc_passes),
            "stage_failures": [[stage, message] for stage, message in self.stage_failures],
            "models_before": list(self.models_before),
            "models_after": list(self.models_after),
            "dead_models_after": list(self.dead_models_after),
            "reclaimed_bytes": self.reclaimed_bytes,
            "residual_bytes": self.residual_bytes,
            "residual_threshold_bytes": self.residual_threshold_bytes,
            "residual_over_threshold": self.residual_over_threshold,
            "context_overhead_estimate_bytes": self.context_overhead_estimate_bytes,
            "forensics_invited": self.forensics_invited,
            "leak_report_path": self.leak_report_path,
        }


# --------------------------------------------------------------------------
# Host access, all of it defensive
# --------------------------------------------------------------------------
def _record_failure(report: FlushReport, stage: str, exc: BaseException) -> None:
    report.stage_failures.append((stage, sanitize(f"{type(exc).__name__}: {exc}")))


def _run_stage(report: FlushReport, stage: str, action: Callable[[], Any], default: Any = None) -> Any:
    """Run one stage. A failure records itself and does not abort the rest."""
    try:
        return action()
    except Exception as exc:  # noqa: BLE001 - deliberate: no stage may escape
        _record_failure(report, stage, exc)
        return default


def _memory_management() -> Any:
    from backend import memory_management

    return memory_management


def _resolve_device(memory_management: Any) -> Any:
    getter = getattr(memory_management, "get_torch_device", None)
    if callable(getter):
        try:
            return getter()
        except Exception:  # noqa: BLE001 - fall through to the Torch default
            pass

    import torch

    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def _is_cuda(device: Any) -> bool:
    return str(getattr(device, "type", "")) == "cuda"


def _model_class_name(loaded: Any) -> str:
    """Class name for one ``LoadedModel``. A class name, never a checkpoint name.

    These come from Forge's own source (``KModel``, ``IntegratedAutoencoderKL``,
    ...), so they describe the architecture in play without ever naming the
    file the user loaded (spec L-24 / L-26).
    """
    patcher = getattr(loaded, "model", None)
    raw = getattr(patcher, "model", None)

    for candidate in (raw, patcher, loaded):
        if candidate is not None:
            return type(candidate).__name__

    return "unknown"


def _list_loaded_models(memory_management: Any) -> tuple[list[str], list[str]]:
    """``(class names, class names of dead entries)``. Holds nothing (F-13)."""
    loaded_models = getattr(memory_management, "current_loaded_models", None)
    if not loaded_models:
        return [], []

    names: list[str] = []
    dead: list[str] = []

    for entry in list(loaded_models):
        name = _model_class_name(entry)
        names.append(name)

        is_dead = getattr(entry, "is_dead", None)
        if callable(is_dead):
            try:
                if is_dead():
                    # The raw model outlived its ModelPatcher - the exact
                    # condition Forge's own cleanup_models_gc() reports as a
                    # potential leak. After a full flush it is confirmed
                    # (spec F-12).
                    dead.append(name)
            except Exception:  # noqa: BLE001 - a broken entry is not fatal here
                continue

    del loaded_models
    return names, dead


@dataclass
class _Sample:
    driver_free: int = 0
    driver_total: int = 0
    forge_free: int = 0
    torch_reserved: int = 0
    pinned_host: int = 0


def _measure(memory_management: Any, device: Any, cuda: bool) -> _Sample:
    """Stage 0 / stage 7. Nothing is reclaimed without a before/after number."""
    sample = _Sample()

    if cuda:
        import torch

        free, total = torch.cuda.mem_get_info(device)
        sample.driver_free = int(free)
        sample.driver_total = int(total)

        reserved = getattr(torch.cuda, "memory_reserved", None)
        if callable(reserved):
            sample.torch_reserved = int(reserved(device))

    try:
        forge_free = memory_management.get_free_memory(device, torch_free_too=True)
    except TypeError:
        forge_free = memory_management.get_free_memory(device)

    if isinstance(forge_free, tuple):
        sample.forge_free = int(forge_free[0])
    else:
        sample.forge_free = int(forge_free)

    # Pinned host allocations are system RAM, not VRAM, and are never released
    # by empty_cache(). Reported separately and never counted as VRAM (F-4).
    sample.pinned_host = int(getattr(memory_management, "TOTAL_PINNED_MEMORY", 0) or 0)

    return sample


def _collect_convergent(report: FlushReport, max_passes: int) -> None:
    """Stage 3: collect until a pass yields nothing (spec F-1 / F-2 / F-3).

    Never called with ``generation=``: a partial collection would not run the
    finalizers this whole sequence exists to drive.
    """
    for _ in range(max(1, max_passes)):
        collected = int(gc.collect())
        report.gc_passes.append(collected)
        if collected == 0:
            break


# --------------------------------------------------------------------------
# The sequence (spec 17.2)
# --------------------------------------------------------------------------
def deep_flush(
    reason: str = REASON_MANUAL,
    *,
    settings: Optional[FlushSettings] = None,
    invite_forensics: Optional[Callable[[FlushReport], None]] = None,
) -> FlushReport:
    """Run the measured reclaim sequence. Never raises (spec F-9)."""
    report = FlushReport(reason=reason, started_at=time.time())

    if not _flush_lock.acquire(blocking=False):
        report.outcome = OUTCOME_SKIPPED_CONCURRENT
        return report

    started = time.monotonic()
    try:
        _deep_flush_locked(report, settings, invite_forensics)
    except Exception as exc:  # noqa: BLE001 - the outermost net; F-9 is absolute
        _record_failure(report, "flush", exc)
        report.outcome = OUTCOME_PARTIAL
    finally:
        report.duration_s = time.monotonic() - started
        _flush_lock.release()

    return report


def _deep_flush_locked(
    report: FlushReport,
    settings: Optional[FlushSettings],
    invite_forensics: Optional[Callable[[FlushReport], None]],
) -> None:
    active = settings if settings is not None else _run_stage(report, "settings", read_flush_settings)

    # A settings read that blew up is recorded as a stage failure; the flush
    # itself still runs, on the documented defaults.
    threshold = active.residual_threshold_bytes if active is not None else DEFAULT_RESIDUAL_THRESHOLD_BYTES
    max_passes = active.max_gc_passes if active is not None else DEFAULT_MAX_GC_PASSES
    log_level = active.flush_log_level if active is not None else LOG_LEVEL_SUMMARY

    memory_management = _run_stage(report, "backend-import", _memory_management)
    if memory_management is None:
        report.outcome = OUTCOME_PARTIAL
        report.finalise(threshold)
        _log(report, log_level)
        return

    device = _run_stage(report, "device", lambda: _resolve_device(memory_management))
    cuda = _is_cuda(device)
    report.device_type = str(getattr(device, "type", "unknown"))

    # Stage 0 - measure.
    before = _run_stage(
        report, STAGE_MEASURE_BEFORE, lambda: _measure(memory_management, device, cuda), _Sample()
    )
    report.driver_free_before_bytes = before.driver_free
    report.driver_total_bytes = before.driver_total
    report.forge_free_before_bytes = before.forge_free
    report.torch_reserved_before_bytes = before.torch_reserved
    report.pinned_host_before_bytes = before.pinned_host

    names_before, _ = _run_stage(
        report, STAGE_INSPECT_MODELS, lambda: _list_loaded_models(memory_management), ([], [])
    )
    report.models_before = names_before

    # Still stage 0: give forensics its weak handles on the models that are
    # about to be unloaded. After stage 2 they may be gone from Forge's list
    # while a third party still holds them - which is the whole point.
    if _capture_hook is not None:
        _run_stage(report, "capture-targets", _capture_hook)

    # Stage 1 - quiesce. Pending async work can hold blocks. Cheap here and
    # forbidden in the hot path (spec P-2).
    if cuda:
        def _synchronize() -> None:
            import torch

            torch.cuda.synchronize(device)

        _run_stage(report, STAGE_QUIESCE, _synchronize)

    # Stage 2 - Forge's own model eviction.
    _run_stage(report, STAGE_UNLOAD, memory_management.unload_all_models)

    # Stage 3 - collect *before* releasing the cache, repeatedly (defect c).
    _run_stage(report, STAGE_COLLECT_BEFORE_RELEASE, lambda: _collect_convergent(report, max_passes))

    # Stage 4 - release now-unreferenced blocks to the driver.
    if cuda:
        _run_stage(report, STAGE_RELEASE_FIRST, memory_management.soft_empty_cache)

    # Stage 5 - catch whatever stage 4 or its finalizers released.
    _run_stage(report, STAGE_COLLECT_AFTER_RELEASE, lambda: report.gc_passes.append(int(gc.collect())))

    # Stage 6 - the step Forge is missing: hand back what stage 5 freed.
    # This is the specific fix for defect (a) and the regression AT-15 pins.
    if cuda:
        _run_stage(report, STAGE_RELEASE_SECOND, memory_management.soft_empty_cache)

    # Stage 7 - measure again.
    after = _run_stage(
        report, STAGE_MEASURE_AFTER, lambda: _measure(memory_management, device, cuda), _Sample()
    )
    report.driver_free_after_bytes = after.driver_free
    report.driver_total_bytes = after.driver_total or report.driver_total_bytes
    report.forge_free_after_bytes = after.forge_free
    report.torch_reserved_after_bytes = after.torch_reserved
    report.pinned_host_after_bytes = after.pinned_host

    names_after, dead_after = _run_stage(
        report, STAGE_INSPECT_MODELS, lambda: _list_loaded_models(memory_management), ([], [])
    )
    report.models_after = names_after
    report.dead_models_after = dead_after

    if device is not None and not cuda:
        # A genuine non-CUDA device. A device that could not be resolved at all
        # is a stage failure, not a "this machine has no GPU" verdict.
        report.outcome = OUTCOME_NOT_APPLICABLE

    # Stage 8 - assess.
    report.finalise(threshold)
    _log(report, log_level)

    if report.residual_over_threshold:
        _invite_forensics(report, invite_forensics)


def _invite_forensics(report: FlushReport, override: Optional[Callable[[FlushReport], None]]) -> None:
    """Invite forensics exactly once (spec AT-19). Never propagates a failure."""
    hook = override if override is not None else _forensics_hook
    if hook is None:
        return

    report.forensics_invited = True
    try:
        hook(report)
    except Exception:  # noqa: BLE001 - a diagnostic must not break the caller
        logger.exception("VRAM Guard: leak attribution failed")


def _log(report: FlushReport, level: str) -> None:
    """Console output per spec 17.8 / F-18."""
    lines = report.to_console_lines()

    if level == LOG_LEVEL_SILENT:
        # Only the residual-over-threshold case logs, and only one line (F-18).
        if report.residual_over_threshold:
            logger.warning(
                sanitize(
                    f"VRAM Guard deep flush ({report.reason}): {_mb(report.residual_bytes)} MB residual "
                    f"is above the {_mb(report.residual_threshold_bytes)} MB threshold and is held by a "
                    "live reference that garbage collection cannot reach."
                )
            )
        return

    for line in lines:
        logger.info(line)

    if level == LOG_LEVEL_VERBOSE:
        logger.info(
            "VRAM Guard deep flush detail: "
            f"outcome={report.outcome} device={report.device_type} "
            f"forge_free={_mb(report.forge_free_before_bytes)}MB -> {_mb(report.forge_free_after_bytes)}MB "
            f"pinned_host={_mb(report.pinned_host_before_bytes)}MB -> {_mb(report.pinned_host_after_bytes)}MB "
            f"models_before={report.models_before} models_after={report.models_after} "
            f"stage_failures={len(report.stage_failures)}"
        )
