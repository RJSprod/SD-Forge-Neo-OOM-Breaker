"""User-configurable settings (spec section 6).

Settings live in Forge's Settings tab under "VRAM Guard" rather than in a
per-generation accordion: they are global safety limits, not generation
parameters, and the guard must not touch anything that ends up in infotext.
"""

from dataclasses import dataclass
from typing import Any

from . import EXTENSION_NAME, MB, logger

SECTION = ("vram_guard", "VRAM Guard")
CATEGORY_ID = "system"

OPT_ENABLED = "vram_guard_enabled"
OPT_HEADROOM_MB = "vram_guard_headroom_mb"
OPT_HARD_FLOOR_MB = "vram_guard_hard_floor_mb"
OPT_AUTO_UNLOAD = "vram_guard_auto_unload"
OPT_DRY_RUN = "vram_guard_dry_run"
OPT_MULTIPLIER = "vram_guard_estimate_multiplier"
OPT_PRE_CFG = "vram_guard_pre_cfg_guard"
OPT_STRICT = "vram_guard_strict_mode"
OPT_DEBUG = "vram_guard_debug_logging"

# Deep flush (spec 17.7) and leak forensics (spec 18.13). These are read by
# read_flush_settings(), never by the per-step guard check - see the note on
# GuardSettings below.
OPT_DEEP_FLUSH = "vram_guard_deep_flush"
OPT_GC_PASSES = "vram_guard_gc_passes"
OPT_RESIDUAL_MB = "vram_guard_residual_threshold_mb"
OPT_FLUSH_LOG_LEVEL = "vram_guard_flush_log_level"

# Reference-image state (README section "Unloading reference images"). Read once
# per generation from scripts.process(), never per step.
OPT_AUTO_CLEAR_REFS = "vram_guard_auto_clear_references"

OPT_FORENSICS = "vram_guard_forensics_enabled"
OPT_FORENSICS_AUTO = "vram_guard_forensics_auto"
OPT_FORENSICS_DEPTH = "vram_guard_forensics_depth"
OPT_FORENSICS_BUDGET = "vram_guard_forensics_budget_s"
OPT_FORENSICS_MAX_REPORTS = "vram_guard_forensics_max_reports"
OPT_FORENSICS_REDACT = "vram_guard_forensics_redact_paths"

LOG_LEVEL_SILENT = "silent"
LOG_LEVEL_SUMMARY = "summary"
LOG_LEVEL_VERBOSE = "verbose"
LOG_LEVELS = (LOG_LEVEL_SILENT, LOG_LEVEL_SUMMARY, LOG_LEVEL_VERBOSE)

DEFAULTS: dict[str, Any] = {
    OPT_ENABLED: True,
    OPT_HEADROOM_MB: 512,
    OPT_HARD_FLOOR_MB: 256,
    OPT_AUTO_UNLOAD: True,
    OPT_DRY_RUN: False,
    OPT_MULTIPLIER: 1.00,
    OPT_PRE_CFG: False,
    OPT_STRICT: False,
    OPT_DEBUG: False,
    OPT_DEEP_FLUSH: True,
    OPT_GC_PASSES: 3,
    OPT_RESIDUAL_MB: 512,
    OPT_FLUSH_LOG_LEVEL: LOG_LEVEL_SUMMARY,
    OPT_AUTO_CLEAR_REFS: False,
    OPT_FORENSICS: True,
    OPT_FORENSICS_AUTO: False,
    OPT_FORENSICS_DEPTH: 4,
    OPT_FORENSICS_BUDGET: 10.0,
    OPT_FORENSICS_MAX_REPORTS: 20,
    OPT_FORENSICS_REDACT: True,
}


@dataclass(frozen=True)
class GuardSettings:
    """An immutable snapshot of the settings, read once per guard check.

    Deliberately *not* extended with the deep-flush and forensics options. This
    dataclass is rebuilt on every sampling step (spec P-3), so every field added
    here costs one settings lookup per step forever. The flush and forensics
    options are read at most once per flush by :func:`read_flush_settings`,
    which is why they live on :class:`FlushSettings` instead.
    """

    enabled: bool
    headroom_bytes: int
    hard_floor_bytes: int
    auto_unload: bool
    dry_run: bool
    multiplier: float
    pre_cfg_guard: bool
    strict_mode: bool
    debug_logging: bool

    def summary(self) -> str:
        return (
            f"enabled={self.enabled} "
            f"headroom={self.headroom_bytes // MB}MB "
            f"hard_floor={self.hard_floor_bytes // MB}MB "
            f"auto_unload={self.auto_unload} "
            f"dry_run={self.dry_run} "
            f"multiplier={self.multiplier:.2f} "
            f"pre_cfg_guard={self.pre_cfg_guard} "
            f"strict_mode={self.strict_mode}"
        )


@dataclass(frozen=True)
class FlushSettings:
    """Snapshot of the deep-flush and forensics options (spec 17.7 / 18.13).

    Read only at a task boundary or on an explicit user action, never from the
    sampling hot path.
    """

    deep_flush: bool
    max_gc_passes: int
    residual_threshold_bytes: int
    flush_log_level: str

    forensics_enabled: bool
    forensics_auto: bool
    forensics_depth: int
    forensics_time_budget_s: float
    forensics_max_reports: int
    forensics_redact_paths: bool

    def summary(self) -> str:
        return (
            f"deep_flush={self.deep_flush} "
            f"gc_passes={self.max_gc_passes} "
            f"residual_threshold={self.residual_threshold_bytes // MB}MB "
            f"flush_log_level={self.flush_log_level} "
            f"forensics={self.forensics_enabled} "
            f"forensics_auto={self.forensics_auto} "
            f"forensics_depth={self.forensics_depth} "
            f"forensics_budget={self.forensics_time_budget_s:.1f}s "
            f"forensics_max_reports={self.forensics_max_reports} "
            f"redact_paths={self.forensics_redact_paths}"
        )


def _opt(key: str) -> Any:
    """Read one option, falling back to the default outside a live Forge."""
    default = DEFAULTS[key]

    try:
        from modules import shared
    except Exception:
        return default

    return getattr(shared.opts, key, default)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def read_settings() -> GuardSettings:
    """Snapshot the current settings.

    Only in-memory dict lookups and arithmetic - safe for the sampling hot path
    (spec P-3). Malformed values fall back to their defaults rather than
    raising inside a guard check.
    """
    try:
        headroom_mb = int(_opt(OPT_HEADROOM_MB))
    except (TypeError, ValueError):
        headroom_mb = DEFAULTS[OPT_HEADROOM_MB]

    try:
        hard_floor_mb = int(_opt(OPT_HARD_FLOOR_MB))
    except (TypeError, ValueError):
        hard_floor_mb = DEFAULTS[OPT_HARD_FLOOR_MB]

    try:
        multiplier = float(_opt(OPT_MULTIPLIER))
    except (TypeError, ValueError):
        multiplier = DEFAULTS[OPT_MULTIPLIER]

    return GuardSettings(
        enabled=bool(_opt(OPT_ENABLED)),
        headroom_bytes=int(_clamp(headroom_mb, 0, 4096)) * MB,
        hard_floor_bytes=int(_clamp(hard_floor_mb, 0, 4096)) * MB,
        auto_unload=bool(_opt(OPT_AUTO_UNLOAD)),
        dry_run=bool(_opt(OPT_DRY_RUN)),
        multiplier=_clamp(multiplier, 1.0, 2.0),
        pre_cfg_guard=bool(_opt(OPT_PRE_CFG)),
        strict_mode=bool(_opt(OPT_STRICT)),
        debug_logging=bool(_opt(OPT_DEBUG)),
    )


def auto_clear_references_enabled() -> bool:
    """Whether to drop stale reference state at the start of each generation.

    A single bool rather than a settings dataclass: it is read once per
    generation from ``scripts.process()``, and there is nothing to snapshot it
    alongside. Default off - clearing reference state changes what a generation
    is conditioned on, which is not something this extension does uninvited.
    """
    return bool(_opt(OPT_AUTO_CLEAR_REFS))


def _int_opt(key: str, low: int, high: int) -> int:
    try:
        value = int(_opt(key))
    except (TypeError, ValueError):
        value = int(DEFAULTS[key])
    return int(_clamp(value, low, high))


def _float_opt(key: str, low: float, high: float) -> float:
    try:
        value = float(_opt(key))
    except (TypeError, ValueError):
        value = float(DEFAULTS[key])
    return _clamp(value, low, high)


def read_flush_settings() -> FlushSettings:
    """Snapshot the deep-flush and forensics options.

    Never called from the sampling hot path. Like :func:`read_settings`,
    malformed values fall back to their defaults instead of raising: a
    diagnostic must not be the thing that breaks a session.
    """
    level = _opt(OPT_FLUSH_LOG_LEVEL)
    if level not in LOG_LEVELS:
        level = DEFAULTS[OPT_FLUSH_LOG_LEVEL]

    return FlushSettings(
        deep_flush=bool(_opt(OPT_DEEP_FLUSH)),
        max_gc_passes=_int_opt(OPT_GC_PASSES, 1, 5),
        residual_threshold_bytes=_int_opt(OPT_RESIDUAL_MB, 0, 8192) * MB,
        flush_log_level=level,
        forensics_enabled=bool(_opt(OPT_FORENSICS)),
        forensics_auto=bool(_opt(OPT_FORENSICS_AUTO)),
        forensics_depth=_int_opt(OPT_FORENSICS_DEPTH, 1, 8),
        forensics_time_budget_s=_float_opt(OPT_FORENSICS_BUDGET, 1.0, 60.0),
        forensics_max_reports=_int_opt(OPT_FORENSICS_MAX_REPORTS, 1, 200),
        forensics_redact_paths=bool(_opt(OPT_FORENSICS_REDACT)),
    )


def register_settings() -> None:
    """Add the guard's options to Forge's Settings tab."""
    import gradio as gr
    from modules import shared
    from modules.options import categories

    categories.register_category(CATEGORY_ID, "System")

    def add(key: str, info) -> None:
        shared.opts.add_option(key, info)

    add(
        OPT_ENABLED,
        shared.OptionInfo(
            DEFAULTS[OPT_ENABLED],
            "Enable VRAM Guard",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("abort a generation before a diffusion forward that cannot safely fit in VRAM"),
    )
    add(
        OPT_HEADROOM_MB,
        shared.OptionInfo(
            DEFAULTS[OPT_HEADROOM_MB],
            "Required safety headroom (MB)",
            gr.Slider,
            {"minimum": 0, "maximum": 4096, "step": 64},
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("abort when Forge-available memory minus the estimated requirement falls below this"),
    )
    add(
        OPT_HARD_FLOOR_MB,
        shared.OptionInfo(
            DEFAULTS[OPT_HARD_FLOOR_MB],
            "Hard driver-free VRAM floor (MB)",
            gr.Slider,
            {"minimum": 0, "maximum": 4096, "step": 32},
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("emergency circuit breaker on raw driver-reported free VRAM, ignoring reusable Torch blocks"),
    )
    add(
        OPT_AUTO_UNLOAD,
        shared.OptionInfo(
            DEFAULTS[OPT_AUTO_UNLOAD],
            "Auto-unload Forge models after a guard abort",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("unload models and release cached CUDA blocks once the sampling stack has unwound"),
    )
    add(
        OPT_MULTIPLIER,
        shared.OptionInfo(
            DEFAULTS[OPT_MULTIPLIER],
            "Estimate multiplier",
            gr.Slider,
            {"minimum": 1.00, "maximum": 2.00, "step": 0.05},
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("scale up Forge's memory estimate for models whose requirement is consistently under-reported"),
    )
    add(
        OPT_PRE_CFG,
        shared.OptionInfo(
            DEFAULTS[OPT_PRE_CFG],
            "Also check before ControlNet (pre-CFG guard)",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info(
            "adds a second, earlier check that runs before ControlNet hints are computed; "
            "more conservative because it assumes a full cond+uncond batch"
        ),
    )
    add(
        OPT_DRY_RUN,
        shared.OptionInfo(
            DEFAULTS[OPT_DRY_RUN],
            "Dry-run logging (calibration only - NO protection)",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("log what the guard would have aborted and continue anyway; leave this off for normal use"),
    )
    add(
        OPT_STRICT,
        shared.OptionInfo(
            DEFAULTS[OPT_STRICT],
            "Strict mode: abort if the guard check itself fails",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("default is to fail open, letting the generation proceed unprotected for that one check"),
    )
    add(
        OPT_DEBUG,
        shared.OptionInfo(
            DEFAULTS[OPT_DEBUG],
            "Debug logging (log every memory check)",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("very verbose - one console line per sampling step"),
    )

    # ---- Deep VRAM flush (spec 17.7) ----
    add(
        OPT_DEEP_FLUSH,
        shared.OptionInfo(
            DEFAULTS[OPT_DEEP_FLUSH],
            "Use deep flush after a guard abort",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info(
            "measured reclaim sequence - collect before releasing the allocator cache, then collect "
            "and release again; off means the plain unload + cache release used before"
        ),
    )
    add(
        OPT_GC_PASSES,
        shared.OptionInfo(
            DEFAULTS[OPT_GC_PASSES],
            "Maximum GC passes per flush",
            gr.Slider,
            {"minimum": 1, "maximum": 5, "step": 1},
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("one pass is structurally too few: objects freed by a finalizer need the next pass"),
    )
    add(
        OPT_RESIDUAL_MB,
        shared.OptionInfo(
            DEFAULTS[OPT_RESIDUAL_MB],
            "Residual VRAM that counts as a leak (MB)",
            gr.Slider,
            {"minimum": 0, "maximum": 8192, "step": 64},
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("allocator-reserved memory still held after a full flush, above which a leak report is written"),
    )
    add(
        OPT_FLUSH_LOG_LEVEL,
        shared.OptionInfo(
            DEFAULTS[OPT_FLUSH_LOG_LEVEL],
            "Flush console verbosity",
            gr.Dropdown,
            {"choices": list(LOG_LEVELS)},
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("silent logs only a residual over threshold; verbose logs every stage"),
    )

    # ---- Reference images ----
    add(
        OPT_AUTO_CLEAR_REFS,
        shared.OptionInfo(
            DEFAULTS[OPT_AUTO_CLEAR_REFS],
            "Automatically unload reference images a generation did not ask for",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info(
            "for edit models (Krea2 Edit, Qwen-Image-Edit, Flux Kontext, Flux.2 Klein, Anima Edit): "
            "drops reference state carried over from an earlier generation - an img2img input image "
            "leaking into txt2img, or ImageStitch references left behind after you disabled it. "
            "A generation that declares its own reference images is never touched"
        ),
    )

    # ---- Leak attribution logging (spec 18.13) ----
    add(
        OPT_FORENSICS,
        shared.OptionInfo(
            DEFAULTS[OPT_FORENSICS],
            "Write a leak report when memory is not reclaimed",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info(
            "walks the reference graph and names the extension or repo file holding the memory; "
            "written to the extension's logs/ folder, never uploaded"
        ),
    )
    add(
        OPT_FORENSICS_AUTO,
        shared.OptionInfo(
            DEFAULTS[OPT_FORENSICS_AUTO],
            "Also run when Forge reports a leak itself",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info(
            "watches Forge's own 'Potential memory leak detected' log record and analyses "
            "at the next task boundary, never during sampling"
        ),
    )
    add(
        OPT_FORENSICS_DEPTH,
        shared.OptionInfo(
            DEFAULTS[OPT_FORENSICS_DEPTH],
            "Referrer graph depth",
            gr.Slider,
            {"minimum": 1, "maximum": 8, "step": 1},
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("how many hops away from the retained model the analysis looks for a culprit"),
    )
    add(
        OPT_FORENSICS_BUDGET,
        shared.OptionInfo(
            DEFAULTS[OPT_FORENSICS_BUDGET],
            "Analysis time budget (s)",
            gr.Slider,
            {"minimum": 1.0, "maximum": 60.0, "step": 0.5},
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("the analysis stops and marks itself truncated rather than running past this"),
    )
    add(
        OPT_FORENSICS_MAX_REPORTS,
        shared.OptionInfo(
            DEFAULTS[OPT_FORENSICS_MAX_REPORTS],
            "Leak reports to keep",
            gr.Slider,
            {"minimum": 1, "maximum": 200, "step": 1},
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info("older reports in logs/ are deleted once this many newer ones exist"),
    )
    add(
        OPT_FORENSICS_REDACT,
        shared.OptionInfo(
            DEFAULTS[OPT_FORENSICS_REDACT],
            "Redact your home directory in reports",
            section=SECTION,
            category_id=CATEGORY_ID,
        ).info(
            "replaces your home directory with ~ and the Forge folder with <FORGE>; "
            "turn off only for local debugging, never before sharing a report"
        ),
    )

    logger.info(f"{EXTENSION_NAME}: settings registered under Settings > System > VRAM Guard")
