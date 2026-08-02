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
}


@dataclass(frozen=True)
class GuardSettings:
    """An immutable snapshot of the settings, read once per guard check."""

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

    logger.info(f"{EXTENSION_NAME}: settings registered under Settings > System > VRAM Guard")
