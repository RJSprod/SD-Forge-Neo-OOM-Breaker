"""Startup and install-time compatibility checks (spec section 12).

The guard reaches into Forge's internal backend, so every symbol it depends on
is verified before anything is patched. If a single requirement is missing the
extension disables itself completely rather than half-installing: a partially
patched ``Task.work`` combined with a live guard wrapper could let a
``VRAMGuardAbort`` escape into Forge's generic exception handler.
"""

import importlib
from dataclasses import dataclass, field
from typing import Any, Optional

from . import EXTENSION_NAME, TESTED_FORGE_NEO_COMMIT, logger

# (module path, dotted attribute path) pairs that must all resolve at startup.
#
# Note: the spec lists ``backend.patcher.base.UnetPatcher``, but in Forge Neo
# ``UnetPatcher`` lives in ``backend.patcher.unet`` and inherits the wrapper
# setter from ``ModelPatcher`` in ``backend.patcher.base``. Both the definition
# site and the class the sampler actually uses are checked.
REQUIRED_SYMBOLS: tuple[tuple[str, str], ...] = (
    ("backend.memory_management", "get_free_memory"),
    ("backend.memory_management", "unload_all_models"),
    ("backend.memory_management", "soft_empty_cache"),
    ("modules_forge.main_thread", "Task"),
    ("modules_forge.main_thread", "Task.work"),
    ("backend.patcher.base", "ModelPatcher.set_model_unet_function_wrapper"),
    ("backend.patcher.base", "ModelPatcher.set_model_sampler_pre_cfg_function"),
    ("backend.patcher.unet", "UnetPatcher.set_model_unet_function_wrapper"),
)


@dataclass
class CompatibilityReport:
    """Outcome of the startup symbol sweep."""

    ok: bool = False
    missing: list[str] = field(default_factory=list)
    checked: int = 0

    def describe(self) -> str:
        if self.ok:
            return f"{self.checked} required Forge symbols present"
        return "missing Forge symbol(s): " + ", ".join(self.missing)


def _resolve(module_path: str, attribute_path: str) -> Any:
    module = importlib.import_module(module_path)

    target: Any = module
    for part in attribute_path.split("."):
        target = getattr(target, part)

    return target


def check_compatibility() -> CompatibilityReport:
    """Verify every Forge symbol the guard depends on.

    Returns a report; the caller must not patch anything unless ``ok`` is True.
    """
    report = CompatibilityReport(checked=len(REQUIRED_SYMBOLS))

    for module_path, attribute_path in REQUIRED_SYMBOLS:
        try:
            _resolve(module_path, attribute_path)
        except Exception as exc:
            report.missing.append(f"{module_path}.{attribute_path} ({type(exc).__name__})")

    report.ok = not report.missing

    if report.ok:
        logger.info(
            f"{EXTENSION_NAME}: compatibility checks passed "
            f"({report.checked} symbols, tested against Forge Neo {TESTED_FORGE_NEO_COMMIT[:10]})"
        )
    else:
        logger.error(f"{EXTENSION_NAME} disabled - {report.describe()}")
        logger.error(
            f"{EXTENSION_NAME}: this Forge Neo build is not supported; "
            "Forge will continue normally without VRAM protection."
        )

    return report


# Runtime attributes checked on the processing object before a wrapper install.
_PROCESSING_REQUIREMENTS: tuple[str, ...] = (
    "sd_model",
    "sd_model.forge_objects",
    "sd_model.forge_objects.unet",
    "sd_model.forge_objects.unet.model",
    "sd_model.forge_objects.unet.model.memory_required",
    "sd_model.forge_objects.unet.model_options",
)


def resolve_unet(p: Any) -> tuple[Optional[Any], Optional[str]]:
    """Return ``(unet, None)`` for a usable processing object, else ``(None, reason)``.

    Called on every sampling pass, so it stays allocation-free and never raises.
    """
    for attribute_path in _PROCESSING_REQUIREMENTS:
        target: Any = p
        for part in attribute_path.split("."):
            target = getattr(target, part, None)
            if target is None:
                return None, f"p.{attribute_path} is unavailable"

    unet = p.sd_model.forge_objects.unet

    if not callable(getattr(unet, "set_model_unet_function_wrapper", None)):
        return None, "unet.set_model_unet_function_wrapper is unavailable"

    if not isinstance(getattr(unet, "model_options", None), dict):
        return None, "unet.model_options is not a dict"

    return unet, None
