"""Forge Neo VRAM Guard - extension entry point.

Installs the guard hooks on the UNet patcher before every sampling pass and
wires the task-level abort handler into Forge's worker thread.
"""

import os
import sys

# Forge puts an extension's base directory on sys.path when it loads
# scripts/*.py; add it defensively so the vram_guard package resolves even if
# this module is imported some other way.
_EXTENSION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXTENSION_DIR not in sys.path:
    sys.path.insert(0, _EXTENSION_DIR)

from modules import script_callbacks, scripts  # noqa: E402

from vram_guard import EXTENSION_NAME, logger  # noqa: E402
from vram_guard import compatibility, guard, settings, task_integration  # noqa: E402

#: Result of the startup symbol sweep. When this fails nothing is patched and
#: the guard stays inert for the whole session (spec G-8 / section 12).
COMPATIBILITY = compatibility.check_compatibility()

GUARD_ACTIVE = False

if COMPATIBILITY.ok:
    try:
        GUARD_ACTIVE = task_integration.install()
    except Exception:
        logger.exception(f"{EXTENSION_NAME} disabled - failed to install the task abort handler")
        GUARD_ACTIVE = False

if GUARD_ACTIVE:
    task_integration.log_startup_settings()


class VRAMGuardScript(scripts.Script):
    """Always-on script that installs the guard on each sampling pass."""

    sorting_priority = 19

    # No per-generation controls: the guard's settings are global safety limits
    # and live in Settings > System > VRAM Guard.
    create_group = False

    def __init__(self):
        self._logged_install_for: int = 0

    def title(self):
        return EXTENSION_NAME

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        return []

    def process_before_every_sampling(self, p, *args, **kwargs):
        if not GUARD_ACTIVE:
            return

        if not settings.read_settings().enabled:
            return

        unet, problem = compatibility.resolve_unet(p)
        if unet is None:
            logger.error(f"{EXTENSION_NAME}: guard not installed for this pass - {problem}")
            return

        try:
            outcome = guard.install_guard(unet)
        except Exception:
            logger.exception(f"{EXTENSION_NAME}: failed to install the guard hooks for this pass")
            return

        # One line per patcher, not per pass, so Hires Fix does not double-log.
        if id(unet) != self._logged_install_for:
            self._logged_install_for = id(unet)
            logger.info(f"{EXTENSION_NAME}: {outcome}")


def on_ui_settings():
    try:
        settings.register_settings()
    except Exception:
        logger.exception(f"{EXTENSION_NAME}: failed to register settings")


def on_script_unloaded():
    task_integration.uninstall()


script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_script_unloaded(on_script_unloaded)
