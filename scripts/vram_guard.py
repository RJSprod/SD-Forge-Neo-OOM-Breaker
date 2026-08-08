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
from vram_guard import compatibility, guard, references, settings, task_integration  # noqa: E402

# Importing forensics wires the flush's forensics and capture hooks. The flush
# itself imports neither forensics nor guard: it ships and is useful alone
# (spec 17.1 / F-7).
from vram_guard import flush, forensics  # noqa: E402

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

    try:
        if settings.read_flush_settings().forensics_auto:
            forensics.install_forge_leak_listener()
    except Exception:
        logger.exception(f"{EXTENSION_NAME}: could not attach the Forge leak listener")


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

    def process(self, p, *args, **kwargs):
        """Drop reference state this generation did not ask for.

        Forge calls this before ``p.init()`` and before conditioning is built,
        so whatever is loaded by then belongs to an earlier generation. What
        this generation declares is read from ``p.script_args``, which makes the
        check independent of where this script lands in the callback order.

        Deliberately not gated on ``GUARD_ACTIVE``: the guard needs its whole
        symbol sweep to pass before it may patch a sampling path, but clearing
        reference state needs none of those symbols and degrades to a no-op on
        a build that does not have them.
        """
        try:
            if not settings.auto_clear_references_enabled():
                return

            references.clear_stale_references(p)
        except Exception:
            logger.exception(f"{EXTENSION_NAME}: failed to check for stale reference images")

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


def deep_flush_now() -> str:
    """Manual deep flush (spec F-15). Also usable from the console."""
    report = flush.deep_flush(flush.REASON_MANUAL)
    return report.to_status_line()


def unload_references_now() -> str:
    """Manual reference-image unload. Also usable from the console."""
    report = references.unload_all_references(references.REASON_MANUAL)
    return report.to_status_line()


def diagnose_now() -> str:
    """Deep flush plus an unconditional leak analysis (spec 18.13)."""
    try:
        report, leak = forensics.diagnose_now()
    except Exception:
        logger.exception(f"{EXTENSION_NAME}: leak diagnosis failed")
        return "Leak diagnosis failed - see the console for details."

    lines = report.to_console_lines()
    if leak is not None:
        lines = [f"Verdict: {leak.verdict}"] + leak.verdict_lines() + lines

    return " | ".join(lines)


def on_ui_settings():
    try:
        settings.register_settings()
    except Exception:
        logger.exception(f"{EXTENSION_NAME}: failed to register settings")


def on_ui_tabs():
    """Host the two action buttons.

    Spec F-15 asks for these inside Settings > System > VRAM Guard. Forge
    exposes no supported way for an extension to add a *clickable* component to
    a settings section - ``OptionInfo`` builds value widgets, and the Actions
    block in ``modules/ui_settings.py`` is hardcoded - and spec F-16's rule that
    Forge's own UI stays Forge's rules out patching it. The buttons therefore
    live on their own tab, next to the settings they act on; the settings
    themselves are registered in the section the spec asks for.
    """
    import gradio as gr

    with gr.Blocks(analytics_enabled=False) as ui:
        gr.Markdown(
            "## VRAM Guard\n"
            "Reclaim VRAM and, when it does not come back, find out what is holding it.\n\n"
            "Run these **between** generations: each one acts on Forge's state the moment you "
            "press it, so pressing one mid-generation will affect the generation in flight. "
            "Settings for these live in **Settings > System > VRAM Guard**."
        )

        with gr.Row():
            flush_button = gr.Button("Deep flush VRAM now", variant="primary")
            diagnose_button = gr.Button("Diagnose VRAM leak now")
            unload_refs_button = gr.Button("Unload reference images")

        gr.Markdown(
            "**Unload reference images** clears the reference state edit models "
            "(Krea2 Edit, Qwen-Image-Edit, Flux Kontext, Flux.2 Klein, Anima Edit, Wan I2V) "
            "carry between generations: the img2img input image, ImageStitch's references, "
            "the encoded latents the diffusion model actually reads, and the cached "
            "conditioning built from them. Use it when a generation is influenced by an image "
            "you are no longer showing it. Models stay loaded, so the next generation does not "
            "reload the checkpoint. To have this happen by itself, turn on *Automatically "
            "unload reference images a generation did not ask for* in the settings."
        )

        result = gr.Textbox(
            label="Result",
            lines=6,
            max_lines=20,
            interactive=False,
            show_copy_button=True,
        )

        gr.Markdown(
            "Reports are written to this extension's `logs/` folder and are never uploaded. "
            "They contain no prompts, no seeds and no model, LoRA or checkpoint file names."
        )

        flush_button.click(fn=deep_flush_now, inputs=[], outputs=[result])
        diagnose_button.click(fn=diagnose_now, inputs=[], outputs=[result])
        unload_refs_button.click(fn=unload_references_now, inputs=[], outputs=[result])

    return [(ui, "VRAM Guard", "vram_guard")]


def on_script_unloaded():
    task_integration.uninstall()
    forensics.remove_forge_leak_listener()
    # Weak handles do not retain anything, but a reload should not inherit the
    # previous session's idea of what was leaking.
    forensics.forget_targets()


script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_ui_tabs(on_ui_tabs)
script_callbacks.on_script_unloaded(on_script_unloaded)
