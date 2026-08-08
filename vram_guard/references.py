"""Reference-image state reset (README section "Unloading reference images").

Forge Neo's edit models - Flux Kontext, Qwen-Image-Edit, Flux.2 Klein, Anima
Edit, Krea2 Edit and Wan 2.2 I2V - condition a generation on one or more
reference images. None of that state belongs to the generation that set it: it
lives in process-global holders that outlive the tab, the task and the prompt.

The holders, verified against the Forge Neo revision in
``vram_guard.TESTED_FORGE_NEO_COMMIT``:

``sd_model.ini_latent``
    The img2img input image, stashed by every edit engine's
    ``encode_first_stage()`` (``backend/diffusion_engine/krea.py:101-110``).
    It is consumed - and only then set to ``None`` - inside the engine's
    ``get_learned_conditioning()``.

``sd_model.ref_latents``
    Reference images appended by ImageStitch
    (``extensions-builtin/sd_forge_image_stitch/scripts/image_stitch.py:187-205``).
    Cleared only by ``ForgeDiffusionEngine.clear_references()``, which only
    ImageStitch ever calls.

``dynamic_args.ref_latents``
    The encoded latents the diffusion forward actually reads
    (``backend/nn/krea.py:247``, and the equivalent line in every other edit
    model). Cleared per-generation only by the ``else`` branch of the engine's
    ``get_learned_conditioning()``.

``dynamic_args.concat_latent``
    The Wan 2.2 I2V input latent, same lifetime.

``dynamic_args.is_referencing``
    ImageStitch's "the encode running right now is a reference, not an init
    image" flag. It is set True, looped over, then set False - with no
    ``try``/``finally``, so an exception anywhere in that loop (a VAE OOM
    condition on a large reference, an interrupt, a guard abort) leaves it True
    for the rest of the session, and every later img2img input silently becomes
    an accumulating reference instead of an init image.

Two caches keep stale state reachable even when the holders themselves look
right, and both are the reason the leak survives a tab switch:

* ``StableDiffusionProcessing.cached_c`` / ``cached_uc``, and the ``_hr_``
  variants on the txt2img subclass, are *class* attributes shared by the
  txt2img and img2img instances (``modules/processing.py:196-197, 267-268``)
  and persist across generations while ``persistent_cond_cache`` is on - the
  default. A cache hit skips ``get_learned_conditioning()`` entirely, and that
  is the only per-generation code which clears ``dynamic_args.ref_latents`` or
  consumes ``ini_latent``. Forge's own ``clear_prompt_cache()`` does not touch
  the two ``_hr_`` caches.

* ``ImageStitch.cached_parameters`` is likewise a class attribute shared across
  tabs. It has to be reset whenever ``sd_model.ref_latents`` is cleared, or
  ImageStitch will believe its references are still encoded, take its early
  return, and run the generation with no references at all.

Nothing in this module may run under a live sampling stack: the manual action is
a UI click at an idle moment, and the automatic pass runs from
``scripts.process()``, which Forge calls before ``p.init()`` and before any
conditioning is built (``modules/processing.py:917`` vs ``923``/``977``).
Neither site is inside a forward, so unlike the guard's hot path this module may
collect and release the allocator cache.

No entry point here depends on running before or after any other extension's
``process()``. See :func:`clear_stale_references` for why that holds, and why
assuming otherwise would be wrong.

Like the deep flush, no entry point here raises: an exception escaping into
``scripts.process()`` would be reported by Forge as a broken extension, and one
escaping the UI callback would leave the button dead for the session.
"""

import gc
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from . import MB, logger
from .flush import sanitize

REASON_MANUAL = "manual"
REASON_AUTO = "auto-clear"

OUTCOME_OK = "ok"
OUTCOME_PARTIAL = "partial"
OUTCOME_NOTHING = "nothing-to-clear"

#: Human-readable holder names. These are what the console line and the Gradio
#: result box print, so they name the thing the user recognises rather than the
#: attribute path.
HOLDER_INI_LATENT = "img2img input image"
HOLDER_MODEL_REFS = "ImageStitch reference images"
HOLDER_DYNAMIC_REFS = "encoded reference latents"
HOLDER_CONCAT_LATENT = "Wan I2V input latent"
HOLDER_IS_REFERENCING = "stuck is_referencing flag"
HOLDER_COND_CACHE = "conditioning cache"
HOLDER_STITCH_CACHE = "ImageStitch encode cache"


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
@dataclass
class ReferenceReport:
    """What one reset did, in names and numbers.

    Holds only primitives and strings. It must never reference a latent, an
    image or a model: a report that pins the tensors it just dropped would keep
    alive exactly the memory it claims to have released (the ``FlushReport``
    rule, applied here for the same reason).
    """

    reason: str
    outcome: str = OUTCOME_OK
    duration_s: float = 0.0

    cleared: list[str] = field(default_factory=list)
    model_refs_cleared: int = 0
    dynamic_refs_cleared: int = 0
    stuck_flag_reset: bool = False

    driver_free_before_bytes: int = 0
    driver_free_after_bytes: int = 0
    torch_reserved_before_bytes: int = 0
    torch_reserved_after_bytes: int = 0
    released_cache: bool = False

    stage_failures: list[tuple[str, str]] = field(default_factory=list)

    # -- derived ----------------------------------------------------------
    @property
    def reclaimed_bytes(self) -> int:
        return self.driver_free_after_bytes - self.driver_free_before_bytes

    @property
    def cleared_anything(self) -> bool:
        return bool(self.cleared)

    def note(self, holder: str) -> None:
        if holder not in self.cleared:
            self.cleared.append(holder)

    def finalise(self) -> None:
        if self.stage_failures:
            self.outcome = OUTCOME_PARTIAL
        elif not self.cleared:
            self.outcome = OUTCOME_NOTHING

    def to_console_lines(self) -> list[str]:
        if self.outcome == OUTCOME_NOTHING:
            return [f"VRAM Guard: no reference state was loaded ({self.reason}); nothing to unload"]

        lines = [f"VRAM Guard unloaded reference state ({self.reason}) in {self.duration_s:.2f}s"]

        if self.cleared:
            lines.append(f"Cleared: {', '.join(self.cleared)}")

        counts = []
        if self.model_refs_cleared:
            counts.append(f"{self.model_refs_cleared} reference image(s)")
        if self.dynamic_refs_cleared:
            counts.append(f"{self.dynamic_refs_cleared} encoded latent(s)")
        if counts:
            lines.append(f"Dropped: {', '.join(counts)}")

        if self.stuck_flag_reset:
            # Worth its own line: it means an earlier ImageStitch pass raised
            # part-way through, and every img2img input since then has been
            # silently accumulating as a reference.
            lines.append(
                "is_referencing was stuck on - a previous ImageStitch pass failed part-way through, "
                "and img2img inputs have been accumulating as references since then."
            )

        if self.released_cache:
            lines.append(
                f"Driver-free: {_mb(self.driver_free_before_bytes)} MB -> "
                f"{_mb(self.driver_free_after_bytes)} MB    "
                f"Torch reserved: {_mb(self.torch_reserved_before_bytes)} MB -> "
                f"{_mb(self.torch_reserved_after_bytes)} MB"
            )
            lines.append(
                f"Reclaimed: {_mb(self.reclaimed_bytes)} MB (models stay loaded - "
                "the next generation does not reload the checkpoint)"
            )

        for stage, message in self.stage_failures:
            lines.append(f"Stage failed: {stage} - {message}")

        return [sanitize(line) for line in lines]

    def to_status_line(self) -> str:
        """Single line for the Gradio result box."""
        return " | ".join(self.to_console_lines())

    def to_dict(self) -> dict:
        return {
            "reason": self.reason,
            "outcome": self.outcome,
            "duration_s": round(self.duration_s, 4),
            "cleared": list(self.cleared),
            "model_refs_cleared": self.model_refs_cleared,
            "dynamic_refs_cleared": self.dynamic_refs_cleared,
            "stuck_flag_reset": self.stuck_flag_reset,
            "driver_free_before_bytes": self.driver_free_before_bytes,
            "driver_free_after_bytes": self.driver_free_after_bytes,
            "torch_reserved_before_bytes": self.torch_reserved_before_bytes,
            "torch_reserved_after_bytes": self.torch_reserved_after_bytes,
            "released_cache": self.released_cache,
            "reclaimed_bytes": self.reclaimed_bytes,
            "stage_failures": [[stage, message] for stage, message in self.stage_failures],
        }


def _mb(num_bytes: float) -> int:
    return int(num_bytes // MB)


# --------------------------------------------------------------------------
# Host access, all of it defensive
# --------------------------------------------------------------------------
def _record_failure(report: ReferenceReport, stage: str, exc: BaseException) -> None:
    report.stage_failures.append((stage, sanitize(f"{type(exc).__name__}: {exc}")))


def _run_stage(report: ReferenceReport, stage: str, action: Callable[[], Any], default: Any = None) -> Any:
    """Run one step. A failure records itself and does not abort the rest.

    Deliberately a local copy of the flush's helper rather than an import of a
    private name: the two modules ship and are useful independently.
    """
    try:
        return action()
    except Exception as exc:  # noqa: BLE001 - deliberate: no step may escape
        _record_failure(report, stage, exc)
        return default


def _dynamic_args() -> Any:
    from backend.args import dynamic_args

    return dynamic_args


def _current_model() -> Any:
    """The loaded diffusion engine, without triggering a checkpoint load.

    Read through ``sd_models.model_data`` rather than ``shared.sd_model``. On
    Forge Neo the property is a plain passthrough, but the same property in
    upstream A1111 *loads a checkpoint on access* - and an unload action must
    never be the thing that loads a model.
    """
    from modules import sd_models

    return getattr(sd_models.model_data, "sd_model", None)


# --------------------------------------------------------------------------
# The individual holders
# --------------------------------------------------------------------------
def _clear_ini_latent(model: Any) -> bool:
    """Drop the stashed img2img/hires input image. True if one was there."""
    if model is None or getattr(model, "ini_latent", None) is None:
        return False

    model.ini_latent = None
    return True


def _clear_model_refs(model: Any) -> int:
    """Empty ``sd_model.ref_latents``. Returns how many were dropped."""
    if model is None:
        return 0

    refs = getattr(model, "ref_latents", None)
    if not refs:
        return 0

    count = len(refs)
    if hasattr(refs, "clear"):
        # Clear in place: the engine reads ``self.ref_latents`` by name on every
        # pass, but ImageStitch and the engines both alias the list, so keeping
        # one object is less surprising than rebinding.
        refs.clear()
    else:
        model.ref_latents = []

    return count


def _clear_dynamic_refs() -> int:
    """Empty ``dynamic_args.ref_latents``. Returns how many were dropped.

    This is the one the diffusion forward reads, so it is the one that decides
    whether a generation is conditioned on an image at all.
    """
    dynamic_args = _dynamic_args()

    refs = getattr(dynamic_args, "ref_latents", None)
    if not refs:
        return 0

    count = len(refs)
    if hasattr(refs, "clear"):
        refs.clear()
    else:
        dynamic_args.ref_latents = []

    return count


def _clear_concat_latent() -> bool:
    dynamic_args = _dynamic_args()

    if getattr(dynamic_args, "concat_latent", None) is None:
        return False

    dynamic_args.concat_latent = None
    return True


def _read_is_referencing() -> bool:
    return bool(getattr(_dynamic_args(), "is_referencing", False))


def _reset_is_referencing() -> bool:
    dynamic_args = _dynamic_args()

    if not getattr(dynamic_args, "is_referencing", False):
        return False

    dynamic_args.is_referencing = False
    return True


def _empty_cond_slots() -> list:
    """Forge checks ``len(cache) > 2``, so the shape matters, not just the None."""
    return [None, None, None]


def _clear_cond_cache(p: Any = None) -> bool:
    """Drop the conditioning caches, including the two Forge's own helper misses.

    ``StableDiffusionProcessing.clear_prompt_cache()`` resets ``cached_c`` and
    ``cached_uc`` only; ``cached_hr_c`` / ``cached_hr_uc`` on the txt2img
    subclass survive it, so a Hires Fix pass can still reuse conditioning with a
    reference image baked into it.
    """
    from modules import processing

    base = processing.StableDiffusionProcessing
    base.cached_c = _empty_cond_slots()
    base.cached_uc = _empty_cond_slots()

    hires = getattr(processing, "StableDiffusionProcessingTxt2Img", None)
    if hires is not None:
        hires.cached_hr_c = _empty_cond_slots()
        hires.cached_hr_uc = _empty_cond_slots()

    if p is not None:
        # Each instance aliases the class lists at construction time
        # (modules/processing.py:267-268), so rebinding the class attribute
        # alone would leave the pass in flight still reading the old objects.
        for name in ("cached_c", "cached_uc", "cached_hr_c", "cached_hr_uc"):
            if hasattr(p, name):
                setattr(p, name, _empty_cond_slots())

    return True


def _is_stitch_class(cls: type) -> bool:
    """Is this script class ImageStitch?

    One predicate, used by both the "reset its cache" path and the "what does
    this pass declare" path. If the two disagreed, a build where only one of
    them recognised ImageStitch would clear the references while believing none
    were declared - or the reverse.

    Matched by name first, and by shape second so a rename upstream does not
    silently turn the whole feature off.
    """
    if cls.__name__ == "ImageStitch":
        return True

    return hasattr(cls, "cached_parameters") and hasattr(cls, "reset_references")


def _stitch_classes() -> list[type]:
    """Every loaded ImageStitch script class, found through Forge's runners.

    ImageStitch lives in ``extensions-builtin`` and is loaded under a synthetic
    module name, so it cannot be imported by path. The script runners hold live
    instances, and ``cached_parameters`` is a class attribute, so the class is
    what has to be reset.
    """
    from modules import scripts

    found: list[type] = []

    for runner_name in ("scripts_txt2img", "scripts_img2img"):
        runner = getattr(scripts, runner_name, None)
        for script in list(getattr(runner, "alwayson_scripts", None) or ()):
            cls = type(script)
            if cls not in found and _is_stitch_class(cls):
                found.append(cls)

    return found


def _reset_stitch_cache() -> bool:
    """Make ImageStitch re-encode its references on the next generation.

    Mandatory whenever ``sd_model.ref_latents`` is cleared: ImageStitch returns
    early when its cache key still matches, so without this it would decline to
    re-encode and the generation would run with no references at all.
    """
    reset_any = False

    for cls in _stitch_classes():
        if getattr(cls, "cached_parameters", None) is not None:
            cls.cached_parameters = None
            reset_any = True

    return reset_any


# --------------------------------------------------------------------------
# Measurement (manual action only)
# --------------------------------------------------------------------------
def _resolve_device() -> Any:
    try:
        from backend import memory_management
    except Exception:  # noqa: BLE001 - fall through to the Torch default
        memory_management = None

    if memory_management is not None:
        getter = getattr(memory_management, "get_torch_device", None)
        if callable(getter):
            try:
                return getter()
            except Exception:  # noqa: BLE001
                pass

    import torch

    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def _measure(device: Any) -> tuple[int, int]:
    """``(driver_free, torch_reserved)``. ``(0, 0)`` on a non-CUDA device."""
    if str(getattr(device, "type", "")) != "cuda":
        return 0, 0

    import torch

    free, _total = torch.cuda.mem_get_info(device)

    reserved = 0
    getter = getattr(torch.cuda, "memory_reserved", None)
    if callable(getter):
        reserved = int(getter(device))

    return int(free), reserved


def _release_cache(device: Any) -> bool:
    """Collect, then hand the freed blocks back to the driver.

    Order matters and is the same lesson the deep flush encodes: releasing
    before the collect leaves whatever the collect frees parked in Torch's
    caching allocator with nothing to hand it back.
    """
    gc.collect()

    if str(getattr(device, "type", "")) != "cuda":
        return False

    from backend import memory_management

    memory_management.soft_empty_cache()
    return True


# --------------------------------------------------------------------------
# Entry point 1: the manual action
# --------------------------------------------------------------------------
def unload_all_references(reason: str = REASON_MANUAL, *, release_cache: bool = True) -> ReferenceReport:
    """Drop every reference holder, unconditionally. Never raises.

    This is what the **Unload reference images** button runs. It does not unload
    models: the encoded latents are what pin VRAM here, and making the user pay
    a checkpoint reload to clear a reference image would be a worse trade than
    the one they asked for.
    """
    report = ReferenceReport(reason=reason)
    started = time.monotonic()

    try:
        _unload_all(report, release_cache)
    except Exception as exc:  # noqa: BLE001 - the outermost net
        _record_failure(report, "unload-references", exc)
    finally:
        report.duration_s = time.monotonic() - started

    report.finalise()

    for line in report.to_console_lines():
        logger.info(line)

    return report


def _unload_all(report: ReferenceReport, release_cache: bool) -> None:
    device = _run_stage(report, "device", _resolve_device)

    if release_cache:
        before = _run_stage(report, "measure-before", lambda: _measure(device), (0, 0))
        report.driver_free_before_bytes, report.torch_reserved_before_bytes = before

    model = _run_stage(report, "model", _current_model)

    if _run_stage(report, HOLDER_INI_LATENT, lambda: _clear_ini_latent(model), False):
        report.note(HOLDER_INI_LATENT)

    count = _run_stage(report, HOLDER_MODEL_REFS, lambda: _clear_model_refs(model), 0)
    if count:
        report.model_refs_cleared = count
        report.note(HOLDER_MODEL_REFS)

    count = _run_stage(report, HOLDER_DYNAMIC_REFS, _clear_dynamic_refs, 0)
    if count:
        report.dynamic_refs_cleared = count
        report.note(HOLDER_DYNAMIC_REFS)

    if _run_stage(report, HOLDER_CONCAT_LATENT, _clear_concat_latent, False):
        report.note(HOLDER_CONCAT_LATENT)

    if _run_stage(report, HOLDER_IS_REFERENCING, _reset_is_referencing, False):
        report.stuck_flag_reset = True
        report.note(HOLDER_IS_REFERENCING)

    # The conditioning cache is always reset, even when nothing above was
    # holding anything: a cache hit is precisely how conditioning with an image
    # baked into it outlives the holder it came from. Resetting an already-empty
    # cache is not worth reporting, though, so it only counts as "cleared" when
    # something else was - otherwise a clean session would never report
    # nothing-to-clear.
    held_state = report.cleared_anything

    if _run_stage(report, HOLDER_COND_CACHE, lambda: _clear_cond_cache(None), False) and held_state:
        report.note(HOLDER_COND_CACHE)

    # This one reports itself accurately: it only returns True when a cache key
    # was actually set, which means ImageStitch really was holding references.
    if _run_stage(report, HOLDER_STITCH_CACHE, _reset_stitch_cache, False):
        report.note(HOLDER_STITCH_CACHE)

    if release_cache and report.cleared_anything:
        report.released_cache = _run_stage(report, "release-cache", lambda: _release_cache(device), False)
        after = _run_stage(report, "measure-after", lambda: _measure(device), (0, 0))
        report.driver_free_after_bytes, report.torch_reserved_after_bytes = after


# --------------------------------------------------------------------------
# Entry point 2: the automatic pass
# --------------------------------------------------------------------------
def _declares_stitch_references(p: Any) -> Optional[bool]:
    """Does this pass declare ImageStitch references?

    ``True``/``False`` when it could be determined, ``None`` when it could not -
    and ``None`` must be treated as "leave everything alone". Wiping a reference
    the user did declare is a far worse failure than leaving a stale one.
    """
    runner = getattr(p, "scripts", None)
    alwayson = getattr(runner, "alwayson_scripts", None)
    script_args = getattr(p, "script_args", None)

    if alwayson is None or script_args is None:
        return None

    for script in list(alwayson):
        if not _is_stitch_class(type(script)):
            continue

        start = getattr(script, "args_from", None)
        end = getattr(script, "args_to", None)
        if start is None or end is None:
            return None

        own = script_args[start:end]
        if len(own) < 2:
            return None

        # ui() returns [enable, references, max_dim].
        enable, references = own[0], own[1]
        return bool(enable) and bool(references)

    # ImageStitch is not installed, so it declares nothing.
    return False


def _declares_own_input(p: Any) -> bool:
    """Does this pass supply its own input image?

    img2img always does. txt2img does only through ``firstpass_image``; its
    Hires Fix encode happens later and Forge nulls ``ini_latent`` itself
    immediately afterwards (``modules/processing.py:1365`` and ``:1515``).
    """
    if getattr(p, "init_images", None):
        return True

    return getattr(p, "firstpass_image", None) is not None


def clear_stale_references(p: Any) -> ReferenceReport:
    """Drop reference state this pass did not ask for. Never raises.

    Runs from ``scripts.process()``, which Forge calls before ``p.init()`` and
    before any conditioning is built (``modules/processing.py:917`` vs ``923``
    and ``977``). So this pass has not yet stashed its own input image, and
    ``ini_latent`` holding one means it came from an earlier generation.

    This does *not* depend on running before ImageStitch's own ``process()``,
    and must not: ``sorting_priority`` orders the UI accordion layout
    (``modules/scripts.py:708``), while callback dispatch order comes from
    script load order and ``metadata.ini`` instructions, which no extension
    should assume. What makes the order irrelevant is that the declaration is
    read from ``p.script_args`` - the values the user set in the UI for this
    pass - rather than from the state ImageStitch produces from them. Those
    values say the same thing whether ImageStitch has run yet or not.
    """
    report = ReferenceReport(reason=REASON_AUTO)
    started = time.monotonic()

    try:
        _clear_stale(report, p)
    except Exception as exc:  # noqa: BLE001 - the outermost net
        _record_failure(report, "auto-clear", exc)
    finally:
        report.duration_s = time.monotonic() - started

    report.finalise()

    if report.cleared_anything or report.stage_failures:
        for line in report.to_console_lines():
            logger.info(line)

    return report


def _clear_stale(report: ReferenceReport, p: Any) -> None:
    # R-1. A stuck flag is unambiguous. ImageStitch sets it True and back to
    # False inside one process() call, and Forge dispatches process() callbacks
    # sequentially on a single thread - so no other script can ever observe it
    # mid-loop. True here means an ImageStitch pass, this one or an earlier one,
    # raised between the two assignments. Safe to reset whatever this pass
    # declares, and worth reporting because it explains the symptom.
    if _run_stage(report, HOLDER_IS_REFERENCING, _reset_is_referencing, False):
        report.stuck_flag_reset = True
        report.note(HOLDER_IS_REFERENCING)

    stitch = _run_stage(report, "read-imagestitch", lambda: _declares_stitch_references(p), None)
    own_input = _run_stage(report, "read-input", lambda: _declares_own_input(p), True)

    model = _run_stage(report, "model", _current_model)

    drop_encoded = False

    # R-2. ImageStitch is not contributing to this pass, so anything in
    # sd_model.ref_latents is a leftover. Only act on a definite False:
    # None means the declaration could not be read.
    if stitch is False:
        count = _run_stage(report, HOLDER_MODEL_REFS, lambda: _clear_model_refs(model), 0)
        if count:
            report.model_refs_cleared = count
            report.note(HOLDER_MODEL_REFS)
            drop_encoded = True

            if _run_stage(report, HOLDER_STITCH_CACHE, _reset_stitch_cache, False):
                report.note(HOLDER_STITCH_CACHE)

    # R-3. This pass has no input image of its own, so a stashed one belongs to
    # an earlier generation - the img2img -> txt2img carry-over.
    if not own_input:
        if _run_stage(report, HOLDER_INI_LATENT, lambda: _clear_ini_latent(model), False):
            report.note(HOLDER_INI_LATENT)
            drop_encoded = True

    # R-4. This pass declares no reference of any kind, so encoded latents left
    # in dynamic_args would condition it on an image that is not on screen.
    declares_nothing = stitch is False and not own_input

    if declares_nothing:
        drop_encoded = True

        if _run_stage(report, HOLDER_CONCAT_LATENT, _clear_concat_latent, False):
            report.note(HOLDER_CONCAT_LATENT)

    if drop_encoded:
        count = _run_stage(report, HOLDER_DYNAMIC_REFS, _clear_dynamic_refs, 0)
        if count:
            report.dynamic_refs_cleared = count
            report.note(HOLDER_DYNAMIC_REFS)

    # R-5. Whenever reference state was actually dropped, the conditioning built
    # from it goes too. Dropping the latents alone would be worse than doing
    # nothing: a cache hit skips the re-encode, so the pass would still run with
    # the image in its conditioning.
    #
    # Conditional on something having been cleared, not on drop_encoded: a
    # generation that carries no stale state must cost nothing, and resetting
    # the cache on every pass would mean re-encoding the prompt every time. The
    # generation that filled the cache is the one that had live holders, so the
    # first pass to clear those holders also clears the cache it produced. The
    # one gap - turning this setting on while a cache built with a reference is
    # already warm - is what the manual button is for.
    if report.cleared_anything:
        if _run_stage(report, HOLDER_COND_CACHE, lambda: _clear_cond_cache(p), False):
            report.note(HOLDER_COND_CACHE)
