"""Decision logic, the abort exception, and the model-function wrapper.

Everything here runs inside the sampling hot path, so the successful path does
nothing but arithmetic and two in-process memory-statistic queries. No CUDA
synchronisation, no cache flush, no model unload, no polling (spec section 9).
"""

import math
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Optional

from . import MB, logger
from .settings import GuardSettings, read_settings

#: Marker attribute used to recognise our own hooks and avoid double-wrapping.
GUARD_MARKER = "_forge_neo_vram_guard"

STAGE_UNET_FORWARD = "unet-forward"
STAGE_PRE_CFG = "pre-cfg"

#: Closing advice appended to every user-facing abort message.
ADVICE = "Reduce resolution, batch size, or active GPU modules before retrying."


class VRAMGuardAbort(Exception):
    """Raised to stop a generation *before* the next GPU allocation.

    Deliberately derived from ``Exception`` rather than the spec's illustrative
    ``RuntimeError``: Forge's ``memory_management.is_oom()`` treats any
    ``RuntimeError`` as a CUDA out-of-memory error on Torch builds without
    ``torch.AcceleratorError``. An intentional guard abort must never be
    reported as an OOM (spec NG-1), so it stays off that branch entirely.

    For the same reason the message must never contain the phrase that
    ``is_oom()`` string-matches on; see ``test_guard.py``.
    """


def _mb_floor(num_bytes: float) -> int:
    """Megabytes, rounded down - never overstates memory that is available."""
    return int(math.floor(num_bytes / MB))


def _mb_ceil(num_bytes: float) -> int:
    """Megabytes, rounded up - never understates memory that is required."""
    return int(math.ceil(num_bytes / MB))


@dataclass
class GuardDecision:
    """Structured diagnostics for one guard check (spec section 7B)."""

    should_abort: bool
    reason: str
    stage: str
    device: Any
    input_shape: list[int]
    estimated_required_bytes: int
    adjusted_required_bytes: int
    forge_free_bytes: int
    torch_reusable_bytes: int
    driver_free_bytes: int
    total_vram_bytes: int
    safety_headroom_bytes: int
    hard_floor_bytes: int
    projected_headroom_bytes: int
    reason_codes: tuple[str, ...] = ()

    def to_user_message(self, cleanup_note: str) -> str:
        """The multi-line console/UI message required by spec section 11."""
        return "\n".join(
            (
                "VRAM Guard stopped generation before GPU allocation.",
                f"Estimated next operation: {_mb_ceil(self.adjusted_required_bytes)} MB",
                f"Forge-available memory: {_mb_floor(self.forge_free_bytes)} MB",
                f"Driver-free memory: {_mb_floor(self.driver_free_bytes)} MB",
                f"Required safety headroom: {_mb_floor(self.safety_headroom_bytes)} MB",
                f"Hard driver-free floor: {_mb_floor(self.hard_floor_bytes)} MB",
                f"Trigger: {self.reason} (checked at {self.stage})",
                cleanup_note,
            )
        )

    def to_status_line(self, cleanup_note: str) -> str:
        """Single-line variant.

        Forge renders ``main_thread.last_exception`` inside an HTML ``div``,
        where newlines collapse to spaces; joining the fields with a visible
        separator keeps the status readable in the browser.
        """
        return " | ".join(line for line in self.to_user_message(cleanup_note).split("\n") if line)

    def to_debug_line(self) -> str:
        return (
            f"stage={self.stage} shape={self.input_shape} "
            f"estimated={_mb_ceil(self.estimated_required_bytes)}MB "
            f"adjusted={_mb_ceil(self.adjusted_required_bytes)}MB "
            f"forge_free={_mb_floor(self.forge_free_bytes)}MB "
            f"torch_reusable={_mb_floor(self.torch_reusable_bytes)}MB "
            f"driver_free={_mb_floor(self.driver_free_bytes)}MB "
            f"total={_mb_floor(self.total_vram_bytes)}MB "
            f"projected={_mb_floor(self.projected_headroom_bytes)}MB "
            f"headroom={_mb_floor(self.safety_headroom_bytes)}MB "
            f"floor={_mb_floor(self.hard_floor_bytes)}MB "
            f"abort={self.should_abort}"
        )


_REASON_TEXT = {
    "headroom": "projected headroom below the required safety headroom",
    "driver_floor": "driver-free memory below the hard floor",
}


def evaluate(
    model: Any,
    input_shape: list[int],
    device: Any,
    settings: GuardSettings,
    stage: str = STAGE_UNET_FORWARD,
) -> GuardDecision:
    """Decide whether the next protected operation may run.

    Uses the same estimate Forge itself uses in ``calc_cond_uncond_batch`` so
    the guard and Forge's batch selection agree on what the operation costs.
    """
    import torch

    from backend import memory_management

    estimated = int(model.memory_required(input_shape))
    adjusted = int(math.ceil(estimated * settings.multiplier))

    forge_free, torch_reusable = memory_management.get_free_memory(device, torch_free_too=True)
    driver_free, total_vram = torch.cuda.mem_get_info(device)

    projected = forge_free - adjusted

    codes: list[str] = []
    if projected < settings.headroom_bytes:
        codes.append("headroom")
    if driver_free < settings.hard_floor_bytes:
        codes.append("driver_floor")

    reason = "; ".join(_REASON_TEXT[code] for code in codes) if codes else "sufficient memory"

    return GuardDecision(
        should_abort=bool(codes),
        reason=reason,
        reason_codes=tuple(codes),
        stage=stage,
        device=device,
        input_shape=list(input_shape),
        estimated_required_bytes=estimated,
        adjusted_required_bytes=adjusted,
        forge_free_bytes=int(forge_free),
        torch_reusable_bytes=int(torch_reusable),
        driver_free_bytes=int(driver_free),
        total_vram_bytes=int(total_vram),
        safety_headroom_bytes=settings.headroom_bytes,
        hard_floor_bytes=settings.hard_floor_bytes,
        projected_headroom_bytes=int(projected),
    )


def _resolve_model(apply_model: Any, fallback: Optional[Any]) -> Optional[Any]:
    """Find the object exposing ``memory_required`` for this forward.

    The sampler hands the wrapper ``model.apply_model`` as a bound method, so
    ``__self__`` is the live ``KModel``. Preferring it over a captured patcher
    keeps the wrapper correct after a checkpoint swap and avoids holding a
    strong reference to an obsolete patcher (spec section 8).
    """
    owner = getattr(apply_model, "__self__", None)
    if owner is not None and callable(getattr(owner, "memory_required", None)):
        return owner

    if fallback is not None and callable(getattr(fallback, "memory_required", None)):
        return fallback

    return None


def _handle_check_failure(exc: Exception, settings: GuardSettings, stage: str) -> None:
    """Apply the failure policy for a guard check that itself blew up (spec S-4).

    Default is fail-open: the generation proceeds unprotected and the failure is
    logged loudly, once per task. Strict mode fails closed instead.
    """
    from .state import get_state

    state = get_state()

    if settings.strict_mode:
        logger.error(f"VRAM Guard check failed at {stage} ({type(exc).__name__}: {exc})", exc_info=True)

        message = "\n".join(
            (
                "VRAM Guard stopped generation before GPU allocation.",
                f"The memory check itself failed at {stage} ({type(exc).__name__}: {exc}).",
                "Strict mode is enabled, so the generation was aborted instead of running unprotected.",
                ADVICE,
            )
        )
        state.tripped = True
        state.message = message
        state.decision = None
        state.cleanup_requested = settings.auto_unload
        raise VRAMGuardAbort(message)

    # Fail open: preserve Forge's behaviour for this one check, but say so.
    # Logged once per task so a broken check cannot spam the console per step.
    if not state.check_failure_logged:
        state.check_failure_logged = True
        logger.error(f"VRAM Guard check failed at {stage} ({type(exc).__name__}: {exc})", exc_info=True)
        logger.warning("VRAM Guard protection FAILED; this generation is running UNPROTECTED")


def _trip(decision: GuardDecision, settings: GuardSettings) -> None:
    """Record the abort on the task state and raise.

    Cleanup deliberately does not happen here: the sampling stack is still on
    the call stack and unloading models under it is exactly what spec G-3
    forbids. ``task_integration`` does it after the exception has unwound, and
    re-renders this message with the real cleanup outcome.
    """
    from .state import get_state

    pending_note = (
        f"Unloading Forge models... {ADVICE}"
        if settings.auto_unload
        else f"Automatic model unload is disabled. {ADVICE}"
    )
    message = decision.to_user_message(pending_note)

    state = get_state()
    state.tripped = True
    state.message = message
    state.decision = decision
    state.cleanup_requested = settings.auto_unload

    raise VRAMGuardAbort(message)


def check(
    model: Any,
    input_shape: list[int],
    device: Any,
    settings: GuardSettings,
    stage: str,
) -> None:
    """Run one guard check. Returns normally when the operation may proceed."""
    try:
        decision = evaluate(model, input_shape, device, settings, stage=stage)
    except Exception as exc:
        _handle_check_failure(exc, settings, stage)
        return

    if settings.debug_logging:
        logger.info(f"VRAM Guard check: {decision.to_debug_line()}")

    if not decision.should_abort:
        return

    if settings.dry_run:
        logger.warning(
            "VRAM Guard DRY RUN - would have aborted, continuing anyway (this run is UNSAFE): "
            f"{decision.to_debug_line()}"
        )
        logger.warning(f"VRAM Guard DRY RUN reason: {decision.reason}")
        return

    _trip(decision, settings)


def make_guard_wrapper(unet: Any, previous: Optional[Callable]) -> Callable:
    """Build the ``model_function_wrapper`` that guards the diffusion forward."""
    try:
        unet_ref = weakref.ref(unet)
    except TypeError:
        unet_ref = None

    def call_next(apply_model, call):
        if previous is not None:
            try:
                return previous(apply_model, call)
            except TypeError as exc:
                # A TypeError whose traceback stops at this frame never entered
                # the callee: the chained wrapper does not accept Forge's
                # (apply_model, call) signature. Anything raised inside it has a
                # deeper traceback and is passed through untouched.
                if exc.__traceback__ is not None and exc.__traceback__.tb_next is None:
                    logger.error(
                        "VRAM Guard: the previously installed model_function_wrapper "
                        f"({getattr(previous, '__qualname__', previous)!r}) rejected Forge's call signature"
                    )
                raise

        return apply_model(call["input"], call["timestep"], **call["c"])

    def wrapper(apply_model, call):
        settings = read_settings()

        input_tensor = call.get("input") if isinstance(call, dict) else None

        if not settings.enabled or input_tensor is None:
            return call_next(apply_model, call)

        device = getattr(input_tensor, "device", None)
        if device is None or getattr(device, "type", None) != "cuda":
            return call_next(apply_model, call)

        model = _resolve_model(apply_model, unet_ref() if unet_ref is not None else None)
        if model is None:
            logger.error("VRAM Guard: no model exposing memory_required() for this forward; check skipped")
            return call_next(apply_model, call)

        check(model, list(input_tensor.shape), device, settings, STAGE_UNET_FORWARD)

        return call_next(apply_model, call)

    setattr(wrapper, GUARD_MARKER, True)
    wrapper._previous_wrapper = previous

    return wrapper


def make_pre_cfg_guard(unet: Any) -> Callable:
    """Build the optional pre-CFG guard (spec section 13, Phase 1.1).

    Forge computes ControlNet hints inside ``calc_cond_uncond_batch``, *before*
    the model function wrapper runs, so the wrapper alone cannot stop a
    ControlNet allocation. ``sampler_pre_cfg_function`` is a public patcher hook
    that fires earlier, at the top of ``sampling_function_inner``.

    The batch shape is projected the same way ``sampling_prepare`` does it:
    cond and uncond both run unless Forge's CFG-1 optimisation dropped uncond.
    """
    # Weak, because this hook is stored on the patcher's own model_options: a
    # strong capture would make the patcher part of a reference cycle with it.
    try:
        unet_ref = weakref.ref(unet)
    except TypeError:
        unet_ref = None

    def pre_cfg(model, cond, uncond, x, timestep, model_options):
        unchanged = (model, cond, uncond, x, timestep, model_options)

        settings = read_settings()
        if not settings.enabled or not settings.pre_cfg_guard:
            return unchanged

        device = getattr(x, "device", None)
        if device is None or getattr(device, "type", None) != "cuda":
            return unchanged

        target = model
        if not callable(getattr(target, "memory_required", None)):
            patcher = unet_ref() if unet_ref is not None else None
            target = getattr(patcher, "model", None)

        if target is None or not callable(getattr(target, "memory_required", None)):
            logger.error("VRAM Guard: no model exposing memory_required() for the pre-CFG check; skipped")
            return unchanged

        shape = list(x.shape)
        batch_multiplier = 1 if uncond is None else 2
        projected_shape = [batch_multiplier * shape[0]] + shape[1:]

        check(target, projected_shape, device, settings, STAGE_PRE_CFG)

        return unchanged

    setattr(pre_cfg, GUARD_MARKER, True)

    return pre_cfg


def install_guard(unet: Any) -> str:
    """Install the guard hooks on ``unet``, chaining anything already there.

    Returns a short description of what happened, for logging. Safe to call on
    every sampling pass: hooks are installed at most once per patcher, so the
    wrapper chain never grows (spec P-5).
    """
    actions: list[str] = []

    previous = unet.model_options.get("model_function_wrapper")

    if getattr(previous, GUARD_MARKER, False):
        actions.append("wrapper already installed")
    else:
        if previous is not None and not callable(previous):
            logger.error(
                f"VRAM Guard: existing model_function_wrapper {previous!r} is not callable; "
                "it will be replaced rather than chained"
            )
            previous = None

        unet.set_model_unet_function_wrapper(make_guard_wrapper(unet, previous))
        actions.append("wrapper installed (chained)" if previous is not None else "wrapper installed")

    if not callable(getattr(unet, "set_model_sampler_pre_cfg_function", None)):
        actions.append("pre-CFG guard unavailable on this Forge build")
        return "; ".join(actions)

    pre_cfg_functions = unet.model_options.get("sampler_pre_cfg_function") or []
    if any(getattr(fn, GUARD_MARKER, False) for fn in pre_cfg_functions):
        actions.append("pre-CFG guard already installed")
    else:
        unet.set_model_sampler_pre_cfg_function(make_pre_cfg_guard(unet))
        actions.append("pre-CFG guard installed")

    return "; ".join(actions)
