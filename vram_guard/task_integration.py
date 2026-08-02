"""Task-level abort handling and VRAM cleanup (spec section 10).

Forge's ``modules_forge.main_thread.Task.work`` swallows every exception raised
by a major T2I/I2I job and records it in ``main_thread.last_exception``. The
guard needs a branch of its own *before* that generic handler, because Forge
would otherwise print a traceback for a deliberate abort - and, on Torch builds
without ``torch.AcceleratorError``, could classify it as an OOM.

Forge exposes no public task-exception callback, so ``Task.work`` is replaced
with a narrowly scoped patch that delegates every non-guard exception straight
back to the original method. Delegating instead of copying Forge's handler body
means Forge's own error handling keeps working even if it changes upstream.
"""

from typing import Any, Callable, Optional

from . import EXTENSION_NAME, logger
from .guard import ADVICE, VRAMGuardAbort
from .settings import read_settings
from .state import clear_state, get_state, reset_state

PATCH_MARKER = "_forge_neo_vram_guard_task_patch"

_original_work: Optional[Callable] = None

CLEANUP_OK = f"Forge models were unloaded. {ADVICE}"
CLEANUP_FAILED = f"Forge model unload FAILED - see console for details. {ADVICE}"
CLEANUP_DISABLED = f"Automatic model unload is disabled. {ADVICE}"


def _run_cleanup() -> str:
    """Unload Forge models and release cached CUDA blocks.

    Runs only after a guard abort has unwound out of the sampling stack, and at
    most once per trip (spec S-3). A cleanup failure is logged but never hides
    the original abort message (spec section 10).
    """
    state = get_state()

    if not state.cleanup_requested:
        return CLEANUP_DISABLED

    if state.cleanup_done:
        return CLEANUP_OK

    state.cleanup_done = True

    try:
        from backend import memory_management

        memory_management.unload_all_models()
        memory_management.soft_empty_cache()
    except Exception:
        logger.exception("VRAM Guard cleanup failed")
        return CLEANUP_FAILED

    logger.info("VRAM Guard: Forge models unloaded and unused CUDA cache released")
    return CLEANUP_OK


def _final_message(exc: VRAMGuardAbort) -> tuple[str, str]:
    """Return ``(console_message, ui_status_line)`` after running cleanup."""
    state = get_state()
    cleanup_note = _run_cleanup()

    decision = state.decision
    if decision is not None:
        return decision.to_user_message(cleanup_note), decision.to_status_line(cleanup_note)

    # Strict-mode abort, or a trip recorded without a decision: rebuild from the
    # message the guard stored, replacing only its provisional closing line.
    base = state.message or str(exc)
    lines = [line for line in base.split("\n") if line and not line.endswith(ADVICE)]
    lines.append(cleanup_note)

    return "\n".join(lines), " | ".join(lines)


def _handle_abort(task: Any, exc: VRAMGuardAbort) -> None:
    """Report a deliberate abort. No traceback: this is not a crash."""
    from modules_forge import main_thread

    try:
        console_message, status_line = _final_message(exc)
    except Exception:
        # Nothing here may escape: an exception out of Task.work would kill
        # Forge's single worker thread for the rest of the session.
        logger.exception("VRAM Guard: failed to build the abort report")
        console_message = status_line = str(exc).replace("\n", " | ")

    for line in console_message.split("\n"):
        logger.warning(line)

    main_thread.last_exception = status_line
    task.result = None


def _delegate_to_forge(task: Any, exc: BaseException) -> None:
    """Let Forge's own ``Task.work`` handle an exception the guard does not own.

    The job already ran, so the original method is re-entered with a stand-in
    ``func`` that re-raises. That keeps Forge's OOM detection, its
    ``ModuleNotFoundError`` special case, its traceback printing and its
    ``last_exception`` formatting authoritative (spec section 10).
    """
    if _original_work is None:
        # Should be unreachable: the patch is only installed after the original
        # is captured. Never let this escape - an exception out of Task.work
        # would kill Forge's single worker thread for the rest of the session.
        from modules_forge import main_thread

        logger.error("VRAM Guard: original Task.work is missing; reporting the error directly")
        main_thread.last_exception = f"{type(exc).__name__}: {exc}"
        return

    def _reraise(*args, **kwargs):
        raise exc

    original = (task.func, task.args, task.kwargs)
    task.func, task.args, task.kwargs = _reraise, (), {}
    try:
        _original_work(task)
    finally:
        task.func, task.args, task.kwargs = original


def _patched_work(self) -> None:
    from modules_forge import main_thread

    reset_state()
    try:
        try:
            self.result = self.func(*self.args, **self.kwargs)
            main_thread.last_exception = None
        except VRAMGuardAbort as exc:
            _handle_abort(self, exc)
        except Exception as exc:
            _delegate_to_forge(self, exc)
    finally:
        clear_state()


setattr(_patched_work, PATCH_MARKER, True)


def install() -> bool:
    """Patch ``Task.work``. Idempotent; returns True when the patch is active."""
    global _original_work

    from modules_forge import main_thread

    current = main_thread.Task.work

    if getattr(current, PATCH_MARKER, False):
        return True

    _original_work = current
    main_thread.Task.work = _patched_work

    logger.info(f"{EXTENSION_NAME}: task abort handler installed")
    return True


def uninstall() -> None:
    """Restore Forge's original ``Task.work`` (extension reload / unload)."""
    global _original_work

    if _original_work is None:
        return

    try:
        from modules_forge import main_thread

        if getattr(main_thread.Task.work, PATCH_MARKER, False):
            main_thread.Task.work = _original_work
            logger.info(f"{EXTENSION_NAME}: task abort handler removed")
    except Exception:
        logger.exception("VRAM Guard: failed to restore Forge's Task.work")
    finally:
        _original_work = None


def log_startup_settings() -> None:
    logger.info(f"{EXTENSION_NAME}: {read_settings().summary()}")
