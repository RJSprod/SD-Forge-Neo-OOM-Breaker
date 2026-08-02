"""Per-task guard state (spec section 7C / section 16).

Forge runs every major T2I/I2I job on a single worker thread, so the guard
wrapper and the task-level abort handler share a thread. State is kept in a
``threading.local`` rather than a module-level flag so a trip can never leak
into an unrelated task (spec S-2).
"""

import threading
from dataclasses import dataclass
from typing import Optional

from .guard import GuardDecision


@dataclass
class TaskGuardState:
    """What the guard recorded for the task running on this thread."""

    tripped: bool = False
    message: Optional[str] = None
    decision: Optional[GuardDecision] = None
    cleanup_requested: bool = False
    cleanup_done: bool = False
    check_failure_logged: bool = False


_local = threading.local()


def get_state() -> TaskGuardState:
    state = getattr(_local, "state", None)
    if state is None:
        state = TaskGuardState()
        _local.state = state

    return state


def reset_state() -> TaskGuardState:
    """Drop any state left over and return a clean one. Called at task start."""
    state = TaskGuardState()
    _local.state = state
    return state


def clear_state() -> None:
    """Release the state (and its decision) once a task has finished."""
    _local.state = TaskGuardState()
