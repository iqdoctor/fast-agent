"""
Cancellation support for LLM generation tasks.

Provides infrastructure for cancelling ongoing LLM requests via ESC key or ACP cancel events.
"""

import asyncio
from contextvars import ContextVar
from typing import Optional

from fast_agent.core.logging.logger import get_logger

logger = get_logger(__name__)

# Context variable for the current cancellation token
_current_cancellation_token: ContextVar[Optional["CancellationToken"]] = ContextVar(
    "current_cancellation_token", default=None
)

# Registry of active generation tasks by session/agent
_active_generation_tasks: dict[str, asyncio.Task] = {}


class CancellationToken:
    """
    Token for cancelling LLM generation tasks.

    Can be cancelled via set() which will cause any waiting code to raise CancelledError.
    """

    def __init__(self, session_id: str = "default"):
        self._event = asyncio.Event()
        self._cancelled = False
        self.session_id = session_id

    def cancel(self) -> None:
        """Mark this token as cancelled."""
        self._cancelled = True
        self._event.set()
        logger.info(
            "Cancellation requested",
            name="cancellation_requested",
            session_id=self.session_id,
        )

    def is_cancelled(self) -> bool:
        """Check if cancellation has been requested."""
        return self._cancelled

    def check(self) -> None:
        """
        Check if cancelled and raise CancelledError if so.

        Call this periodically in long-running operations.
        """
        if self._cancelled:
            raise asyncio.CancelledError("Operation cancelled by user")

    def reset(self) -> None:
        """Reset the token for reuse."""
        self._cancelled = False
        self._event.clear()


def get_current_cancellation_token() -> Optional[CancellationToken]:
    """Get the current cancellation token from context."""
    return _current_cancellation_token.get()


def set_current_cancellation_token(token: Optional[CancellationToken]) -> None:
    """Set the current cancellation token in context."""
    _current_cancellation_token.set(token)


def register_generation_task(session_id: str, task: asyncio.Task) -> None:
    """
    Register an active generation task for a session.

    Args:
        session_id: The session identifier
        task: The asyncio Task running the generation
    """
    _active_generation_tasks[session_id] = task
    logger.debug(
        "Generation task registered",
        name="generation_task_registered",
        session_id=session_id,
    )


def unregister_generation_task(session_id: str) -> None:
    """
    Unregister a generation task for a session.

    Args:
        session_id: The session identifier
    """
    _active_generation_tasks.pop(session_id, None)
    logger.debug(
        "Generation task unregistered",
        name="generation_task_unregistered",
        session_id=session_id,
    )


def cancel_generation(session_id: str) -> bool:
    """
    Cancel an active generation task for a session.

    Args:
        session_id: The session identifier

    Returns:
        True if a task was cancelled, False if no task was active
    """
    task = _active_generation_tasks.get(session_id)
    if task and not task.done():
        task.cancel()
        logger.info(
            "Generation task cancelled",
            name="generation_task_cancelled",
            session_id=session_id,
        )
        return True
    return False


def get_active_sessions() -> list[str]:
    """Get list of sessions with active generation tasks."""
    return [
        session_id
        for session_id, task in _active_generation_tasks.items()
        if not task.done()
    ]


def cancel_all_generations() -> int:
    """
    Cancel all active generation tasks.

    Returns:
        Number of tasks cancelled
    """
    count = 0
    for session_id in list(_active_generation_tasks.keys()):
        if cancel_generation(session_id):
            count += 1
    return count
