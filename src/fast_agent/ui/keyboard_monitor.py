"""
Keyboard monitoring for cancellation during LLM operations.

Provides ESC key detection during async operations.
"""

import asyncio
import sys
from typing import Callable, Optional

from fast_agent.core.logging.logger import get_logger

logger = get_logger(__name__)


class KeyboardMonitor:
    """
    Monitors keyboard input for ESC key during async operations.

    Uses platform-appropriate methods for non-blocking keyboard input.
    """

    def __init__(self):
        self._monitoring = False
        self._monitor_task: Optional[asyncio.Task] = None
        self._on_cancel: Optional[Callable[[], None]] = None

    async def start_monitoring(self, on_cancel: Callable[[], None]) -> None:
        """
        Start monitoring for ESC key.

        Args:
            on_cancel: Callback to invoke when ESC is pressed
        """
        if self._monitoring:
            return

        self._monitoring = True
        self._on_cancel = on_cancel
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        logger.debug("Keyboard monitoring started")

    async def stop_monitoring(self) -> None:
        """Stop monitoring for ESC key."""
        self._monitoring = False
        if self._monitor_task and not self._monitor_task.done():
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        self._monitor_task = None
        self._on_cancel = None
        logger.debug("Keyboard monitoring stopped")

    async def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        try:
            if sys.platform == 'win32':
                await self._monitor_windows()
            else:
                await self._monitor_unix()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.debug(f"Keyboard monitor error: {e}")

    async def _monitor_unix(self) -> None:
        """Monitor keyboard on Unix systems using select."""
        import select
        import termios
        import tty

        # Check if stdin is a terminal
        if not sys.stdin.isatty():
            return

        # Save terminal settings
        old_settings = termios.tcgetattr(sys.stdin)

        try:
            # Set terminal to raw mode (non-blocking, no echo)
            tty.setraw(sys.stdin.fileno())

            while self._monitoring:
                # Use select with a short timeout to check for input
                rlist, _, _ = select.select([sys.stdin], [], [], 0.05)

                if rlist:
                    # Read available input
                    char = sys.stdin.read(1)

                    # Check for ESC (ASCII 27)
                    if char == '\x1b':
                        logger.info("ESC key detected, triggering cancellation")
                        if self._on_cancel:
                            self._on_cancel()
                        break

                # Small sleep to prevent busy waiting
                await asyncio.sleep(0.05)

        finally:
            # Restore terminal settings
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)

    async def _monitor_windows(self) -> None:
        """Monitor keyboard on Windows using msvcrt."""
        import msvcrt

        while self._monitoring:
            if msvcrt.kbhit():
                char = msvcrt.getch()

                # Check for ESC (ASCII 27)
                if char == b'\x1b':
                    logger.info("ESC key detected, triggering cancellation")
                    if self._on_cancel:
                        self._on_cancel()
                    break

            # Small sleep to prevent busy waiting
            await asyncio.sleep(0.05)


# Global keyboard monitor instance
_keyboard_monitor = KeyboardMonitor()


async def monitor_for_cancel(
    task: asyncio.Task,
    session_id: str = "default",
    show_hint: bool = True
) -> None:
    """
    Monitor for ESC key press and cancel the given task if pressed.

    This should be run concurrently with the task to be monitored.

    Args:
        task: The task to cancel on ESC
        session_id: Session identifier for logging
        show_hint: Whether to show the ESC hint to user
    """
    from rich import print as rich_print

    if show_hint:
        rich_print("[dim]Press ESC to cancel[/dim]")

    def cancel_task():
        if not task.done():
            task.cancel()
            from fast_agent.core.cancellation import cancel_generation
            cancel_generation(session_id)

    try:
        await _keyboard_monitor.start_monitoring(cancel_task)

        # Wait for the task to complete
        while not task.done():
            await asyncio.sleep(0.1)

    finally:
        await _keyboard_monitor.stop_monitoring()


async def run_with_cancel_support(
    coro,
    session_id: str = "default",
    show_hint: bool = True
):
    """
    Run a coroutine with ESC key cancellation support.

    Args:
        coro: The coroutine to run
        session_id: Session identifier for tracking
        show_hint: Whether to show the ESC hint

    Returns:
        The result of the coroutine, or raises CancelledError if cancelled
    """
    from fast_agent.core.cancellation import register_generation_task, unregister_generation_task

    # Create the task
    task = asyncio.create_task(coro)
    register_generation_task(session_id, task)

    try:
        # Start monitoring for ESC
        monitor_task = asyncio.create_task(monitor_for_cancel(task, session_id, show_hint))

        # Wait for the main task
        result = await task

        # Cancel the monitor
        monitor_task.cancel()
        try:
            await monitor_task
        except asyncio.CancelledError:
            pass

        return result

    except asyncio.CancelledError:
        from rich import print as rich_print
        rich_print("\n[yellow]Generation cancelled[/yellow]")
        raise

    finally:
        unregister_generation_task(session_id)
