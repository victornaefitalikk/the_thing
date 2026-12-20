"""Bounded, persistent worker for Roblox frame capture.

The GUI submits at most one request at a time and polls one result slot. No
per-frame QRunnable objects or queued frame signals are created.
"""
from __future__ import annotations

import threading
from typing import Any, Callable

from PySide6.QtCore import QThread


CaptureFunction = Callable[..., dict[str, Any]]
CleanupFunction = Callable[[], None]


class LatestFrameCaptureWorker(QThread):
    """A single capture thread with one request slot and one result slot.

    Frames are delivered by polling :meth:`take_result`, not by emitting a
    Qt signal for every frame. This bounds retained capture payloads even when
    the GUI thread is temporarily busy.
    """

    def __init__(
        self,
        capture_function: CaptureFunction,
        cleanup_function: CleanupFunction,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._capture_function = capture_function
        self._cleanup_function = cleanup_function
        self._condition = threading.Condition()
        self._pending_request: dict[str, Any] | None = None
        self._result: dict[str, Any] | None = None
        self._busy = False
        self._cleaning = False
        self._cleanup_requested = False
        self._closing = False

    def submit(
        self,
        mode: str,
        window_handle: int,
        generation: int,
    ) -> bool:
        """Queue one request, rejecting it while any work/result is outstanding."""
        with self._condition:
            if (
                self._closing
                or self._busy
                or self._cleaning
                or self._pending_request is not None
                or self._result is not None
            ):
                return False

            self._cleanup_requested = False
            self._pending_request = {
                "mode": str(mode),
                "window_handle": window_handle,
                "generation": int(generation),
            }
            self._condition.notify()
            return True

    def take_result(self) -> dict[str, Any] | None:
        """Transfer ownership of the one completed result to the GUI thread."""
        with self._condition:
            result = self._result
            self._result = None
            if result is not None:
                self._condition.notify_all()
            return result

    def request_cleanup(self) -> None:
        """Release thread-owned capture resources after outstanding data is read."""
        with self._condition:
            if self._closing:
                return
            self._cleanup_requested = True
            self._condition.notify_all()

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        """Drop pending frames, stop the thread, and wait for resource cleanup."""
        with self._condition:
            self._closing = True
            self._pending_request = None
            self._result = None
            self._cleanup_requested = False
            self._condition.notify_all()

        if self.isRunning():
            return bool(self.wait(max(0, int(timeout_ms))))
        return True

    def _run_cleanup(self) -> None:
        try:
            self._cleanup_function()
        except Exception:
            # Cleanup must not prevent the worker from reaching its stopped state.
            pass

    def run(self) -> None:
        try:
            while True:
                request = None
                do_cleanup = False

                with self._condition:
                    while True:
                        if self._closing:
                            return

                        if self._pending_request is not None:
                            request = self._pending_request
                            self._pending_request = None
                            self._busy = True
                            break

                        if self._cleanup_requested and self._result is None:
                            self._cleanup_requested = False
                            self._cleaning = True
                            do_cleanup = True
                            break

                        self._condition.wait()

                if do_cleanup:
                    self._run_cleanup()
                    with self._condition:
                        self._cleaning = False
                        self._condition.notify_all()
                    continue

                payload = None
                error = None
                try:
                    payload = self._capture_function(
                        request["window_handle"],
                        include_gray=request["mode"] == "star_scan",
                        capture_mode=request["mode"],
                    )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"

                result = {
                    "mode": request["mode"],
                    "generation": request["generation"],
                    "payload": payload,
                    "error": error,
                }

                with self._condition:
                    self._busy = False
                    if not self._closing:
                        # submit() cannot accept another request until this slot
                        # has been taken, so this assignment cannot grow a queue.
                        self._result = result
                    self._condition.notify_all()

                # The result slot is now the sole owner of the frame arrays.
                payload = None
                result = None
                request = None
        finally:
            self._run_cleanup()
            with self._condition:
                self._busy = False
                self._cleaning = False
                self._pending_request = None
                self._result = None
                self._condition.notify_all()
