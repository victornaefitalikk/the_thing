import threading
import time

from tools.monitor_capture import LatestFrameCaptureWorker


def _wait_for_result_slot(worker, timeout=2.0):
    deadline = time.monotonic() + timeout
    with worker._condition:
        while worker._result is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    "Capture worker did not publish a result in time."
                )
            worker._condition.wait(min(remaining, 0.05))


def test_capture_worker_bounds_requests_and_result_ownership():
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def capture(window_handle, *, include_gray, capture_mode):
        calls.append((window_handle, include_gray, capture_mode))
        entered.set()
        assert release.wait(2.0)
        return {"frame_id": len(calls)}

    worker = LatestFrameCaptureWorker(capture, lambda: None)
    worker.start()
    try:
        assert worker.submit("star_scan", 123, 7)
        assert entered.wait(1.0)

        # No second request can queue while the capture is executing.
        assert not worker.submit("aura_reveal", 123, 7)

        release.set()
        _wait_for_result_slot(worker)

        # Nor can another request queue while a completed frame is waiting
        # for the GUI thread to take ownership of it.
        assert not worker.submit("aura_reveal", 123, 7)
        result = worker.take_result()
        assert result["mode"] == "star_scan"
        assert result["generation"] == 7
        assert result["payload"] == {"frame_id": 1}
        assert result["error"] is None

        # Taking the result releases the one-slot backpressure.
        assert worker.submit("aura_reveal", 123, 8)
        _wait_for_result_slot(worker)
        second = worker.take_result()
        assert second["mode"] == "aura_reveal"
        assert second["generation"] == 8
        assert second["payload"] == {"frame_id": 2}
        assert len(calls) == 2
    finally:
        release.set()
        assert worker.shutdown()


def test_capture_worker_defers_cleanup_until_result_is_consumed():
    result_ready = threading.Event()
    cleanup_finished = threading.Event()

    def capture(_window_handle, *, include_gray, capture_mode):
        result_ready.set()
        return {"frame": "owned"}

    worker = LatestFrameCaptureWorker(
        capture,
        lambda: cleanup_finished.set(),
    )
    worker.start()
    try:
        assert worker.submit("star_scan", 123, 4)
        assert result_ready.wait(1.0)
        _wait_for_result_slot(worker)

        worker.request_cleanup()
        assert not cleanup_finished.wait(0.05)

        result = worker.take_result()
        assert result["payload"] == {"frame": "owned"}
        assert cleanup_finished.wait(1.0)
    finally:
        assert worker.shutdown()


def test_capture_worker_returns_capture_errors_without_crashing():
    def capture(_window_handle, *, include_gray, capture_mode):
        raise RuntimeError("test capture failure")

    worker = LatestFrameCaptureWorker(capture, lambda: None)
    worker.start()
    try:
        assert worker.submit("star_scan", 456, 3)
        _wait_for_result_slot(worker)
        result = worker.take_result()
        assert result["generation"] == 3
        assert result["payload"] is None
        assert result["error"] == "RuntimeError: test capture failure"
    finally:
        assert worker.shutdown()
