import threading
import time

from tools.monitor_capture import LatestFrameCaptureWorker


def _wait_for_result(worker, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = worker.take_result()
        if result is not None:
            return result
        time.sleep(0.005)
    raise AssertionError("Capture worker did not publish a result in time.")


def test_capture_worker_bounds_requests_and_result_ownership():
    entered = threading.Event()
    release = threading.Event()
    calls = []
    cleanups = []

    def capture(window_handle, *, include_gray, capture_mode):
        calls.append((window_handle, include_gray, capture_mode))
        entered.set()
        assert release.wait(2.0)
        return {"frame_id": len(calls)}

    worker = LatestFrameCaptureWorker(capture, lambda: cleanups.append(True))
    worker.start()
    try:
        assert worker.submit("star_scan", 123, 7)
        assert entered.wait(1.0)

        # An active capture cannot be followed by another queued request.
        assert not worker.submit("aura_reveal", 123, 7)

        release.set()
        result = _wait_for_result(worker)
        assert result["mode"] == "star_scan"
        assert result["generation"] == 7
        assert result["payload"] == {"frame_id": 1}
        assert result["error"] is None

        # A completed frame occupies the only result slot until the GUI takes it.
        assert worker.submit("aura_reveal", 123, 8)
        assert not worker.submit("vfe_verify", 123, 8)
    finally:
        release.set()
        assert worker.shutdown()
    
    assert len(calls) == 2
    assert cleanups  # cleanup ran when the worker shut down


def test_capture_worker_returns_capture_errors_without_crashing():
    def capture(_window_handle, *, include_gray, capture_mode):
        raise RuntimeError("test capture failure")

    worker = LatestFrameCaptureWorker(capture, lambda: None)
    worker.start()
    try:
        assert worker.submit("star_scan", 456, 3)
        result = _wait_for_result(worker)
        assert result["generation"] == 3
        assert result["payload"] is None
        assert result["error"] == "RuntimeError: test capture failure"
    finally:
        assert worker.shutdown()
