import threading
import time
import unittest

from tools.monitor_capture import LatestFrameCaptureWorker


def wait_for_result_slot(worker, timeout=2.0):
    deadline = time.monotonic() + timeout
    with worker._condition:
        while worker._result is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    "Capture worker did not publish a result in time."
                )
            worker._condition.wait(min(remaining, 0.05))


class MonitorCaptureWorkerTests(unittest.TestCase):
    def test_capture_worker_bounds_requests_and_result_ownership(self):
        entered = threading.Event()
        release = threading.Event()
        calls = []

        def capture(window_handle, *, include_gray, capture_mode):
            calls.append((window_handle, include_gray, capture_mode))
            entered.set()
            self.assertTrue(release.wait(2.0))
            return {"frame_id": len(calls)}

        worker = LatestFrameCaptureWorker(capture, lambda: None)
        worker.start()
        try:
            self.assertTrue(worker.submit("star_scan", 123, 7))
            self.assertTrue(entered.wait(1.0))

            # No second request can queue while capture is executing.
            self.assertFalse(worker.submit("aura_reveal", 123, 7))

            release.set()
            wait_for_result_slot(worker)

            # Nor can a request queue while the completed frame waits for
            # the GUI thread to take ownership of it.
            self.assertFalse(worker.submit("aura_reveal", 123, 7))
            result = worker.take_result()
            self.assertEqual(result["mode"], "star_scan")
            self.assertEqual(result["generation"], 7)
            self.assertEqual(result["payload"], {"frame_id": 1})
            self.assertIsNone(result["error"])

            # Taking the result releases the one-slot backpressure.
            self.assertTrue(worker.submit("aura_reveal", 123, 8))
            wait_for_result_slot(worker)
            second = worker.take_result()
            self.assertEqual(second["mode"], "aura_reveal")
            self.assertEqual(second["generation"], 8)
            self.assertEqual(second["payload"], {"frame_id": 2})
            self.assertEqual(len(calls), 2)
        finally:
            release.set()
            self.assertTrue(worker.shutdown())

    def test_cleanup_waits_until_completed_frame_is_consumed(self):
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
            self.assertTrue(worker.submit("star_scan", 123, 4))
            self.assertTrue(result_ready.wait(1.0))
            wait_for_result_slot(worker)

            worker.request_cleanup()
            self.assertFalse(cleanup_finished.wait(0.05))

            result = worker.take_result()
            self.assertEqual(result["payload"], {"frame": "owned"})
            self.assertTrue(cleanup_finished.wait(1.0))
        finally:
            self.assertTrue(worker.shutdown())

    def test_capture_errors_are_returned_without_crashing_worker(self):
        def capture(_window_handle, *, include_gray, capture_mode):
            raise RuntimeError("test capture failure")

        worker = LatestFrameCaptureWorker(capture, lambda: None)
        worker.start()
        try:
            self.assertTrue(worker.submit("star_scan", 456, 3))
            wait_for_result_slot(worker)
            result = worker.take_result()
            self.assertEqual(result["generation"], 3)
            self.assertIsNone(result["payload"])
            self.assertEqual(
                result["error"], "RuntimeError: test capture failure"
            )
        finally:
            self.assertTrue(worker.shutdown())


if __name__ == "__main__":
    unittest.main()
