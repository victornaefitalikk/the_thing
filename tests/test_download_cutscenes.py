"""Tests for report-based six-second cutscene screenshot capture."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from download_cutscenes import (
    read_report_entries,
    scan_cutscene_reveal,
    take_snapshot_and_detect,
)


class DownloadCutsceneTests(unittest.TestCase):
    def test_report_reader_uses_direct_url_not_article_url(self):
        with tempfile.TemporaryDirectory() as temporary:
            report_path = Path(temporary) / "current_cutscene_link_report.json"
            report_path.write_text(json.dumps({
                "generated_at": "2026-12-21T00:00:00Z",
                "counts": {"wiki_auras": 3},
                "selected": [
                    {
                        "name": "Apostolos",
                        "tier": "MYTHIC",
                        "article_url": "https://sol-rng.fandom.com/wiki/Apostolos",
                        "url": "https://static.wikia.nocookie.net/sol-rng/images/a/ab/ApostolosCutscene.mp4/revision/latest?cb=1",
                    },
                    {
                        "name": "Refraction",
                        "tier": "MYTHIC",
                        "article_url": "https://static.wikia.nocookie.net/sol-rng/images/9/9d/PlaceholderRefractionOpening.mp4/revision/latest",
                    },
                ],
                "missing": [{
                    "name": "Unknown Missing",
                    "url": "https://static.wikia.nocookie.net/sol-rng/images/aa/aa/Suggestion.mp4/revision/latest",
                }],
                "skipped": [{
                    "name": "Impeached",
                    "url": "https://static.wikia.nocookie.net/sol-rng/images/e/ec/Impeached.mp4/revision/latest",
                }],
            }), encoding="utf-8")

            entries, tiers, metadata = read_report_entries(report_path)

        self.assertEqual(entries, [(
            "Apostolos",
            "https://static.wikia.nocookie.net/sol-rng/images/a/ab/ApostolosCutscene.mp4/revision/latest?cb=1",
        )])
        self.assertEqual(tiers[entries[0][1]], "MYTHIC")
        self.assertEqual(metadata["ignored_rows"], ["Refraction"])
        self.assertEqual(metadata["wiki_auras"], 3)

    def test_report_reader_deduplicates_direct_video_urls(self):
        with tempfile.TemporaryDirectory() as temporary:
            report_path = Path(temporary) / "report.json"
            video_url = "https://static.wikia.nocookie.net/aura.mp4/revision/latest"
            report_path.write_text(json.dumps({
                "selected": [
                    {"name": "Aura One", "tier": "MYTHIC", "url": video_url},
                    {"name": "Aura One Duplicate", "tier": "MYTHIC", "url": video_url},
                ]
            }), encoding="utf-8")

            entries, tiers, _metadata = read_report_entries(report_path)

        self.assertEqual(entries, [("Aura One", video_url)])
        self.assertEqual(tiers[video_url], "MYTHIC")

    def test_saves_the_exact_six_second_frame(self):
        frame = b"captured-frame"
        with patch(
            "download_cutscenes.seek_to_timestamp",
            side_effect=lambda _driver, _video, timestamp: timestamp,
        ) as seek, patch(
            "download_cutscenes.take_snapshot_and_detect",
            return_value=(frame, {"score": 0.85}, (1280, 720)),
        ):
            result = scan_cutscene_reveal(object(), object(), 40.0, 0.48)

        self.assertEqual(result["status"], "FRAME_CAPTURED")
        self.assertEqual(result["timestamp"], 6.0)
        self.assertEqual(result["png_data"], frame)
        self.assertEqual(seek.call_args.args[2], 6.0)

    def test_detector_miss_still_returns_the_six_second_png(self):
        frame = b"captured-frame"
        with patch(
            "download_cutscenes.seek_to_timestamp",
            side_effect=lambda _driver, _video, timestamp: timestamp,
        ) as seek, patch(
            "download_cutscenes.take_snapshot_and_detect",
            return_value=(frame, None, (1280, 720)),
        ):
            result = scan_cutscene_reveal(object(), object(), 40.0, 0.48)

        self.assertEqual(result["status"], "FRAME_CAPTURED_NO_DETECTION")
        self.assertEqual(result["timestamp"], 6.0)
        self.assertEqual(result["png_data"], frame)
        self.assertIsNone(result["detection"])
        self.assertIn("still saved", result["reason"])
        self.assertEqual(seek.call_args.args[2], 6.0)

    def test_detector_exception_does_not_discard_the_screenshot(self):
        ok, encoded = cv2.imencode(
            ".png",
            np.zeros((80, 120, 3), dtype=np.uint8),
        )
        self.assertTrue(ok)
        screenshot_bytes = encoded.tobytes()

        class FakeVideo:
            screenshot_as_png = screenshot_bytes

        with patch(
            "download_cutscenes.detect_star",
            side_effect=RuntimeError("detector failed"),
        ):
            png_data, detection, dimensions = take_snapshot_and_detect(
                FakeVideo(), 0.48
            )

        self.assertEqual(png_data, screenshot_bytes)
        self.assertIsNone(detection)
        self.assertEqual(dimensions, (120, 80))

    def test_video_shorter_than_six_seconds_is_not_sampled(self):
        with patch("download_cutscenes.seek_to_timestamp") as seek:
            result = scan_cutscene_reveal(object(), object(), 5.9, 0.48)

        self.assertEqual(result["status"], "VIDEO_TOO_SHORT")
        self.assertIsNone(result["png_data"])
        seek.assert_not_called()


if __name__ == "__main__":
    unittest.main()
