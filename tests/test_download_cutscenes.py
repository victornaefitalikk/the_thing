"""Tests for cutscene-specific scan timing and known no-star policies."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from download_cutscenes import (
    KNOWN_NO_STAR_AURAS,
    scan_timestamps_for_aura,
    scan_cutscene_reveal,
    normalize_aura_key,
    detect_overture_history_transition,
    detect_matrix_overdrive_transition,
    read_report_entries,
    take_snapshot_and_detect,
)


class DownloadCutscenePolicyTests(unittest.TestCase):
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
                "missing": [
                    {
                        "name": "Unknown Missing",
                        "article_url": "https://sol-rng.fandom.com/wiki/Unknown_Missing",
                        "suggestions": [{
                            "url": "https://static.wikia.nocookie.net/sol-rng/images/aa/aa/SomeSuggestion.mp4/revision/latest"
                        }],
                    }
                ],
                "skipped": [{
                    "name": "Impeached",
                    "tier": "GLORIOUS",
                    "url": "https://static.wikia.nocookie.net/sol-rng/images/e/ec/Impeached_imcrine_cutscene.mp4/revision/latest",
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

            entries, tiers, metadata = read_report_entries(report_path)

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0][0], "Aura One")
        self.assertEqual(tiers[video_url], "MYTHIC")

    def test_aura_names_normalize_across_punctuation(self):
        self.assertEqual(normalize_aura_key("Matrix : Reality"), "matrixreality")
        self.assertEqual(normalize_aura_key("Overture : History"), "overturehistory")

    def test_known_no_star_cutscenes_still_get_the_six_second_frame(self):
        for aura in ("Oblivion", "Ascendant", "Matrix : Reality"):
            with self.subTest(aura=aura):
                self.assertEqual(scan_timestamps_for_aura(aura, 60.0), [6.0])
                self.assertIn(normalize_aura_key(aura), KNOWN_NO_STAR_AURAS)

    def test_every_aura_uses_the_same_six_second_capture_point(self):
        for aura in (
            "Amethyst",
            "Overture : History",
            "Matrix : Overdrive",
            "Prologue",
            "Unknown",
            "Oblivion",
            "Ascendant",
            "Matrix : Reality",
        ):
            with self.subTest(aura=aura):
                self.assertEqual(scan_timestamps_for_aura(aura, 60.0), [6.0])

    def test_short_video_has_no_valid_six_second_sample(self):
        self.assertEqual(scan_timestamps_for_aura("Amethyst", 5.9), [])
    
    @staticmethod
    def _star_sample(timestamp, center_hsv, bbox=(105, 121, 142, 153)):
        return {
            "timestamp": float(timestamp),
            "png_data": b"star-frame",
            "dimensions": (384, 381),
            "detection": {
                "score": 0.85,
                "bbox": list(bbox),
                "center_hsv": list(center_hsv),
            },
        }

    def test_overture_history_recognizes_blue_to_green_star(self):
        # Center HSV values measured from the two user-provided star examples.
        samples = [
            self._star_sample(1.0, (111, 152, 200)),
            self._star_sample(2.0, (108, 148, 196)),
            self._star_sample(3.0, (78, 145, 220)),
            self._star_sample(4.0, (60, 133, 234)),
        ]
        result = detect_overture_history_transition(samples)

        self.assertTrue(result["detected"], result)
        self.assertEqual(result["blue_samples"], 2)
        self.assertEqual(result["green_samples"], 2)
        self.assertEqual(result["selected_sample"]["timestamp"], 4.0)

    def test_overture_history_is_captured_at_six_seconds(self):
        with patch(
            "download_cutscenes.seek_to_timestamp",
            side_effect=lambda _driver, _video, timestamp: timestamp,
        ) as seek, patch(
            "download_cutscenes.take_snapshot_and_detect",
            return_value=(b"frame-at-six", {"score": 0.85}, (1280, 720)),
        ):
            result = scan_cutscene_reveal(
                object(), object(), 40.0, "Overture : History", 0.48
            )

        self.assertEqual(result["status"], "FRAME_CAPTURED")
        self.assertEqual(result["timestamp"], 6.0)
        self.assertEqual(result["png_data"], b"frame-at-six")
        self.assertEqual(seek.call_args.args[2], 6.0)

    def test_overture_history_rejects_green_to_blue_sequence(self):
        samples = [
            self._star_sample(1.0, (60, 133, 234)),
            self._star_sample(2.0, (111, 152, 200)),
        ]
        result = detect_overture_history_transition(samples)
        self.assertFalse(result["detected"], result)

    def test_matrix_overdrive_requires_red_star_at_same_center(self):
        samples = [
            self._star_sample(1.0, (60, 220, 210)),
            self._star_sample(10.0, (2, 215, 210)),
        ]
        with patch(
            "tools.session_detection.detect_matrix_overdrive",
            return_value={"detected": True, "reason": "delayed red confirmed", "rgb_trace": []},
        ) as detector:
            result = detect_matrix_overdrive_transition(
                [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(10)],
                samples,
            )

        self.assertTrue(result["detected"], result)
        self.assertEqual(result["red_star_samples"], 1)
        self.assertEqual(result["selected_sample"]["timestamp"], 10.0)
        detector.assert_called_once()

    def test_matrix_overdrive_rejects_red_star_at_different_position(self):
        samples = [
            self._star_sample(1.0, (60, 220, 210)),
            self._star_sample(10.0, (2, 215, 210), bbox=(280, 121, 50, 50)),
        ]
        with patch(
            "tools.session_detection.detect_matrix_overdrive",
            return_value={"detected": True, "reason": "delayed red confirmed", "rgb_trace": []},
        ):
            result = detect_matrix_overdrive_transition([], samples)

        self.assertFalse(result["detected"], result)

    def test_detector_miss_still_returns_the_six_second_png(self):
        with patch(
            "download_cutscenes.seek_to_timestamp",
            side_effect=lambda _driver, _video, timestamp: timestamp,
        ) as seek, patch(
            "download_cutscenes.take_snapshot_and_detect",
            return_value=(b"frame-at-six", None, (1280, 720)),
        ):
            result = scan_cutscene_reveal(
                object(), object(), 40.0, "Unknown", 0.48
            )

        self.assertEqual(result["status"], "FRAME_CAPTURED_NO_DETECTION")
        self.assertEqual(result["timestamp"], 6.0)
        self.assertEqual(result["png_data"], b"frame-at-six")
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

    def test_known_no_star_aura_still_saves_its_six_second_frame(self):
        with patch(
            "download_cutscenes.seek_to_timestamp",
            side_effect=lambda _driver, _video, timestamp: timestamp,
        ) as seek, patch(
            "download_cutscenes.take_snapshot_and_detect",
            return_value=(b"matrix-reality-frame", None, (1280, 720)),
        ) as capture:
            result = scan_cutscene_reveal(
                object(), object(), 60.0, "Matrix : Reality", 0.48
            )

        self.assertEqual(result["status"], "FRAME_CAPTURED_NO_DETECTION")
        self.assertEqual(result["timestamp"], 6.0)
        self.assertEqual(result["png_data"], b"matrix-reality-frame")
        seek.assert_called_once()
        capture.assert_called_once()


if __name__ == "__main__":
    unittest.main()
