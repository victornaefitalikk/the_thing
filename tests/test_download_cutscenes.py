"""Tests for cutscene-specific scan timing and known no-star policies."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from download_cutscenes import (
    KNOWN_NO_STAR_AURAS,
    SPECIAL_REVEAL_TIMES,
    scan_timestamps_for_aura,
    scan_cutscene_reveal,
    normalize_aura_key,
    detect_overture_history_transition,
    detect_matrix_overdrive_transition,
    read_report_entries,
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
                    {
                        "name": "Impeached",
                        "tier": "GLORIOUS",
                        "url": "https://static.wikia.nocookie.net/sol-rng/images/e/ec/Impeached_imcrine_cutscene.mp4/revision/latest",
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
                "skipped": [],
            }), encoding="utf-8")

            entries, tiers, metadata = read_report_entries(report_path)

        self.assertEqual(entries, [(
            "Apostolos",
            "https://static.wikia.nocookie.net/sol-rng/images/a/ab/ApostolosCutscene.mp4/revision/latest?cb=1",
        )])
        self.assertEqual(tiers[entries[0][1]], "MYTHIC")
        self.assertEqual(metadata["ignored_rows"], ["Refraction", "Impeached"])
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

    def test_known_no_star_cutscenes_are_not_scanned_for_a_star(self):
        for aura in ("Oblivion", "Ascendant", "Matrix : Reality"):
            with self.subTest(aura=aura):
                self.assertEqual(scan_timestamps_for_aura(aura, 60.0), [])
                self.assertIn(normalize_aura_key(aura), KNOWN_NO_STAR_AURAS)

    def test_selected_unusual_cutscenes_scan_through_late_reveals(self):
        for aura in (
            "Overture : History",
            "Matrix : Overdrive",
            "Prologue",
            "Unknown",
        ):
            with self.subTest(aura=aura):
                timestamps = scan_timestamps_for_aura(aura, 60.0)
                self.assertEqual(timestamps[0], 1.0)
                self.assertEqual(timestamps[-1], 35.0)

    def test_unknown_includes_the_eye_reveal_timestamp(self):
        timestamps = scan_timestamps_for_aura("Unknown", 60.0)
        self.assertIn(SPECIAL_REVEAL_TIMES["unknown"], timestamps)

    def test_regular_cutscenes_keep_the_single_five_second_check(self):
        self.assertEqual(scan_timestamps_for_aura("Amethyst", 60.0), [5.0])

    def test_short_video_has_no_valid_five_second_sample(self):
        self.assertEqual(scan_timestamps_for_aura("Amethyst", 4.9), [])
    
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

    def test_overture_scan_returns_the_final_green_star_snapshot(self):
        detections = [
            {"score": 0.85, "bbox": [105, 121, 142, 153], "center_hsv": [111, 152, 200]},
            {"score": 0.85, "bbox": [105, 121, 142, 153], "center_hsv": [108, 148, 196]},
            {"score": 0.85, "bbox": [105, 121, 142, 153], "center_hsv": [78, 145, 220]},
            {"score": 0.85, "bbox": [105, 121, 142, 153], "center_hsv": [60, 133, 234]},
        ]
        call_count = {"value": 0}

        def capture(_video, _minimum_score):
            index = call_count["value"]
            call_count["value"] += 1
            if index < len(detections):
                return f"frame-{index + 1}".encode(), detections[index], (384, 381)
            return b"other-frame", None, (384, 381)

        with patch(
            "download_cutscenes.seek_to_timestamp",
            side_effect=lambda _driver, _video, timestamp: timestamp,
        ), patch(
            "download_cutscenes.take_snapshot_and_detect",
            side_effect=capture,
        ):
            result = scan_cutscene_reveal(
                object(), object(), 40.0, "Overture : History", 0.48
            )

        self.assertEqual(result["status"], "COLOR_TRANSITION_FOUND")
        self.assertEqual(result["timestamp"], 4.0)
        self.assertEqual(result["png_data"], b"frame-4")
        self.assertEqual(result["color_transition"]["blue_samples"], 2)
        self.assertEqual(result["color_transition"]["green_samples"], 2)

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

    def test_unknown_eye_frame_overrides_unrelated_earlier_shape_match(self):
        captures = {"count": 0}

        def fake_capture(_video, _minimum_score):
            captures["count"] += 1
            if captures["count"] == 1:
                return b"unrelated-frame", {"score": 0.99}, (1280, 720)
            return b"eye-frame", None, (1280, 720)

        with patch(
            "download_cutscenes.seek_to_timestamp",
            side_effect=lambda _driver, _video, timestamp: timestamp,
        ), patch(
            "download_cutscenes.take_snapshot_and_detect",
            side_effect=fake_capture,
        ):
            result = scan_cutscene_reveal(
                object(), object(), 40.0, "Unknown", 0.48
            )

        self.assertEqual(result["status"], "SPECIAL_REVEAL")
        self.assertEqual(result["timestamp"], 25.0)
        self.assertEqual(result["png_data"], b"eye-frame")
        self.assertIsNone(result["detection"])

    def test_known_no_star_aura_skips_detector_calls(self):
        with patch("download_cutscenes.seek_to_timestamp") as seek, patch(
            "download_cutscenes.take_snapshot_and_detect"
        ) as capture:
            result = scan_cutscene_reveal(
                object(), object(), 60.0, "Matrix : Reality", 0.48
            )

        self.assertEqual(result["status"], "KNOWN_NO_STAR")
        seek.assert_not_called()
        capture.assert_not_called()


if __name__ == "__main__":
    unittest.main()
