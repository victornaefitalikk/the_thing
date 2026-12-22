"""Tests for cutscene-specific scan timing and known no-star policies."""

import unittest
from unittest.mock import patch

from download_cutscenes import (
    KNOWN_NO_STAR_AURAS,
    SPECIAL_REVEAL_TIMES,
    scan_timestamps_for_aura,
    scan_cutscene_reveal,
    normalize_aura_key,
)


class DownloadCutscenePolicyTests(unittest.TestCase):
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
