"""Tests for cutscene-specific scan timing and known no-star policies."""

import unittest

from download_cutscenes import (
    KNOWN_NO_STAR_AURAS,
    SPECIAL_REVEAL_TIMES,
    scan_timestamps_for_aura,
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
                self.assertEqual(timestamps[0], 5.0)
                self.assertEqual(timestamps[-1], 35.0)

    def test_unknown_includes_the_eye_reveal_timestamp(self):
        timestamps = scan_timestamps_for_aura("Unknown", 60.0)
        self.assertIn(SPECIAL_REVEAL_TIMES["unknown"], timestamps)

    def test_regular_cutscenes_keep_the_single_five_second_check(self):
        self.assertEqual(scan_timestamps_for_aura("Amethyst", 60.0), [5.0])

    def test_short_video_has_no_valid_five_second_sample(self):
        self.assertEqual(scan_timestamps_for_aura("Amethyst", 4.9), [])


if __name__ == "__main__":
    unittest.main()
