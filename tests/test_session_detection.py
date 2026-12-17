import unittest

import numpy as np

from tools.session_detection import detect_reveal_transition


class RevealTransitionTests(unittest.TestCase):
    def test_identical_frame_is_not_a_reveal(self):
        frame = np.full((360, 640), 80, dtype=np.uint8)
        result = detect_reveal_transition(frame, frame.copy())
        self.assertFalse(result["detected"])
        self.assertEqual(result["changed_ratio"], 0.0)

    def test_full_screen_and_hud_change_starts_reveal(self):
        before = np.full((360, 640), 30, dtype=np.uint8)
        after = np.full((360, 640), 220, dtype=np.uint8)
        result = detect_reveal_transition(before, after)
        self.assertTrue(result["detected"])
        self.assertGreaterEqual(result["changed_ratio"], 0.18)
        self.assertGreaterEqual(result["hud_changed_ratio"], 0.14)

    def test_center_only_change_does_not_count_as_hud_transition(self):
        before = np.full((360, 640), 30, dtype=np.uint8)
        after = before.copy()
        after[90:270, 150:490] = 220
        result = detect_reveal_transition(before, after)
        self.assertFalse(result["detected"])
        self.assertGreater(result["changed_ratio"], 0.18)
        self.assertLess(result["hud_changed_ratio"], 0.14)

    def test_hud_and_center_change_can_start_reveal(self):
        before = np.full((360, 640), 35, dtype=np.uint8)
        after = before.copy()
        after[80:280, 180:460] = 210
        after[320:360, :] = 180
        result = detect_reveal_transition(before, after)
        self.assertTrue(result["detected"])
        self.assertGreater(result["center_changed_ratio"], 0.20)
        self.assertGreater(result["hud_changed_ratio"], 0.06)

    def test_missing_frames_are_safe(self):
        result = detect_reveal_transition(None, None)
        self.assertFalse(result["detected"])


if __name__ == "__main__":
    unittest.main()
