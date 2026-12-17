import unittest

import numpy as np

from tools.session_detection import detect_reveal_transition, detect_star_cutscene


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

    def test_repository_cutscene_screenshot_triggers_without_roll_button(self):
        import cv2
        from pathlib import Path

        screenshot_path = (
            Path(__file__).resolve().parents[1]
            / "Captura de tela 2026-12-17 200052.png"
        )
        frame = cv2.imread(str(screenshot_path), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(frame)
        result = detect_star_cutscene(frame)
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["template_score"], 0.42)
        self.assertGreaterEqual(result["dark_ratio"], 0.58)
        self.assertLessEqual(result["background_edge_ratio"], 0.10)

    def test_dark_screen_without_star_does_not_trigger(self):
        frame = np.full((720, 1280), 12, dtype=np.uint8)
        result = detect_star_cutscene(frame)
        self.assertFalse(result["detected"])

    def test_missing_frames_are_safe(self):
        result = detect_reveal_transition(None, None)
        self.assertFalse(result["detected"])


if __name__ == "__main__":
    unittest.main()
