import unittest

import cv2
import numpy as np

from tools.roll_detection import find_roll_button_match, same_candidate_location


def make_template():
    image = np.full((54, 176), 34, dtype=np.uint8)
    cv2.rectangle(image, (2, 2), (173, 51), 215, 2)
    cv2.rectangle(image, (8, 8), (167, 45), 68, -1)
    cv2.line(image, (12, 12), (163, 12), 115, 1)
    cv2.putText(image, "ROLL", (47, 37), cv2.FONT_HERSHEY_DUPLEX, 0.9, 245, 2, cv2.LINE_AA)
    cv2.circle(image, (18, 27), 4, 190, -1)
    cv2.circle(image, (157, 27), 4, 190, -1)
    return image


class RollDetectionTests(unittest.TestCase):
    def test_exact_template_in_screen_is_detected(self):
        template = make_template()
        rng = np.random.default_rng(42)
        screen = rng.integers(8, 26, size=(360, 640), dtype=np.uint8)
        screen[245:299, 418:594] = template
        matched, score, details = find_roll_button_match(
            screen, template, return_details=True
        )
        self.assertTrue(matched, details)
        self.assertGreaterEqual(score, 0.82)
        self.assertEqual(details["box"], (418, 245, 176, 54))

    def test_unrelated_gameplay_noise_is_not_a_roll_button(self):
        template = make_template()
        rng = np.random.default_rng(9)
        screen = rng.integers(0, 255, size=(360, 640), dtype=np.uint8)
        matched, _score, details = find_roll_button_match(
            screen, template, return_details=True
        )
        self.assertFalse(matched, details)

    def test_same_location_requires_stable_candidate(self):
        self.assertTrue(same_candidate_location(
            (410, 245, 176, 54), (412, 246, 176, 54), (360, 640)
        ))
        self.assertFalse(same_candidate_location(
            (410, 245, 176, 54), (80, 80, 176, 54), (360, 640)
        ))


if __name__ == "__main__":
    unittest.main()
