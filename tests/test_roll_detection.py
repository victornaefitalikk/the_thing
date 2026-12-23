import unittest

import cv2
import numpy as np

from tools.roll_detection import (
    extract_roll_label_template,
    find_roll_button_match,
    same_candidate_location,
 )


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
    def test_exact_full_template_in_screen_detects_the_roll_button(self):
        template = make_template()
        label = extract_roll_label_template(template)
        self.assertIsNotNone(label)
        rng = np.random.default_rng(42)
        screen = rng.integers(8, 26, size=(360, 640), dtype=np.uint8)
        screen[245:299, 418:594] = template
        matched, score, details = find_roll_button_match(
            screen, template, return_details=True
        )
        expected_x = 418 + int(round(template.shape[1] * 0.24))
        expected_y = 245 + int(round(template.shape[0] * 0.12))
        self.assertTrue(matched, details)
        self.assertGreaterEqual(score, 0.76)
        self.assertEqual(details["matcher"], "full_roll_button_template")
        self.assertLessEqual(abs(details["box"][0] - expected_x), 2)
        self.assertLessEqual(abs(details["box"][1] - expected_y), 2)

    def test_scaled_full_button_template_is_detected(self):
        template = make_template()
        label = extract_roll_label_template(template)
        self.assertIsNotNone(label)

        screen = np.random.default_rng(7).integers(
            8, 28, size=(360, 640), dtype=np.uint8
        )
        rendered = cv2.resize(template, None, fx=1.35, fy=1.35, interpolation=cv2.INTER_CUBIC)
        height, width = rendered.shape[:2]
        x, y = 265, 250
        screen[y:y + height, x:x + width] = rendered

        matched, score, details = find_roll_button_match(
            screen, template, return_details=True
        )
        self.assertTrue(matched, details)
        self.assertGreaterEqual(score, 0.76)
        self.assertEqual(details["matcher"], "full_roll_button_template")
        self.assertEqual(details["label"], "full_button")
        self.assertLessEqual(abs(details["box"][0] - x), 2)
        self.assertLessEqual(abs(details["box"][1] - y), 2)
        self.assertLessEqual(abs(details["box"][2] - width), 3)
        self.assertLessEqual(abs(details["box"][3] - height), 3)

    def test_microphone_icon_is_not_a_roll_label(self):
        template = make_template()
        screen = np.random.default_rng(8).integers(
            8, 28, size=(360, 640), dtype=np.uint8
        )
        cv2.circle(screen, (320, 260), 16, 235, -1)
        cv2.rectangle(screen, (311, 241), (329, 274), 235, -1)
        matched, _score, details = find_roll_button_match(
            screen, template, return_details=True
        )
        self.assertFalse(matched, details)

    def test_full_button_is_detected_even_outside_old_control_band(self):
        template = make_template()
        label = extract_roll_label_template(template)
        screen = np.random.default_rng(11).integers(
            8, 28, size=(360, 640), dtype=np.uint8
        )
        height, width = template.shape[:2]
        x, y = 250, 35
        screen[y:y + height, x:x + width] = template
        matched, score, details = find_roll_button_match(
            screen, template, return_details=True
        )
        self.assertTrue(matched, details)
        self.assertGreaterEqual(score, 0.76)
        self.assertEqual(details["matcher"], "full_roll_button_template")
        self.assertLessEqual(abs(details["box"][0] - x), 2)
        self.assertLessEqual(abs(details["box"][1] - y), 2)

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
