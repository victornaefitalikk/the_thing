"""Tests for Chromatic's star-template plus RGB-animation detector."""
import math
import unittest

import cv2
import numpy as np

from tools.chromatic_detection import detect_chromatic_star


def make_star_image(
    size: int = 400,
    color: tuple[int, int, int] = (245, 245, 245),
    background: tuple[int, int, int] = (18, 18, 18),
    radius: int = 125,
) -> np.ndarray:
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:] = background
    vertices = []
    for index in range(16):
        angle = -math.pi / 2 + index * math.pi / 8
        point_radius = radius if index % 2 == 0 else radius * 0.28
        vertices.append([
            round(size / 2 + point_radius * math.cos(angle)),
            round(size / 2 + point_radius * math.sin(angle)),
        ])
    cv2.fillPoly(image, [np.asarray(vertices, dtype=np.int32)], color)
    return cv2.GaussianBlur(image, (7, 7), 1.1)


def make_frames(colors):
    frames = []
    for color in colors:
        frame = np.full((360, 640, 3), 18, dtype=np.uint8)
        star = make_star_image(
            size=180,
            color=color,
            background=(18, 18, 18),
            radius=58,
        )
        frame[90:270, 230:410] = star
        frames.append(frame)
    return frames


class ChromaticDetectionTests(unittest.TestCase):
    def setUp(self):
        # Match the proportions of the full-screen repository template:
        # a large eight-ray star near the center of a dark screenshot.
        height, width = 1127, 1606
        self.template = np.full((height, width, 3), 18, dtype=np.uint8)
        center = (round(width * 0.47), round(height * 0.44))
        vertices = []
        for index in range(16):
            angle = -math.pi / 2 + index * math.pi / 8
            radius = 320 if index % 2 == 0 else 82
            vertices.append([
                round(center[0] + radius * math.cos(angle)),
                round(center[1] + radius * math.sin(angle)),
            ])
        cv2.fillPoly(
            self.template,
            [np.asarray(vertices, dtype=np.int32)],
            (245, 245, 245),
        )
        self.template = cv2.GaussianBlur(self.template, (15, 15), 3.0)

    def test_detects_star_with_rgb_color_changes(self):
        frames = make_frames([
            (255, 35, 35),
            (255, 190, 25),
            (35, 255, 45),
            (35, 120, 255),
            (210, 35, 255),
        ])
        result = detect_chromatic_star(
            frames,
            template_image=self.template,
            minimum_template_score=0.20,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Chromatic")
        self.assertEqual(result["recognition_basis"], "chromatic_star_rgb")
        self.assertGreaterEqual(result["votes"], 3)
        self.assertGreater(result["rgb_change"], 48.0)

    def test_static_colorful_star_is_not_chromatic(self):
        frames = make_frames([(35, 190, 255)] * 5)
        result = detect_chromatic_star(
            frames,
            template_image=self.template,
            minimum_template_score=0.20,
        )
        self.assertIsNone(result)

    def test_star_shape_without_saturated_rgb_is_not_chromatic(self):
        frames = make_frames([(245, 245, 245)] * 5)
        result = detect_chromatic_star(
            frames,
            template_image=self.template,
            minimum_template_score=0.20,
        )
        self.assertIsNone(result)

    def test_green_brightness_flicker_is_not_chromatic(self):
        # A normal green aura may pulse brighter/darker. RGB magnitude changes
        # a lot, but hue remains green and must not trigger Chromatic.
        frames = make_frames([
            (0, 110, 0),
            (0, 220, 0),
            (0, 150, 0),
            (0, 255, 0),
            (0, 125, 0),
        ])
        result = detect_chromatic_star(
            frames,
            template_image=self.template,
            minimum_template_score=0.20,
        )
        self.assertIsNone(result)

    def test_small_green_hue_jitter_is_not_chromatic(self):
        frames = make_frames([
            (0, 255, 0),
            (12, 255, 0),
            (0, 255, 18),
            (8, 255, 0),
            (0, 245, 12),
        ])
        result = detect_chromatic_star(
            frames,
            template_image=self.template,
            minimum_template_score=0.20,
        )
        self.assertIsNone(result)

    def test_missing_template_does_not_claim_a_match(self):
        frames = make_frames([
            (255, 35, 35),
            (35, 255, 45),
            (35, 120, 255),
        ])
        result = detect_chromatic_star(frames, template_path="missing-template.png")
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
