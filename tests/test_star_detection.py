"""Synthetic tests for Jane's local star-shape and center-color detector."""
import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from aura_recognition import _detect_star_geometry, detect_rare_roll


def make_star(
    point_count: int,
    color: tuple[int, int, int],
    background: tuple[int, int, int],
    center: tuple[int, int] = (400, 225),
) -> np.ndarray:
    frame = np.empty((450, 800, 3), dtype=np.uint8)
    frame[:] = background
    vertices = []
    for index in range(point_count * 2):
        angle = -math.pi / 2 + index * math.pi / point_count
        radius = 88 if index % 2 == 0 else 34
        vertices.append([
            round(center[0] + radius * math.cos(angle)),
            round(center[1] + radius * math.sin(angle)),
        ])
    cv2.fillPoly(frame, [np.asarray(vertices, dtype=np.int32)], color)
    return frame


class StarDetectionTests(unittest.TestCase):
    def test_five_point_bright_star_geometry(self):
        frame = make_star(5, (245, 245, 245), (22, 22, 22))
        points, _hue, _center = _detect_star_geometry(frame)
        self.assertEqual(points, 5)

    def test_eight_point_colored_star_geometry(self):
        frame = make_star(8, (255, 0, 220), (22, 22, 22))
        points, hue, center_hsv = _detect_star_geometry(frame)
        self.assertEqual(points, 8)
        self.assertIsNotNone(hue)
        self.assertIsNotNone(center_hsv)
        self.assertGreater(center_hsv[1], 150)

    def test_dark_star_on_light_background(self):
        frame = make_star(8, (0, 0, 0), (238, 238, 238))
        points, _hue, _center = _detect_star_geometry(frame)
        self.assertEqual(points, 8)

    def test_eight_point_shape_alone_triggers_generic_detection(self):
        frames = [
            make_star(8, (245, 245, 245), (22, 22, 22))
            for _ in range(5)
        ]
        result = detect_rare_roll(frames)
        self.assertIsNotNone(result)
        self.assertEqual(result["star_points"], 8)
        self.assertGreaterEqual(result["eight_point_votes"], 3)

    def test_stable_center_color_triggers_when_shape_is_not_eight_points(self):
        frames = [
            make_star(5, (255, 0, 220), (22, 22, 22))
            for _ in range(5)
        ]
        result = detect_rare_roll(frames)
        self.assertIsNotNone(result)
        self.assertEqual(result["center_color_votes"], 5)
        self.assertEqual(result["star_points"], 5)

    def test_point_estimate_can_vary_by_one_between_frames(self):
        frames = [np.zeros((40, 40, 3), dtype=np.uint8) for _ in range(4)]
        observations = [
            (7, 120.0, None),
            (8, 121.0, None),
            (9, 119.0, None),
            (8, 120.0, None),
        ]
        with patch(
            "aura_recognition._detect_star_geometry",
            side_effect=observations,
        ):
            result = detect_rare_roll(frames)
        self.assertIsNotNone(result)
        self.assertEqual(result["star_points"], 8)
        self.assertEqual(result["eight_point_votes"], 4)

    def test_off_center_shape_is_not_accepted(self):
        frame = make_star(
            8, (245, 245, 245), (22, 22, 22), center=(710, 225)
        )
        points, _hue, _center = _detect_star_geometry(frame)
        self.assertIsNone(points)


if __name__ == "__main__":
    unittest.main()
