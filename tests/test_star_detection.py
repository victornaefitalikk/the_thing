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

    def test_center_star_geometry_detects_eight_ray_star(self):
        from tools.star_detection import detect_center_star_shape

        frame = np.full((450, 800), 12, dtype=np.uint8)
        center = (400, 225)
        points = []
        for index in range(16):
            angle = -math.pi / 2 + index * math.pi / 8
            radius = 34 if index % 2 == 0 else 12
            points.append([
                round(center[0] + radius * math.cos(angle)),
                round(center[1] + radius * math.sin(angle)),
            ])
        cv2.fillPoly(frame, [np.asarray(points, dtype=np.int32)], 235)

        result = detect_center_star_shape(frame)
        self.assertTrue(result["detected"], result)
        self.assertEqual(result["radial_points"], 8)
        self.assertEqual(result["center"], (400.0, 225.0))

    def test_center_star_geometry_rejects_microphone_glyph(self):
        from tools.star_detection import detect_center_star_shape

        frame = np.full((450, 800), 12, dtype=np.uint8)
        roi_side = 90
        microphone = np.zeros((roi_side, roi_side), dtype=np.uint8)
        cv2.rectangle(microphone, (26, 12), (46, 36), 235, -1)
        cv2.circle(microphone, (36, 12), 10, 235, -1)
        cv2.circle(microphone, (36, 36), 10, 235, -1)
        cradle = np.asarray([
            [20, 25], [20, 38], [24, 46], [30, 50],
            [36, 52], [42, 50], [48, 46], [52, 38], [52, 25],
        ], dtype=np.int32)
        cv2.polylines(microphone, [cradle], False, 235, 4)
        cv2.line(microphone, (36, 52), (36, 70), 235, 4)
        cv2.line(microphone, (25, 72), (47, 72), 235, 4)
        frame[180 - 45:180 + 45, 400 - 45:400 + 45] = microphone

        result = detect_center_star_shape(frame)
        self.assertFalse(result["detected"], result)

    def test_center_star_geometry_ignores_off_center_star(self):
        from tools.star_detection import detect_center_star_shape

        frame = np.full((450, 800), 12, dtype=np.uint8)
        points = []
        center = (510, 225)
        for index in range(16):
            angle = -math.pi / 2 + index * math.pi / 8
            radius = 30 if index % 2 == 0 else 10
            points.append([
                round(center[0] + radius * math.cos(angle)),
                round(center[1] + radius * math.sin(angle)),
            ])
        cv2.fillPoly(frame, [np.asarray(points, dtype=np.int32)], 235)

        result = detect_center_star_shape(frame)
        self.assertFalse(result["detected"], result)

    def test_off_center_shape_is_not_accepted(self):
        frame = make_star(
            8, (245, 245, 245), (22, 22, 22), center=(710, 225)
        )
        points, _hue, _center = _detect_star_geometry(frame)
        self.assertIsNone(points)


if __name__ == "__main__":
    unittest.main()
