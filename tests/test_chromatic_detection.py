"""Tests for Chromatic's star-template plus RGB-animation detector."""
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.chromatic_detection import (
    _extract_star_crop,
    _load_chromatic_star_template,
    _make_star_mask,
    _load_sol_star_template,
    _sample_star_rgb,
    detect_chromatic_center_color,
    detect_chromatic_star,
    inspect_star_frame,
)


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


def make_collection_menu_frames(colors):
    """Model the dark Sol's RNG Aura Collections page and its animated preview."""
    frames = []
    for color in colors:
        frame = np.full((360, 640, 3), 12, dtype=np.uint8)
        cv2.circle(frame, (320, 178), 22, color, -1, cv2.LINE_AA)
        cv2.ellipse(frame, (320, 217), (82, 10), 0, 0, 360, (135, 135, 135), -1)
        cv2.fillPoly(
            frame,
            [np.asarray([[245, 218], [395, 218], [360, 236], [280, 236]], dtype=np.int32)],
            (80, 80, 80),
        )
        cv2.rectangle(frame, (0, 0), (120, 359), (8, 8, 8), -1)
        cv2.rectangle(frame, (0, 0), (120, 359), (160, 160, 160), 1)
        cv2.putText(
            frame, "Collections", (4, 22), cv2.FONT_HERSHEY_SIMPLEX,
            0.36, (230, 230, 230), 1, cv2.LINE_AA,
        )
        for y, label in zip(
            range(45, 350, 25),
            ["Locked", "Sirius", "Terrors", "Chromatic", "Plasma",
             "Aviator", "Blizzard", "Entropy", "Ethereal", "Locked"],
        ):
            cv2.putText(
                frame, label, (5, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.30, (205, 205, 205), 1, cv2.LINE_AA,
            )
            cv2.line(frame, (0, y + 7), (120, y + 7), (75, 75, 75), 1)
        cv2.rectangle(frame, (520, 65), (639, 295), (8, 8, 8), -1)
        cv2.rectangle(frame, (520, 65), (639, 295), (140, 140, 140), 1)
        for y in range(90, 280, 24):
            cv2.putText(
                frame, "Details", (527, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.28, (210, 210, 210), 1, cv2.LINE_AA,
            )
        frames.append(frame)
    return frames


class StarInspectorOverlayTests(unittest.TestCase):
    @patch("tools.chromatic_detection._sample_star_rgb")
    @patch("tools.chromatic_detection._make_star_mask")
    @patch("tools.session_detection._star_silhouette_check")
    @patch("tools.chromatic_detection._match_star")
    @patch("tools.chromatic_detection._load_sol_star_template")
    def test_rejected_candidate_is_not_drawn_as_a_confirmed_star(
        self,
        load_template,
        match_star,
        silhouette_check,
        make_mask,
        sample_rgb,
    ):
        load_template.return_value = np.ones((32, 32), dtype=np.uint8)
        match_star.return_value = [(0.205, (20, 20, 40, 40))]
        silhouette_check.return_value = {"valid": True}
        make_mask.return_value = np.ones((32, 32), dtype=np.uint8)
        sample_rgb.return_value = ([44, 36, 109], 123.0, 172.0, [0.0] * 8)

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = inspect_star_frame(frame)

        self.assertFalse(result["detected"])
        self.assertEqual(result["overlay_label"], "CANDIDATE 20.5%")
        self.assertTrue(np.array_equal(
            result["annotated"][20, 20],
            np.asarray((245, 165, 70), dtype=np.uint8),
        ))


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

    def test_extracted_template_crop_centers_the_star(self):
        height, width = 600, 900
        template = np.full((height, width, 3), 12, dtype=np.uint8)
        center = (round(width * 0.46), round(height * 0.43))
        vertices = []
        for index in range(16):
            angle = -math.pi / 2 + index * math.pi / 8
            radius = 145 if index % 2 == 0 else 38
            vertices.append([
                round(center[0] + radius * math.cos(angle)),
                round(center[1] + radius * math.sin(angle)),
            ])
        cv2.fillPoly(template, [np.asarray(vertices, dtype=np.int32)], (245, 245, 245))
        template = cv2.GaussianBlur(template, (11, 11), 2.0)

        crop = _extract_star_crop(template)
        self.assertIsNotNone(crop)
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(gray >= 80)
        star_center_x = float(xs.mean())
        star_center_y = float(ys.mean())
        self.assertLess(abs(star_center_x - crop.shape[1] / 2), crop.shape[1] * 0.12)
        self.assertLess(abs(star_center_y - crop.shape[0] / 2), crop.shape[0] * 0.12)

    def test_user_chromatic_star_reference_loads(self):
        reference = _load_chromatic_star_template()
        self.assertIsNotNone(reference)
        self.assertEqual(reference.shape, (96, 96))

    def test_sol_star_reference_loads_as_an_eight_ray_silhouette(self):
        from tools.star_detection import radial_star_points

        reference = _load_sol_star_template()
        self.assertIsNotNone(reference)
        self.assertEqual(reference.ndim, 2)
        self.assertGreaterEqual(reference.shape[0], 400)
        self.assertGreaterEqual(reference.shape[1], 400)
        mask = _make_star_mask(reference)
        contours, _hierarchy = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        self.assertTrue(contours)
        contour = max(contours, key=cv2.contourArea)
        moments = cv2.moments(contour)
        center = (
            moments["m10"] / moments["m00"],
            moments["m01"] / moments["m00"],
        )
        self.assertEqual(
            radial_star_points(contour, center),
            8,
        )

    def test_sol_silhouette_recognizes_large_star_near_frame_edges(self):
        reference = _load_sol_star_template()
        self.assertIsNotNone(reference)
        mask = _make_star_mask(reference)
        ys, xs = np.where(mask)
        tight_mask = mask[
            int(ys.min()):int(ys.max()) + 1,
            int(xs.min()):int(xs.max()) + 1,
        ]

        # Make the live star much larger than the previous 66%-of-frame cap.
        # It remains fully visible but is deliberately off-center.
        star_size = 480
        large_mask = cv2.resize(
            tight_mask.astype(np.uint8),
            (star_size, star_size),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        hues = list(range(132, 180, 4)) + list(range(0, 32, 4))
        frames = []
        for hue in hues:
            rgb = cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0]
            colored_star = np.zeros((star_size, star_size, 3), dtype=np.uint8)
            colored_star[large_mask] = rgb
            colored_star = cv2.GaussianBlur(
                colored_star, (5, 5), 0.7
            )
            frame = np.full((560, 560, 3), 12, dtype=np.uint8)
            frame[40:40 + star_size, 40:40 + star_size] = colored_star
            frames.append(frame)

        result = detect_chromatic_star(
            frames,
            minimum_template_score=0.20,
            include_diagnostics=True,
        )
        self.assertTrue(result["detected"], result)
        self.assertEqual(result["template_variant"], "Sol")
        self.assertEqual(result["color_frames"], len(frames))
        self.assertGreaterEqual(result["hue_span"], 35.0)
        x, y, width, height = result["match_box"]
        self.assertLessEqual(x, 40)
        self.assertLessEqual(y, 40)
        self.assertGreaterEqual(x + width, 40 + star_size)
        self.assertGreaterEqual(y + height, 40 + star_size)

    def test_round_cutscene_dot_is_not_accepted_as_the_sol_star(self):
        reference = _load_sol_star_template()
        self.assertIsNotNone(reference)
        frames = []
        hues = list(range(132, 180, 8)) + list(range(0, 32, 8))
        for hue in hues:
            frame = np.full((640, 640, 3), 10, dtype=np.uint8)
            rgb = cv2.cvtColor(
                np.uint8([[[hue, 255, 240]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0].tolist()
            cv2.circle(frame, (320, 320), 18, rgb, thickness=-1)
            frame = cv2.GaussianBlur(frame, (5, 5), 1.0)
            frames.append(frame)

        result = detect_chromatic_star(
            frames,
            minimum_template_score=0.20,
            include_diagnostics=True,
        )
        self.assertFalse(result["detected"], result)
        self.assertEqual(result["template_variant"], None)
        self.assertEqual(result["color_frames"], 0, result)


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
            minimum_template_score=0.42,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Chromatic")
        self.assertEqual(result["recognition_basis"], "chromatic_star_rgb")
        self.assertGreaterEqual(result["votes"], 3)
        self.assertGreater(result["rgb_change"], 48.0)

    def test_detects_smooth_hue_sweep_with_small_adjacent_steps(self):
        # A real RGB cycle can change smoothly. Every adjacent sample here
        # moves only four OpenCV hue units, below the old seven-unit gate.
        hues = range(0, 60, 4)
        colors = [
            tuple(int(value) for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0])
            for hue in hues
        ]
        result = detect_chromatic_star(
            make_frames(colors),
            template_image=self.template,
            minimum_template_score=0.20,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Chromatic")
        self.assertGreaterEqual(result["hue_motion"], 36.0)
        self.assertGreaterEqual(result["sequential_hue_steps"], 4)

    def test_fast_hue_sweep_samples_every_frame_with_local_tracking(self):
        # Fast color changes must be sampled on every captured frame. The
        # matcher should not need a full-window, multi-scale scan each time.
        hues = range(0, 72, 4)
        colors = [
            tuple(int(value) for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0])
            for hue in hues
        ]
        result = detect_chromatic_star(
            make_frames(colors),
            template_image=self.template,
            minimum_template_score=0.20,
            include_diagnostics=True,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["color_frames"], len(colors))
        self.assertEqual(result["matched_frames"], len(colors))
        self.assertGreater(
            result["tracking"]["local_track_matches"], 0, result
        )
        self.assertGreaterEqual(result["rgb_color_shift"], 72.0)
        self.assertGreaterEqual(result["hue_motion"], 36.0)

    def test_chromatic_survives_frames_after_the_star_disappears(self):
        # A buffered reveal can contain many frames after the star fades.
        # Those unrelated frames must not drown out a complete color sweep.
        hues = range(0, 80, 4)
        colors = [
            tuple(int(value) for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0])
            for hue in hues
        ]
        frames = make_frames(colors)
        hidden_frame = np.full_like(frames[0], 18)
        frames.extend([hidden_frame.copy() for _ in range(60)])

        result = detect_chromatic_star(
            frames,
            template_image=self.template,
            minimum_template_score=0.20,
            include_diagnostics=True,
        )
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["votes"], 10)

    def test_repository_template_detects_smooth_rgb_sweep(self):
        # Exercise the exact startemplate.png committed by the user, rather
        # than only a synthetic template with a different star silhouette.
        template_path = Path(__file__).resolve().parents[1] / "star)template.png"
        template = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(template)
        crop = _extract_star_crop(template)
        self.assertIsNotNone(crop)

        frames = []
        frame_height = 640
        target_height = round(frame_height * 0.42)
        scale = target_height / float(crop.shape[0])
        target_width = max(24, round(crop.shape[1] * scale))
        top = (frame_height - target_height) // 2
        left = (frame_height - target_width) // 2
        gray = crop.astype(np.float32) / 255.0

        for hue in range(0, 60, 4):
            color = cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0].astype(np.float32)
            colored_crop = np.clip(
                gray[:, :, None] * color[None, None, :],
                0,
                255,
            ).astype(np.uint8)
            resized = cv2.resize(
                colored_crop,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
            frame = np.full((frame_height, frame_height, 3), 12, dtype=np.uint8)
            frame[top:top + target_height, left:left + target_width] = resized
            frames.append(frame)

        result = detect_chromatic_star(
            frames,
            template_path=template_path,
            minimum_template_score=0.20,
            include_diagnostics=True,
        )
        self.assertTrue(result["detected"], result)
        self.assertEqual(result["name"], "Chromatic")
        self.assertGreaterEqual(result["votes"], 4)

    def test_repository_template_rejects_green_brightness_flicker(self):
        template_path = Path(__file__).resolve().parents[1] / "star)template.png"
        template = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(template)
        crop = _extract_star_crop(template)
        self.assertIsNotNone(crop)

        frames = []
        frame_height = 640
        target_height = round(frame_height * 0.42)
        scale = target_height / float(crop.shape[0])
        target_width = max(24, round(crop.shape[1] * scale))
        top = (frame_height - target_height) // 2
        left = (frame_height - target_width) // 2
        gray = crop.astype(np.float32) / 255.0

        for value in (110, 220, 150, 255, 125, 190, 90, 230):
            color = cv2.cvtColor(
                np.uint8([[[60, 255, value]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0].astype(np.float32)
            colored_crop = np.clip(
                gray[:, :, None] * color[None, None, :],
                0,
                255,
            ).astype(np.uint8)
            resized = cv2.resize(
                colored_crop,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
            frame = np.full((frame_height, frame_height, 3), 12, dtype=np.uint8)
            frame[top:top + target_height, left:left + target_width] = resized
            frames.append(frame)

        result = detect_chromatic_star(
            frames,
            template_path=template_path,
            minimum_template_score=0.20,
        )
        self.assertIsNone(result)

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

    def test_inspector_can_sample_white_star_rgb_without_weakening_chromatic(self):
        # Inspect Star must report the actual RGB of a white opening star even
        # though its saturation is too low to define a useful hue.
        white_star = make_star_image(
            size=160,
            color=(246, 244, 239),
            background=(12, 12, 16),
            radius=55,
        )
        template_gray = cv2.cvtColor(
            white_star,
            cv2.COLOR_RGB2GRAY,
        )
        mask = _make_star_mask(template_gray)
        sample = _sample_star_rgb(
            white_star,
            (0, 0, 160, 160),
            mask,
            allow_white=True,
        )
        self.assertIsNotNone(sample)
        self.assertIsNone(sample[1])  # White has no meaningful hue.
        self.assertLess(sample[2], 48.0)
        self.assertGreater(sample[0][0], 220.0)
        self.assertGreater(sample[0][1], 220.0)
        self.assertGreater(sample[0][2], 215.0)

        # Automatic Chromatic sampling remains strict and rejects white pixels.
        self.assertIsNone(
            _sample_star_rgb(
                white_star,
                (0, 0, 160, 160),
                mask,
            )
        )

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
            include_diagnostics=True,
        )
        self.assertFalse(result["detected"])
        self.assertFalse(result["chromatic_candidate"])
        self.assertGreater(result["rgb_change"], 48.0)
        self.assertLess(result["rgb_color_shift"], 48.0)
        self.assertEqual(len(result["rgb_trace"]), 5)

    def test_large_rgb_cycle_is_held_as_chromatic_candidate(self):
        # Strong color movement that has not yet spanned the full final
        # confirmation range must still block an ordinary Starscourge guess.
        hues = (0, 6, 12, 18, 24, 30)
        colors = [
            tuple(int(value) for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0])
            for hue in hues
        ]
        result = detect_chromatic_star(
            make_frames(colors),
            template_image=self.template,
            minimum_template_score=0.20,
            include_diagnostics=True,
        )
        self.assertFalse(result["detected"])
        self.assertTrue(result["chromatic_candidate"])
        self.assertGreaterEqual(result["rgb_color_shift"], 48.0)
        self.assertGreaterEqual(result["rgb_color_path"], 70.0)
        self.assertEqual(len(result["rgb_trace"]), 6)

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

    def test_center_color_sequence_rejects_collection_menu_preview(self):
        hues = range(0, 72, 4)
        colors = [
            tuple(int(value) for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0])
            for hue in hues
        ]
        frames = make_collection_menu_frames(colors)
        result = detect_chromatic_center_color(
            frames,
            include_diagnostics=True,
        )

        self.assertFalse(result["detected"], result)
        self.assertFalse(result["chromatic_candidate"], result)
        self.assertEqual(result["center_color_samples"], 0)
        self.assertFalse(result["cutscene_obscuration"]["detected"])

    def test_center_color_sequence_detects_chromatic_without_template(self):
        hues = range(0, 72, 4)
        colors = [
            tuple(int(value) for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0])
            for hue in hues
        ]
        frames = make_frames(colors)
        result = detect_chromatic_center_color(
            frames,
            frame_times=[index * 0.025 for index in range(len(frames))],
            include_diagnostics=True,
        )

        self.assertTrue(result["detected"], result)
        self.assertEqual(result["name"], "Chromatic")
        self.assertEqual(
            result["recognition_basis"],
            "chromatic_center_color_sequence",
        )
        self.assertEqual(result["center_color_samples"], len(frames))
        self.assertGreaterEqual(result["hue_span"], 35.0)
        self.assertGreaterEqual(result["rgb_color_shift"], 72.0)

    def test_center_color_sequence_rejects_static_color_and_brightness_pulses(self):
        frames = make_frames([
            (0, 110, 0),
            (0, 220, 0),
            (0, 150, 0),
            (0, 255, 0),
            (0, 125, 0),
            (0, 190, 0),
        ])
        result = detect_chromatic_center_color(
            frames,
            include_diagnostics=True,
        )

        self.assertFalse(result["detected"], result)
        self.assertFalse(result["chromatic_candidate"], result)
        self.assertLess(result["hue_span"], 22.0)

    def test_center_color_sequence_ignores_off_center_color_cycle(self):
        hues = range(0, 72, 4)
        colors = [
            tuple(int(value) for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0])
            for hue in hues
        ]
        frames = []
        for color in colors:
            frame = np.full((360, 640, 3), 18, dtype=np.uint8)
            star = make_star_image(
                size=180,
                color=color,
                background=(18, 18, 18),
                radius=58,
            )
            frame[35:215, 405:585] = star
            frames.append(frame)

        result = detect_chromatic_center_color(
            frames,
            include_diagnostics=True,
        )
        self.assertFalse(result["detected"], result)
        self.assertEqual(result["center_color_samples"], 0)

    def test_center_color_sequence_ignores_frames_after_star_disappears(self):
        hues = range(0, 80, 4)
        colors = [
            tuple(int(value) for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0])
            for hue in hues
        ]
        frames = make_frames(colors)
        hidden_frame = np.full_like(frames[0], 18)
        frames.extend([hidden_frame.copy() for _ in range(60)])

        result = detect_chromatic_center_color(
            frames,
            include_diagnostics=True,
        )
        self.assertTrue(result["detected"], result)
        self.assertEqual(result["center_color_samples"], len(colors))

    def test_partial_center_color_sweep_is_held_as_chromatic_candidate(self):
        hues = (0, 6, 12, 18, 24, 30)
        colors = [
            tuple(int(value) for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0])
            for hue in hues
        ]
        result = detect_chromatic_center_color(
            make_frames(colors),
            include_diagnostics=True,
        )

        self.assertFalse(result["detected"], result)
        self.assertTrue(result["chromatic_candidate"], result)
        self.assertGreaterEqual(result["rgb_color_shift"], 48.0)

    def test_later_vfe_colors_do_not_complete_an_early_chromatic_candidate(self):
        early_hues = (0, 110, 0, 110, 0, 110)
        late_hues = (60, 110, 60, 110, 60, 110)
        colors = [
            tuple(int(value) for value in cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0])
            for hue in early_hues + late_hues
        ]
        frames = make_frames(colors)
        frame_times = (
            [index * 0.1 for index in range(len(early_hues))]
            + [5.0 + index * 0.1 for index in range(len(late_hues))]
        )

        result = detect_chromatic_center_color(
            frames,
            frame_times=frame_times,
            include_diagnostics=True,
        )

        self.assertFalse(result["detected"], result)
        self.assertTrue(result["chromatic_candidate"], result)
        self.assertEqual(result["center_color_samples"], len(early_hues))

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
