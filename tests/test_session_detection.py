import unittest

import cv2
import numpy as np

from tools.session_detection import (
    analyze_star_color_gradient,
    detect_matrix_overdrive,
    detect_reveal_transition,
    detect_star_cutscene,
    detect_virtual_fatal_error,
)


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

    def test_repository_cutscene_detects_white_core_color_gradient(self):
        import cv2
        from pathlib import Path

        screenshot_path = (
            Path(__file__).resolve().parents[1]
            / "Captura de tela 2026-12-17 200052.png"
        )
        frame = cv2.imread(str(screenshot_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        # Main's capture pipeline supplies RGB arrays to this helper.
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        cutscene = detect_star_cutscene(gray)
        self.assertTrue(cutscene["detected"], cutscene)

        # The cutscene detector downsizes its working frame to a 960px long side.
        height, width = frame.shape[:2]
        scale = min(1.0, 960.0 / max(width, height))
        if scale < 1.0:
            frame = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        gradient = analyze_star_color_gradient(frame, cutscene["box"])
        self.assertTrue(gradient["detected"], gradient)
        self.assertTrue(gradient["has_white_core"])
        self.assertTrue(gradient["has_colored_rays"])

    def test_star_silhouette_check_rejects_a_round_glow(self):
        from tools.session_detection import _star_silhouette_check

        size = 180
        template = np.zeros((size, size), dtype=np.uint8)
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 76 if index % 2 == 0 else 24
            points.append([
                round(size / 2 + radius * np.cos(angle)),
                round(size / 2 + radius * np.sin(angle)),
            ])
        cv2.fillPoly(template, [np.asarray(points, dtype=np.int32)], 245)

        frame = np.zeros((240, 320), dtype=np.uint8)
        star = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(star, [np.asarray(points, dtype=np.int32)], 245)
        frame[30:210, 70:250] = star
        accepted = _star_silhouette_check(frame, (70, 30, 180, 180), template)
        self.assertTrue(accepted["valid"], accepted)

        round_frame = np.zeros((240, 320), dtype=np.uint8)
        cv2.circle(round_frame, (160, 120), 74, 245, thickness=-1)
        rejected = _star_silhouette_check(
            round_frame, (70, 30, 180, 180), template
        )
        self.assertFalse(rejected["valid"], rejected)

    @staticmethod
    def _solid_rgb_frame(hue, saturation=220, value=220):
        hsv = np.uint8([[[hue, saturation, value]]])
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
        frame = np.empty((120, 160, 3), dtype=np.uint8)
        frame[:] = rgb
        return frame

    def test_matrix_overdrive_detects_delayed_red_at_same_saturation(self):
        baseline = [60, 220, 210]  # Matrix's earlier green/yellow phase.
        frames = [
            self._solid_rgb_frame(60),
            self._solid_rgb_frame(58),
            self._solid_rgb_frame(2),
            self._solid_rgb_frame(1),
            self._solid_rgb_frame(178),
            self._solid_rgb_frame(3),
        ]
        result = detect_matrix_overdrive(frames, baseline, (50, 50))
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["red_samples"], 3)
        self.assertLessEqual(result["saturation_delta"], 16)

    def test_matrix_overdrive_rejects_red_with_different_saturation(self):
        baseline = [60, 220, 210]
        frames = [
            self._solid_rgb_frame(2, saturation=70),
            self._solid_rgb_frame(1, saturation=70),
            self._solid_rgb_frame(178, saturation=70),
            self._solid_rgb_frame(3, saturation=70),
        ]
        result = detect_matrix_overdrive(frames, baseline, (50, 50))
        self.assertFalse(result["detected"], result)

    def test_matrix_overdrive_rejects_already_red_baseline(self):
        frames = [self._solid_rgb_frame(2) for _ in range(5)]
        result = detect_matrix_overdrive(frames, [2, 220, 210], (50, 50))
        self.assertFalse(result["detected"], result)

    @staticmethod
    def _virtual_fatal_frames():
        size = 160
        template = np.zeros((size, size), dtype=np.uint8)
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 67 if index % 2 == 0 else 22
            points.append([
                round(size / 2 + radius * np.cos(angle)),
                round(size / 2 + radius * np.sin(angle)),
            ])
        cv2.fillPoly(template, [np.asarray(points, dtype=np.int32)], 255)

        palette = {
            "white": (255, 255, 255),
            "red": (204, 61, 61),
            "blue": (61, 75, 204),
            "green": (61, 204, 75),
            "dark": (12, 12, 12),
        }
        # The star is deliberately offset from screen center. It flickers
        # blue/green while the surrounding background remains blue; only after
        # the star settles green does the background flicker and settle green.
        sequence = [
            ("white", "dark"),
            ("white", "dark"),
            ("blue", "blue"),
            ("green", "blue"),
            ("blue", "blue"),
            ("green", "blue"),
            ("blue", "blue"),
            ("green", "blue"),
            ("green", "blue"),
            ("green", "green"),
            ("green", "blue"),
            ("green", "green"),
            ("green", "green"),
        ]
        frames = []
        for star_name, background_name in sequence:
            frame = np.empty((360, 640, 3), dtype=np.uint8)
            frame[:] = palette[background_name]
            offset_points = np.asarray(points, dtype=np.int32) + np.array(
                [500 - size // 2, 115 - size // 2],
                dtype=np.int32,
            )
            cv2.fillPoly(
                frame,
                [offset_points],
                palette[star_name],
            )
            frames.append(frame)
        return frames, template

    def test_virtual_fatal_error_requires_complete_ordered_sequence(self):
        frames, template = self._virtual_fatal_frames()
        result = detect_virtual_fatal_error(
            frames,
            template_images=[("test", template)],
        )
        self.assertTrue(result["detected"], result)
        self.assertEqual(result["reason"], "Virtual: Fatal Error color sequence confirmed")
        self.assertGreaterEqual(result["star_blue_green_switches"], 2)
        self.assertGreaterEqual(result["background_blue_green_switches"], 1)
        self.assertTrue(result["background_stayed_blue_during_star_flicker"])
        self.assertTrue(result["final_green_star"])
        self.assertTrue(result["final_green_background"])
        self.assertNotEqual(result["star_box"][0] + result["star_box"][2] / 2, 320)
        self.assertTrue(
            any(item["color"] == "blue" for item in result["star_trace"]),
            result["star_trace"],
        )

    def test_virtual_fatal_error_candidate_is_held_before_background_phase(self):
        frames, template = self._virtual_fatal_frames()
        result = detect_virtual_fatal_error(
            frames[:6],
            template_images=[("test", template)],
        )
        self.assertFalse(result["detected"], result)
        self.assertTrue(result["candidate"], result)
        self.assertTrue(result["white_start"])
        self.assertTrue(result["background_stayed_blue_during_star_flicker"])

    def test_virtual_fatal_error_rejects_wrong_phase_order(self):
        frames, template = self._virtual_fatal_frames()
        # The background changes green before the star has finished flickering.
        wrong_order = frames[:6] + frames[9:11] + frames[6:9]
        result = detect_virtual_fatal_error(
            wrong_order,
            template_images=[("test", template)],
        )
        self.assertFalse(result["detected"], result)

    def test_flat_colored_star_is_not_misreported_as_gradient(self):
        frame = np.zeros((240, 240, 3), dtype=np.uint8)
        points = []
        center = (120, 120)
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 82 if index % 2 == 0 else 24
            points.append([
                round(center[0] + radius * np.cos(angle)),
                round(center[1] + radius * np.sin(angle)),
            ])
        cv2.fillPoly(
            frame,
            [np.asarray(points, dtype=np.int32)],
            (30, 240, 90),
        )
        result = analyze_star_color_gradient(frame, (20, 20, 200, 200))
        self.assertFalse(result["detected"])
        self.assertFalse(result["has_white_core"])

    def test_white_core_with_colored_rays_is_detected_as_gradient(self):
        frame = np.zeros((240, 240, 3), dtype=np.uint8)
        points = []
        center_x, center_y = 120, 120
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 86 if index % 2 == 0 else 27
            points.append([
                round(center_x + radius * np.cos(angle)),
                round(center_y + radius * np.sin(angle)),
            ])
        mask = np.zeros((240, 240), dtype=np.uint8)
        cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 255)
        yy, xx = np.indices((240, 240))
        radius = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)
        amount = np.clip((radius - 12.0) / 75.0, 0.0, 1.0)
        white = np.array([250.0, 250.0, 245.0], dtype=np.float32)
        green = np.array([24.0, 245.0, 92.0], dtype=np.float32)
        colors = (
            white[None, None, :] * (1.0 - amount[:, :, None])
            + green[None, None, :] * amount[:, :, None]
        )
        frame[mask > 0] = np.clip(
            colors[mask > 0], 0, 255
        ).astype(np.uint8)

        result = analyze_star_color_gradient(frame, (20, 20, 200, 200))
        self.assertTrue(result["detected"], result)
        self.assertTrue(result["has_white_core"])
        self.assertTrue(result["has_colored_rays"])
        self.assertGreaterEqual(result["gradient_strength"], 18.0)

    def test_dark_screen_without_star_does_not_trigger(self):
        frame = np.full((720, 1280), 12, dtype=np.uint8)
        result = detect_star_cutscene(frame)
        self.assertFalse(result["detected"])

    def test_missing_frames_are_safe(self):
        result = detect_reveal_transition(None, None)
        self.assertFalse(result["detected"])


if __name__ == "__main__":
    unittest.main()
