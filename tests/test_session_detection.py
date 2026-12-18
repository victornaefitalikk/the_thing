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
    def test_star_box_cannot_shrink_during_approach_phase(self):
        from tools.session_detection import _is_growth_compatible

        previous_box = (240, 120, 64, 64)
        # A higher-scoring small core match must not replace the larger box.
        self.assertFalse(
            _is_growth_compatible(
                (252, 132, 48, 48),
                previous_box,
                keep_largest=True,
            )
        )
        # A genuinely larger match is accepted and can grow the box.
        self.assertTrue(
            _is_growth_compatible(
                (230, 110, 84, 84),
                previous_box,
                keep_largest=True,
            )
        )
        # The deliberate initial-wide -> normal phase may still resize it.
        self.assertTrue(
            _is_growth_compatible(
                (252, 132, 48, 48),
                previous_box,
                keep_largest=False,
            )
        )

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

    def test_star_cutscene_without_roll_button_uses_star_and_backdrop(self):
        from tools.chromatic_detection import (
            _default_template_path,
            _extract_star_crop,
        )
        template_path = _default_template_path()
        self.assertIsNotNone(template_path)
        template_image = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(template_image)
        star_crop = _extract_star_crop(template_image)
        self.assertIsNotNone(star_crop)

        frame = np.full((720, 1280), 145, dtype=np.uint8)
        target_height = 86
        target_width = max(
            24,
            round(star_crop.shape[1] * target_height / star_crop.shape[0]),
        )
        star = cv2.resize(
            star_crop,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )
        # Deliberately offset and keep the star below the old 18% scale floor.
        left, top = 810, 140
        frame[top:top + target_height, left:left + target_width] = star

        result = detect_star_cutscene(frame)
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["template_score"], 0.36)
        self.assertLess(result["box"][3] / frame.shape[0], 0.18)

    def test_tiny_offset_star_is_found_without_roll_button(self):
        from tools.chromatic_detection import (
            _default_template_path,
            _extract_star_crop,
        )

        template_path = _default_template_path()
        self.assertIsNotNone(template_path)
        template_image = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(template_image)
        star_crop = _extract_star_crop(template_image)
        self.assertIsNotNone(star_crop)

        frame = np.full((720, 1280), 18, dtype=np.uint8)
        # 32px is below the old 6% normal-search floor (43px at this height).
        target_height = 32
        target_width = max(
            24,
            round(star_crop.shape[1] * target_height / star_crop.shape[0]),
        )
        star = cv2.resize(
            star_crop,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )
        left, top = 905, 210
        frame[top:top + target_height, left:left + target_width] = star

        # No Roll-button event is simulated: this is the normal initial phase.
        result = detect_star_cutscene(frame, search_phase="normal")
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["template_score"], 0.36)
        self.assertLess(result["box"][3] / frame.shape[0], 0.06)

    def test_virtual_fatal_error_reference_video_triggers_cutscene_gate(self):
        from pathlib import Path

        video_path = (
            Path(__file__).resolve().parents[1] / "virtual_fatal_error.mp4"
        )
        self.assertTrue(video_path.is_file(), video_path)
        capture = cv2.VideoCapture(str(video_path))
        self.assertTrue(capture.isOpened(), "Could not open reference video")

        diagnostics = []
        source_index = -1
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            source_index += 1
            # Sample the opening reveal at a cadence similar to live monitoring.
            if source_index < 27 or (source_index - 27) % 10:
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            result = detect_star_cutscene(gray)
            diagnostics.append({
                "frame": source_index,
                "detected": result["detected"],
                "reason": result["reason"],
                "score": result["template_score"],
                "box": result["box"],
                "dark_ratio": result["dark_ratio"],
                "background_edges": result["background_edge_ratio"],
            })
            if result["detected"]:
                break
            if len(diagnostics) >= 48:
                break
        capture.release()
        self.assertTrue(
            any(item["detected"] for item in diagnostics),
            diagnostics,
        )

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
            "dark_blue": (6, 6, 19),
            "dark_red": (19, 3, 5),
            "dark_green": (7, 22, 8),
        }
        # This mirrors the video: white hold; coupled blue/red pulses; a
        # blue/green star flicker; a long green-star hold; then a red backdrop
        # flash while the star stays green, followed by a green backdrop.
        sequence = [
            ("white", "dark_blue"),
            ("white", "dark_blue"),
            ("white", "dark_blue"),
            ("blue", "dark_blue"),
            ("red", "dark_red"),
            ("blue", "dark_blue"),
            ("red", "dark_red"),
            ("blue", "dark_blue"),
            ("blue", "dark_blue"),
            ("green", "dark_green"),
            ("blue", "dark_blue"),
            ("green", "dark_green"),
            ("blue", "dark_blue"),
            ("green", "dark_green"),
            ("blue", "dark_blue"),
            ("green", "dark_green"),
            ("green", "dark_green"),
            ("green", "dark_green"),
            ("green", "dark_green"),
            ("green", "dark_green"),
            ("green", "dark_green"),
            ("green", "dark_green"),
            ("green", "dark_red"),
            ("green", "dark_red"),
            ("green", "dark_green"),
            ("green", "dark_green"),
            ("green", "dark_green"),
        ]
        frames = []
        for star_name, background_name in sequence:
            frame = np.empty((360, 640, 3), dtype=np.uint8)
            frame[:] = palette[background_name]
            # Deliberately place the star away from the screen center.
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

    def test_virtual_fatal_error_matches_video_and_late_background_flash(self):
        frames, template = self._virtual_fatal_frames()
        result = detect_virtual_fatal_error(
            frames,
            template_images=[("test", template)],
        )
        self.assertTrue(result["detected"], result)
        self.assertEqual(
            result["reason"],
            "Virtual: Fatal Error color sequence confirmed",
        )
        self.assertGreaterEqual(result["star_red_blue_switches"], 2)
        self.assertGreaterEqual(result["star_blue_green_switches"], 2)
        self.assertTrue(result["background_followed_star"])
        self.assertTrue(result["final_green_star"])
        self.assertTrue(result["background_phase_started_after_star"])
        self.assertTrue(result["final_green_background"])
        self.assertNotEqual(
            result["star_box"][0] + result["star_box"][2] / 2,
            320,
        )
        self.assertTrue(
            any(item["color"] == "blue" for item in result["star_trace"]),
            result["star_trace"],
        )

    def test_virtual_fatal_error_detects_when_live_capture_misses_white_opening(self):
        frames, template = self._virtual_fatal_frames()
        # Jane confirms the cutscene over multiple scans, so the short initial
        # white hold may have ended before color sampling begins.
        result = detect_virtual_fatal_error(
            frames[3:],
            template_images=[("test", template)],
        )
        self.assertFalse(result["white_start"], result)
        self.assertTrue(result["candidate"], result)
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["star_red_blue_switches"], 2)
        self.assertGreaterEqual(result["star_blue_green_switches"], 2)
        self.assertTrue(result["background_phase_started_after_star"])
        self.assertTrue(result["final_green_background"])

    def test_virtual_fatal_error_waits_for_late_background_flash(self):
        frames, template = self._virtual_fatal_frames()
        # Keep the early star phases and its final green hold, but omit the
        # background-only red/green flash at the end.
        result = detect_virtual_fatal_error(
            frames[:22],
            template_images=[("test", template)],
        )
        self.assertFalse(result["detected"], result)
        self.assertTrue(result["candidate"], result)
        self.assertTrue(result["white_start"])
        self.assertTrue(result["background_followed_star"])
        self.assertTrue(result["final_green_star"])
        self.assertFalse(result["background_phase_started_after_star"])

    def test_virtual_fatal_error_rejects_background_flash_before_star_settles(self):
        frames, template = self._virtual_fatal_frames()
        # Move the late backdrop flash before the stable green-star run.
        wrong_order = frames[:15] + frames[22:24] + frames[15:22] + frames[24:]
        result = detect_virtual_fatal_error(
            wrong_order,
            template_images=[("test", template)],
        )
        self.assertFalse(result["detected"], result)

    def test_virtual_fatal_dark_background_hues_are_classified(self):
        from tools.session_detection import _classify_virtual_fatal_color

        self.assertEqual(
            _classify_virtual_fatal_color([6, 6, 19], allow_dark=True),
            "blue",
        )
        self.assertEqual(
            _classify_virtual_fatal_color([19, 3, 5], allow_dark=True),
            "red",
        )
        self.assertEqual(
            _classify_virtual_fatal_color([7, 22, 8], allow_dark=True),
            "green",
        )
    def test_repository_virtual_fatal_error_video_matches_ordered_sequence(self):
        from pathlib import Path

        video_path = (
            Path(__file__).resolve().parents[1] / "virtual_fatal_error.mp4"
        )
        self.assertTrue(video_path.is_file(), video_path)

        capture = cv2.VideoCapture(str(video_path))
        self.assertTrue(capture.isOpened(), "Could not open reference video")
        frames = []
        source_index = -1
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            source_index += 1
            # The reveal star first appears at about 0.9 seconds (frame 27).
            if source_index < 27:
                continue
            height, width = bgr.shape[:2]
            scale = min(1.0, 560.0 / max(width, height))
            if scale < 1.0:
                bgr = cv2.resize(
                    bgr,
                    (
                        max(1, round(width * scale)),
                        max(1, round(height * scale)),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        capture.release()

        self.assertGreaterEqual(len(frames), 300)
        result = detect_virtual_fatal_error(
            frames,
            include_diagnostics=True,
        )
        self.assertTrue(result["detected"], result)
        # This recording follows the green/red synchronized flicker route,
        # then resolves to a white star on a sustained blue backdrop.
        self.assertGreaterEqual(result["star_red_green_switches"], 3)
        self.assertTrue(result["background_followed_star"])
        self.assertTrue(result["final_white_star"])
        self.assertTrue(result["final_blue_background"])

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

    def test_white_core_with_many_colored_ray_hues_is_detected_as_gradient(self):
        center_x, center_y = 120, 120
        points = []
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

        # The gradient must be hue-agnostic: green is just one example.
        ray_colors = {
            "green": (24, 245, 92),
            "blue": (40, 110, 250),
            "red": (250, 45, 65),
            "purple": (190, 55, 235),
            "orange": (250, 140, 25),
            "cyan": (20, 230, 230),
        }
        for color_name, ray_rgb in ray_colors.items():
            frame = np.zeros((240, 240, 3), dtype=np.uint8)
            ray = np.asarray(ray_rgb, dtype=np.float32)
            colors = (
                white[None, None, :] * (1.0 - amount[:, :, None])
                + ray[None, None, :] * amount[:, :, None]
            )
            frame[mask > 0] = np.clip(
                colors[mask > 0], 0, 255
            ).astype(np.uint8)

            with self.subTest(ray_color=color_name):
                result = analyze_star_color_gradient(
                    frame, (20, 20, 200, 200)
                )
                self.assertTrue(result["detected"], result)
                self.assertTrue(result["has_white_core"])
                self.assertTrue(result["has_colored_rays"])
                self.assertGreaterEqual(
                    result["gradient_strength"], 18.0
                )

    def test_dark_screen_without_star_does_not_trigger(self):
        frame = np.full((720, 1280), 12, dtype=np.uint8)
        result = detect_star_cutscene(frame)
        self.assertFalse(result["detected"])

    def test_missing_frames_are_safe(self):
        result = detect_reveal_transition(None, None)
        self.assertFalse(result["detected"])


if __name__ == "__main__":
    unittest.main()
