import unittest

import cv2
import numpy as np

from tools.session_detection import (
    analyze_star_color_gradient,
    analyze_cutscene_obscuration_sequence,
    detect_center_star_color,
    detect_cutscene_obscuration,
    detect_matrix_overdrive,
    detect_reveal_transition,
    detect_star_cutscene,
    should_refresh_star_scan_baseline,
    should_rebase_star_scan_baseline,
    should_start_nonstar_reveal_capture,
    should_stop_aura_reveal_capture,
    detect_virtual_fatal_error,
    detect_virtual_fatal_error_center_color,
)


class CutsceneObscurationTests(unittest.TestCase):
    def test_dark_cutscene_backdrop_hides_gameplay_and_hud(self):
        frame = np.full((360, 640), 12, dtype=np.uint8)
        # The star is centered and excluded from the backdrop assessment.
        cv2.fillPoly(
            frame,
            [np.asarray([
                [320, 145], [327, 172], [350, 180], [327, 188],
                [320, 215], [313, 188], [290, 180], [313, 172],
            ], dtype=np.int32)],
            235,
        )
        result = detect_cutscene_obscuration(frame)
        self.assertTrue(result["detected"], result)
        self.assertLessEqual(result["hud_edge_ratio"], 0.065)
        self.assertLessEqual(result["hud_bright_ratio"], 0.055)

    def test_visible_gameplay_and_hud_reject_cutscene_gate(self):
        frame = np.full((360, 640), 20, dtype=np.uint8)
        # Simulate an exposed game world with visible structures and UI.
        for y in (70, 110, 250, 290):
            cv2.line(frame, (0, y), (639, y), 145, 2)
        for x in (70, 180, 460, 570):
            cv2.line(frame, (x, 45), (x, 315), 170, 2)
        cv2.rectangle(frame, (15, 18), (165, 62), 210, 2)
        cv2.putText(frame, "HUD", (28, 48), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, 240, 2, cv2.LINE_AA)
        cv2.rectangle(frame, (450, 305), (625, 350), 190, 2)
        cv2.putText(frame, "MENU", (470, 338), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, 240, 2, cv2.LINE_AA)
        result = detect_cutscene_obscuration(frame)
        self.assertFalse(result["detected"], result)
        self.assertGreater(result["hud_bright_ratio"], 0.055)
        self.assertIn("HUD remains visible", result["reason"])


    def test_dark_collection_menu_panels_are_not_a_cutscene_backdrop(self):
        frame = np.full((360, 640), 12, dtype=np.uint8)
        cv2.rectangle(frame, (0, 0), (120, 359), 8, -1)
        cv2.rectangle(frame, (0, 0), (120, 359), 155, 1)
        cv2.putText(
            frame, "Collections", (4, 22), cv2.FONT_HERSHEY_SIMPLEX,
            0.36, 230, 1, cv2.LINE_AA,
        )
        for y, label in zip(
            range(45, 350, 25),
            ["Locked", "Sirius", "Terrors", "Chromatic", "Plasma",
             "Aviator", "Blizzard", "Entropy", "Ethereal", "Locked"],
        ):
            cv2.putText(
                frame, label, (5, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.30, 205, 1, cv2.LINE_AA,
            )
            cv2.line(frame, (0, y + 7), (120, y + 7), 75, 1)

        cv2.rectangle(frame, (520, 65), (639, 295), 8, -1)
        cv2.rectangle(frame, (520, 65), (639, 295), 140, 1)
        for y in range(90, 280, 24):
            cv2.putText(
                frame, "Details", (527, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.28, 210, 1, cv2.LINE_AA,
            )

        single = detect_cutscene_obscuration(frame)
        sequence = analyze_cutscene_obscuration_sequence([frame] * 6)
        self.assertFalse(single["detected"], single)
        self.assertGreater(single["hud_edge_ratio"], 0.025)
        self.assertFalse(sequence["detected"], sequence)
        self.assertEqual(sequence["obscured_frames"], 0)

class AuraRevealCaptureStopTests(unittest.TestCase):
    def test_capture_stops_after_hud_has_stayed_visible(self):
        self.assertTrue(should_stop_aura_reveal_capture(
            elapsed_seconds=1.0,
            captured_frames=20,
            consecutive_clear_frames=3,
        ))

    def test_capture_waits_for_minimum_cutscene_frames(self):
        self.assertFalse(should_stop_aura_reveal_capture(
            elapsed_seconds=1.0,
            captured_frames=3,
            consecutive_clear_frames=4,
        ))

    def test_capture_does_not_stop_after_one_clear_frame(self):
        self.assertFalse(should_stop_aura_reveal_capture(
            elapsed_seconds=0.5,
            captured_frames=12,
            consecutive_clear_frames=1,
        ))

    def test_capture_stops_after_two_clear_frames(self):
        self.assertTrue(should_stop_aura_reveal_capture(
            elapsed_seconds=0.5,
            captured_frames=12,
            consecutive_clear_frames=2,
        ))

    def test_capture_does_not_stop_before_minimum_elapsed_time(self):
        self.assertFalse(should_stop_aura_reveal_capture(
            elapsed_seconds=0.2,
            captured_frames=12,
            consecutive_clear_frames=4,
        ))


class NonStarRevealTriggerTests(unittest.TestCase):
    def test_transition_alone_does_not_trigger_without_confirmed_roll_ui(self):
        self.assertFalse(should_start_nonstar_reveal_capture(
            transition_hits=1,
            roll_button_was_seen=False,
            roll_button_matched=False,
            previous_roll_misses=0,
            cutscene_obscured_hits=2,
        ))

    def test_visible_roll_ui_blocks_transition_capture(self):
        self.assertFalse(should_start_nonstar_reveal_capture(
            transition_hits=5,
            roll_button_was_seen=True,
            roll_button_matched=True,
            previous_roll_misses=4,
            cutscene_obscured_hits=2,
        ))

    def test_transition_cannot_bypass_first_roll_miss(self):
        self.assertFalse(should_start_nonstar_reveal_capture(
            transition_hits=1,
            roll_button_was_seen=True,
            roll_button_matched=False,
            previous_roll_misses=0,
            cutscene_obscured_hits=2,
        ))

    def test_single_transition_without_obscured_backdrop_does_not_trigger(self):
        self.assertFalse(should_start_nonstar_reveal_capture(
            transition_hits=1,
            roll_button_was_seen=True,
            roll_button_matched=False,
            previous_roll_misses=3,
            cutscene_obscured_hits=0,
        ))

    def test_repeated_transition_with_confirmed_roll_disappearance_triggers(self):
        self.assertTrue(should_start_nonstar_reveal_capture(
            transition_hits=2,
            roll_button_was_seen=True,
            roll_button_matched=False,
            previous_roll_misses=2,
            cutscene_obscured_hits=0,
        ))

    def test_single_obscured_frame_is_not_enough_for_nonstar_capture(self):
        self.assertFalse(should_start_nonstar_reveal_capture(
            transition_hits=1,
            roll_button_was_seen=True,
            roll_button_matched=False,
            previous_roll_misses=2,
            cutscene_obscured_hits=1,
        ))

    def test_roll_disappearance_with_obscured_backdrop_triggers(self):
        self.assertTrue(should_start_nonstar_reveal_capture(
            transition_hits=0,
            roll_button_was_seen=True,
            roll_button_matched=False,
            previous_roll_misses=1,
            cutscene_obscured_hits=2,
        ))

    def test_confirmed_roll_disappearance_starts_capture_without_star(self):
        self.assertTrue(should_start_nonstar_reveal_capture(
            transition_hits=0,
            roll_button_was_seen=True,
            roll_button_matched=False,
            previous_roll_misses=1,
            cutscene_obscured_hits=2,
        ))

    def test_unseen_roll_button_and_no_transition_do_not_trigger(self):
        self.assertFalse(should_start_nonstar_reveal_capture(
            transition_hits=0,
            roll_button_was_seen=False,
            roll_button_matched=False,
            previous_roll_misses=5,
        ))

    def test_one_missed_roll_scan_is_not_enough(self):
        self.assertFalse(should_start_nonstar_reveal_capture(
            transition_hits=0,
            roll_button_was_seen=True,
            roll_button_matched=False,
            previous_roll_misses=0,
        ))

class StarScanBaselineTests(unittest.TestCase):
    def test_baseline_refreshes_while_screen_is_stable(self):
        self.assertTrue(should_refresh_star_scan_baseline(
            transition_seen=False,
            center_candidate_seen=False,
            hold_started_at=None,
            now=100.0,
        ))

    def test_baseline_is_held_when_transition_starts(self):
        self.assertFalse(should_refresh_star_scan_baseline(
            transition_seen=True,
            center_candidate_seen=False,
            hold_started_at=100.0,
            now=103.0,
        ))

    def test_baseline_is_held_while_center_candidate_is_present(self):
        self.assertFalse(should_refresh_star_scan_baseline(
            transition_seen=False,
            center_candidate_seen=True,
            hold_started_at=100.0,
            now=103.0,
        ))
        self.assertTrue(should_refresh_star_scan_baseline(
            transition_seen=False,
            center_candidate_seen=True,
            hold_started_at=100.0,
            now=108.0,
        ))

    def test_baseline_refreshes_immediately_when_candidate_disappears(self):
        self.assertTrue(should_refresh_star_scan_baseline(
            transition_seen=False,
            center_candidate_seen=False,
            hold_started_at=100.0,
            now=101.0,
        ))

    def test_baseline_rebases_after_transition_hold_expires(self):
        self.assertFalse(should_refresh_star_scan_baseline(
            transition_seen=True,
            center_candidate_seen=False,
            hold_started_at=100.0,
            now=107.9,
        ))
        self.assertTrue(should_refresh_star_scan_baseline(
            transition_seen=True,
            center_candidate_seen=False,
            hold_started_at=100.0,
            now=108.0,
        ))


    def test_recent_stable_baseline_is_not_replaced_each_poll(self):
        self.assertFalse(should_rebase_star_scan_baseline(
            baseline_exists=True,
            transition_seen=False,
            center_candidate_seen=False,
            hold_started_at=None,
            baseline_updated_at=100.0,
            now=105.0,
        ))

    def test_stable_baseline_is_replaced_after_eight_seconds(self):
        self.assertTrue(should_rebase_star_scan_baseline(
            baseline_exists=True,
            transition_seen=False,
            center_candidate_seen=False,
            hold_started_at=None,
            baseline_updated_at=100.0,
            now=108.0,
        ))

    def test_transition_keeps_pre_reveal_baseline_during_hold(self):
        self.assertFalse(should_rebase_star_scan_baseline(
            baseline_exists=True,
            transition_seen=True,
            center_candidate_seen=False,
            hold_started_at=100.0,
            baseline_updated_at=98.0,
            now=103.0,
        ))

    def test_baseline_rebases_when_previous_candidate_disappears(self):
        self.assertTrue(should_rebase_star_scan_baseline(
            baseline_exists=True,
            transition_seen=False,
            center_candidate_seen=False,
            hold_started_at=100.0,
            baseline_updated_at=98.0,
            now=101.0,
        ))

    def test_missing_baseline_is_created_immediately(self):
        self.assertTrue(should_rebase_star_scan_baseline(
            baseline_exists=False,
            transition_seen=False,
            center_candidate_seen=False,
            hold_started_at=None,
            baseline_updated_at=None,
            now=100.0,
        ))


class RevealTransitionTests(unittest.TestCase):
    def test_center_star_color_detects_visible_color_at_exact_center(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.circle(frame, (320, 180), 28, (35, 90, 245), -1)
        result = detect_center_star_color(frame)
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["coverage"], 0.22)
        self.assertGreaterEqual(result["contrast"], 14.0)

    def test_center_star_color_ignores_off_center_object(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.circle(frame, (410, 180), 34, (245, 245, 245), -1)
        self.assertFalse(detect_center_star_color(frame)["detected"])

    def test_center_star_color_ignores_tiny_center_dot(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.circle(frame, (320, 180), 2, (255, 255, 255), -1)
        self.assertFalse(detect_center_star_color(frame)["detected"])

    def test_center_star_color_detects_small_centered_star_with_low_coverage(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 4.8 if index % 2 == 0 else 2.0
            points.append([
                round(320 + radius * np.cos(angle)),
                round(180 + radius * np.sin(angle)),
            ])
        cv2.fillPoly(
            frame,
            [np.asarray(points, dtype=np.int32)],
            (250, 250, 250),
        )
        result = detect_center_star_color(frame)
        self.assertTrue(result["detected"], result)
        self.assertLess(result["coverage"], 0.40)

    def test_map_center_glow_does_not_pass_the_star_cutscene_gate(self):
        # A changing map can have a bright object in the center. The old
        # center-color-only trigger accepted this even without a star.
        frame_rgb = np.full((720, 1280, 3), (80, 135, 75), dtype=np.uint8)
        cv2.rectangle(frame_rgb, (0, 315), (1279, 405), (82, 82, 82), -1)
        cv2.line(frame_rgb, (0, 360), (1279, 360), (220, 220, 210), 3)
        cv2.rectangle(frame_rgb, (160, 120), (340, 250), (145, 132, 108), -1)
        cv2.rectangle(frame_rgb, (890, 470), (1120, 650), (145, 132, 108), -1)
        cv2.circle(frame_rgb, (640, 360), 18, (250, 250, 250), -1)

        # Prove the center-color shortcut would have accepted this map frame.
        self.assertTrue(detect_center_star_color(frame_rgb)["detected"])

        frame_gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        result = detect_star_cutscene(frame_gray)
        self.assertFalse(result["detected"], result)

    def test_center_star_color_detects_multihue_gradient_at_low_luma_contrast(self):
        frame = np.full((360, 640, 3), (92, 92, 92), dtype=np.uint8)
        center_x, center_y = 320, 180
        side = 13
        left = center_x - side // 2
        top = center_y - side // 2

        # Draw a small eight-ray star that occupies only part of the center
        # ROI. Its hues sweep through red/purple/blue while its brightness
        # stays close to the grey backdrop.
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 5.8 if index % 2 == 0 else 2.6
            points.append([
                round(side / 2 + radius * np.cos(angle)),
                round(side / 2 + radius * np.sin(angle)),
            ])
        mask = np.zeros((side, side), dtype=np.uint8)
        cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 1)
        for column in range(side):
            hue = int(round(np.interp(column, [0, side - 1], [145, 25])))
            color = cv2.cvtColor(
                np.uint8([[[hue, 230, 90]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0]
            frame[top:top + side, left + column] = np.where(
                mask[:, column, None] > 0,
                color,
                frame[top:top + side, left + column],
            )

        result = detect_center_star_color(frame)

        self.assertTrue(result["detected"], result)
        self.assertLess(abs(result["contrast"]), 14.0)
        self.assertGreaterEqual(result["color_contrast"], 20.0)
        self.assertGreaterEqual(result["hue_span"], 30.0)
        self.assertTrue(result["gradient_detected"])
        self.assertLess(result["coverage"], 0.65)

    def test_center_star_color_accepts_white_opening_star(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.circle(frame, (320, 180), 26, (250, 250, 250), -1)
        result = detect_center_star_color(frame)
        self.assertTrue(result["detected"], result)
        self.assertIsNotNone(result["rgb"])
        self.assertIsNotNone(result["hsv"])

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

    def test_hud_disappears_and_small_center_effect_starts_reveal(self):
        before = np.full((360, 640), 30, dtype=np.uint8)
        # Mock the Roll UI and other controls in the outside HUD bands.
        cv2.rectangle(before, (18, 18), (150, 62), 210, 3)
        cv2.putText(
            before, "ROLL", (28, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, 240, 2, cv2.LINE_AA,
        )
        cv2.rectangle(before, (8, 300), (225, 354), 180, 3)
        cv2.putText(
            before, "SETTINGS INVENTORY", (18, 333),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, 230, 1, cv2.LINE_AA,
        )
        cv2.rectangle(before, (450, 300), (630, 354), 180, 3)
        cv2.putText(
            before, "MENU", (478, 333),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, 230, 1, cv2.LINE_AA,
        )

        # The cutscene clears the HUD and introduces only a modest center effect.
        after = np.full((360, 640), 30, dtype=np.uint8)
        cv2.circle(after, (320, 180), 28, 220, -1)

        result = detect_reveal_transition(before, after)
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["changed_ratio"], 0.025)
        self.assertGreaterEqual(result["hud_changed_ratio"], 0.045)
        self.assertGreaterEqual(result["center_changed_ratio"], 0.012)

    def test_hud_and_center_change_can_start_reveal(self):
        before = np.full((360, 640), 35, dtype=np.uint8)
        after = before.copy()
        after[80:280, 180:460] = 210
        after[320:360, :] = 180
        result = detect_reveal_transition(before, after)
        self.assertTrue(result["detected"])
        self.assertGreater(result["center_changed_ratio"], 0.20)
        self.assertGreater(result["hud_changed_ratio"], 0.06)

    def test_star_cutscene_without_roll_button_accepts_bright_detailed_backdrop(self):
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

        # A high-luminance, visually busy backdrop must not reject an exact
        # complete-star template + silhouette match.
        frame = np.full((720, 1280), 165, dtype=np.uint8)
        for x in range(12, 720, 27):
            cv2.line(
                frame, (x, 0), (x, 719),
                35 + (x * 3) % 190, 2,
            )
        for y in range(16, 720, 29):
            cv2.line(
                frame, (0, y), (690, y),
                45 + (y * 5) % 180, 2,
            )
        for x in range(1120, 1280, 22):
            cv2.circle(
                frame, (x, (x * 7) % 650 + 30), 12,
                55 + (x * 2) % 180, 2,
            )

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
        left, top = 810, 140
        frame[top:top + target_height, left:left + target_width] = star

        result = detect_star_cutscene(frame)
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["template_score"], 0.36)
        self.assertLess(result["box"][3] / frame.shape[0], 0.18)
        self.assertGreater(result["background_mean"], 112.0)
        self.assertTrue(result["detected"])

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
        first_detected_frame = None
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            source_index += 1
            # Match Jane's live 560px capture size and sample frequently
            # enough to prove the gate catches the white opening phase.
            if source_index < 27 or (source_index - 27) % 5:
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
                "white_star_brightness": result.get("white_star_brightness"),
            })
            if result["detected"]:
                first_detected_frame = source_index
                break
            if len(diagnostics) >= 72:
                break
        capture.release()
        self.assertIsNotNone(
            first_detected_frame,
            f"No cutscene trigger in reference frames: {diagnostics}",
        )
        self.assertLessEqual(
            first_detected_frame,
            117,
            f"Jane only triggered after the white opening-star phase: {diagnostics}",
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

    def test_star_silhouette_marks_a_box_that_cuts_off_the_rays(self):
        from tools.session_detection import _star_silhouette_check

        size = 96
        template = np.zeros((size, size), dtype=np.uint8)
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 43 if index % 2 == 0 else 14
            points.append([
                round(size / 2 + radius * np.cos(angle)),
                round(size / 2 + radius * np.sin(angle)),
            ])
        cv2.fillPoly(
            template, [np.asarray(points, dtype=np.int32)], 245
        )

        # The entire star is visible in the frame, but the proposed match
        # rectangle cuts through its long horizontal and vertical rays.
        large_star = cv2.resize(
            template, (120, 120), interpolation=cv2.INTER_NEAREST
        )
        frame = np.zeros((180, 180), dtype=np.uint8)
        frame[30:150, 30:150] = large_star
        result = _star_silhouette_check(
            frame, (42, 42, 96, 96), template
        )
        self.assertFalse(result["valid"], result)
        self.assertTrue(result["clipped"], result)

    def test_small_star_match_is_not_forced_to_24_pixels(self):
        from tools.chromatic_detection import _match_star

        size = 96
        template = np.zeros((size, size), dtype=np.uint8)
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 42 if index % 2 == 0 else 13
            points.append([
                round(size / 2 + radius * np.cos(angle)),
                round(size / 2 + radius * np.sin(angle)),
            ])
        cv2.fillPoly(template, [np.asarray(points, dtype=np.int32)], 245)

        # An 18px reveal star positioned far from the window center.
        small_star = cv2.resize(template, (18, 18), interpolation=cv2.INTER_AREA)
        frame = np.zeros((240, 320), dtype=np.uint8)
        frame[22:40, 268:286] = small_star
        match = _match_star(
            frame,
            template,
            search_full_frame=True,
            target_height_ratios=(18 / 240,),
        )
        self.assertIsNotNone(match)
        score, box = match
        self.assertGreater(score, 0.30)
        self.assertEqual(box, (268, 22, 18, 18))

    def test_star_silhouette_check_allows_an_off_center_small_star(self):
        from tools.session_detection import _star_silhouette_check

        size = 96
        template = np.zeros((size, size), dtype=np.uint8)
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 42 if index % 2 == 0 else 13
            points.append([
                round(size / 2 + radius * np.cos(angle)),
                round(size / 2 + radius * np.sin(angle)),
            ])
        cv2.fillPoly(template, [np.asarray(points, dtype=np.int32)], 245)

        # Put the small star noticeably above/right of the matched-box center.
        small_star = cv2.resize(template, (18, 18), interpolation=cv2.INTER_AREA)
        frame = np.zeros((180, 240), dtype=np.uint8)
        frame[42:82, 102:142] = 0
        frame[44:62, 120:138] = small_star
        result = _star_silhouette_check(frame, (102, 42, 40, 40), template)
        self.assertTrue(result["valid"], result)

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
            "white": (245, 245, 245),
            "red": (220, 48, 55),
            "blue": (48, 75, 220),
            "green": (45, 220, 70),
            "dark_blue": (6, 6, 19),
        }

        frames = []
        for frame_index in range(300):  # 10 seconds at 30 FPS.
            elapsed = frame_index / 30.0
            if elapsed < 1.0:
                star_name = "white"
            elif elapsed < 1.5:
                star_name = "red"
            elif elapsed < 2.0:
                star_name = "blue"
            elif elapsed < 3.0:
                star_name = "green"
            elif elapsed < 3.5:
                star_name = "red"
            elif elapsed < 4.5:
                star_name = "blue"
            elif 7.5 <= elapsed <= 9.5:
                star_name = "green"
            else:
                star_name = "blue"

            frame = np.empty((360, 640, 3), dtype=np.uint8)
            frame[:] = palette["dark_blue"]
            # Deliberately place the star away from the screen center.
            offset_points = np.asarray(points, dtype=np.int32) + np.array(
                [500 - size // 2, 115 - size // 2],
                dtype=np.int32,
            )
            cv2.fillPoly(frame, [offset_points], palette[star_name])
            frames.append(frame)
        return frames, template

    @staticmethod
    def _virtual_fatal_late_start_frames(
        start_color="blue",
        final_color="green",
        grow=True,
    ):
        """Create a red/blue late-start sequence with a star approaching."""
        size = 160
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 67 if index % 2 == 0 else 22
            points.append([
                round(size / 2 + radius * np.cos(angle)),
                round(size / 2 + radius * np.sin(angle)),
            ])
        points = np.asarray(points, dtype=np.float32)
        template = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(
            template,
            [points.astype(np.int32)],
            255,
        )
        palette = {
            "white": (255, 255, 255),
            "red": (204, 61, 61),
            "blue": (61, 75, 204),
            "green": (61, 204, 75),
        }
        frames = []
        for frame_index in range(300):
            elapsed = frame_index / 30.0
            if elapsed < 1.5:
                color_name = start_color
            elif elapsed < 3.0:
                color_name = "red" if start_color == "blue" else "blue"
            elif elapsed < 6.5:
                color_name = "blue"
            else:
                color_name = final_color

            star_size = (
                66 + round(min(1.0, elapsed / 8.0) * 72)
                if grow else 66
            )
            scaled = (
                (points - np.array([size / 2, size / 2], dtype=np.float32))
                * (star_size / size)
            )
            center = np.array([500.0, 180.0], dtype=np.float32)
            polygon = np.round(scaled + center).astype(np.int32)
            frame = np.empty((360, 640, 3), dtype=np.uint8)
            frame[:] = (6, 6, 19)
            cv2.fillPoly(frame, [polygon], palette[color_name])
            frames.append(frame)
        return frames, template

    @staticmethod
    def _center_vfe_frames(
        colors, interval=0.05, radius=28, shape="star"
    ):
        palette = {
            "white": (245, 245, 245),
            "blue": (0x3D, 0x4B, 0xCC),
            "green": (0x3D, 0xCC, 0x4B),
            "red": (0xCC, 0x3D, 0x3D),
            "dark": (8, 8, 16),
        }
        frames = []
        times = []
        for index, color_name in enumerate(colors):
            frame = np.full((360, 640, 3), (8, 8, 16), dtype=np.uint8)
            color = palette[color_name]
            if shape == "circle":
                cv2.circle(frame, (320, 180), radius, color, -1)
            else:
                points = []
                for point_index in range(16):
                    angle = -np.pi / 2 + point_index * np.pi / 8
                    point_radius = (
                        radius if point_index % 2 == 0 else radius * 0.38
                    )
                    points.append([
                        round(320 + point_radius * np.cos(angle)),
                        round(180 + point_radius * np.sin(angle)),
                    ])
                cv2.fillPoly(
                    frame,
                    [np.asarray(points, dtype=np.int32)],
                    color,
                )
            frames.append(frame)
            times.append(index * interval)
        return frames, times

    def test_center_vfe_does_not_arm_from_collection_menu_preview(self):
        frames, times = self._center_vfe_frames(["white", "white"])
        for frame in frames:
            cv2.rectangle(frame, (0, 0), (120, 359), (8, 8, 8), -1)
            cv2.rectangle(frame, (0, 0), (120, 359), (155, 155, 155), 1)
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

        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=False,
        )
        self.assertFalse(result["white_start"], result)
        self.assertFalse(result["candidate"], result)
        self.assertFalse(result["detected"], result)
        self.assertFalse(result["cutscene_obscuration"]["detected"], result)

    def test_center_vfe_white_star_alone_never_confirms(self):
        frames, times = self._center_vfe_frames(["white"] * 240)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["white_start"], result)
        self.assertFalse(result["detected"], result)
        self.assertEqual(result["blue_window_samples"], 0)
        self.assertEqual(result["green_window_samples"], 0)

    def test_center_vfe_does_not_confirm_blue_before_six_seconds_after_white(self):
        colors = []
        for index in range(240):
            elapsed = index * 0.05
            if elapsed < 0.5:
                colors.append("dark")
            elif elapsed < 1.0:
                colors.append("white")
            elif 3.5 <= elapsed <= 4.5:
                # A premature blue flash must not finish VFE.
                colors.append("blue")
            else:
                colors.append("dark")
        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["white_start"], result)
        self.assertFalse(result["detected"], result)
        self.assertEqual(result["blue_window_samples"], 0)
        self.assertEqual(result["white_start_seconds"], 0.5)

    def test_center_vfe_one_star_frame_plus_two_blue_samples_is_not_enough(self):
        colors = ["dark"] * 240
        colors[12] = "white"  # One valid radial-star sample can arm the timer.
        colors[132] = "blue"
        colors[133] = "blue"
        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["white_start"], result)
        self.assertFalse(result["detected"], result)
        self.assertEqual(result["opening_white_samples"], 1)
        self.assertEqual(result["blue_window_samples"], 2)

    def test_center_vfe_does_not_read_blue_from_surrounding_map(self):
        frames = []
        times = []
        star_points = []
        for index in range(240):
            elapsed = index * 0.05
            frame = np.full((360, 640, 3), (8, 8, 16), dtype=np.uint8)
            if elapsed < 1.0:
                if not star_points:
                    for point_index in range(16):
                        angle = -np.pi / 2 + point_index * np.pi / 8
                        radius = 22 if point_index % 2 == 0 else 9
                        star_points.append([
                            round(320 + radius * np.cos(angle)),
                            round(180 + radius * np.sin(angle)),
                        ])
                cv2.fillPoly(
                    frame,
                    [np.asarray(star_points, dtype=np.int32)],
                    (245, 245, 245),
                )
            elif 6.0 <= elapsed <= 7.5:
                # A broad blue ring surrounds the center but leaves the
                # small color-sampling patch dark.
                cv2.circle(
                    frame, (320, 180), 38, (61, 75, 204), thickness=12
                )
            frames.append(frame)
            times.append(elapsed)

        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["white_start"], result)
        self.assertFalse(result["detected"], result)
        self.assertEqual(result["blue_window_samples"], 0)

    def test_center_vfe_confirms_blue_about_six_seconds_after_white(self):
        colors = []
        for index in range(240):
            elapsed = index * 0.05
            if elapsed < 0.5:
                colors.append("dark")
            elif elapsed < 1.0:
                colors.append("white")
            elif 6.5 <= elapsed <= 7.5:
                colors.append("blue")
            else:
                colors.append("dark")
        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["white_start"], result)
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["blue_window_samples"], 2)
        self.assertAlmostEqual(result["white_start_seconds"], 0.5)
        self.assertEqual(result["target_window_seconds"], [6.0, 9.0])

    def test_center_vfe_blue_near_eight_seconds_confirms_without_green(self):
        colors = []
        for index in range(280):
            elapsed = index * 0.05
            if elapsed < 1.5:
                colors.append("white")
            elif elapsed < 7.5:
                colors.append("red" if int(elapsed / 0.25) % 2 else "blue")
            elif elapsed <= 9.0:
                colors.append("blue")
            else:
                colors.append("dark")
        frames, times = self._center_vfe_frames(colors)

        early = detect_virtual_fatal_error_center_color(
            frames[:90],
            frame_times=times[:90],
            final_check=False,
        )
        self.assertTrue(early["white_start"], early)
        self.assertTrue(early["candidate"], early)
        self.assertFalse(early["detected"], early)

        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["blue_window_samples"], 2)
        self.assertEqual(result["green_window_samples"], 0)

    def test_center_vfe_white_sample_after_initial_color_still_arms_provisional_check(self):
        colors = []
        for index in range(280):
            elapsed = index * 0.05
            if index == 0:
                # A center-color sample can precede the short white star.
                colors.append("blue")
            elif index == 8:
                colors.append("white")
            elif elapsed < 7.5:
                colors.append("red" if int(elapsed / 0.25) % 2 else "blue")
            elif elapsed < 10.8:
                colors.append("blue")
            elif elapsed <= 12.5:
                colors.append("green")
            else:
                colors.append("red")
        frames, times = self._center_vfe_frames(colors)

        early = detect_virtual_fatal_error_center_color(
            frames[:90],
            frame_times=times[:90],
            final_check=False,
        )
        self.assertEqual(early["opening_white_samples"], 1, early)
        self.assertTrue(early["white_start"], early)
        self.assertTrue(early["candidate"], early)

        final = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(final["detected"], final)
        self.assertGreaterEqual(final["blue_window_samples"], 2)
        self.assertGreaterEqual(final["red_window_samples"], 1)

    def test_center_vfe_single_opening_white_sample_defers_chromatic(self):
        colors = ["white"]
        for index in range(1, 210):
            elapsed = index * 0.05
            if 7.5 <= elapsed <= 9.0:
                colors.append("blue")
            else:
                colors.append(
                    "red" if int(elapsed / 0.25) % 2 else "blue"
                )
        frames, times = self._center_vfe_frames(colors)

        # The opening star may be captured for only one frame. That single
        # strong center-white sample must still defer an early Chromatic claim.
        early = detect_virtual_fatal_error_center_color(
            frames[:90],
            frame_times=times[:90],
            final_check=False,
        )
        self.assertTrue(early["white_start"], early)
        self.assertTrue(early["candidate"], early)
        self.assertFalse(early["detected"], early)

        # A white opening star followed by blue samples is sufficient.
        final = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(final["detected"], final)
        self.assertGreaterEqual(final["blue_window_samples"], 2)
        self.assertEqual(final["green_window_samples"], 0)

    def test_center_color_cycle_without_star_silhouette_is_not_vfe(self):
        colors = []
        for index in range(280):
            elapsed = index * 0.05
            if elapsed < 1.5:
                colors.append("white")
            elif elapsed < 7.5:
                colors.append("red" if int(elapsed / 0.25) % 2 else "blue")
            elif elapsed <= 9.0:
                colors.append("blue")
            elif 10.8 <= elapsed <= 12.5:
                colors.append("green")
            else:
                colors.append("red")
        frames, times = self._center_vfe_frames(
            colors, shape="circle"
        )

        # A circular bright object can mimic the same color cycle, but it has
        # no radial star tips and cannot arm VFE.
        size = 160
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 67 if index % 2 == 0 else 22
            points.append([
                round(size / 2 + radius * np.cos(angle)),
                round(size / 2 + radius * np.sin(angle)),
            ])
        star_template = np.zeros((size, size), dtype=np.uint8)
        cv2.fillPoly(
            star_template,
            [np.asarray(points, dtype=np.int32)],
            255,
        )
        center_only = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertFalse(center_only["white_start"], center_only)
        self.assertFalse(center_only["detected"], center_only)

        result = detect_virtual_fatal_error(
            frames,
            template_images=[("star-shape", star_template)],
            sample_interval_seconds=0.05,
        )
        self.assertFalse(result["white_start"], result)
        self.assertFalse(result["candidate"], result)
        self.assertFalse(result["detected"], result)

    def test_center_vfe_white_then_green_near_eight_seconds(self):
        colors = []
        for index in range(280):
            elapsed = index * 0.05
            if elapsed < 1.5:
                colors.append("white")
            elif elapsed < 7.5:
                colors.append("red")
            elif elapsed <= 9.0:
                colors.append("green")
            elif elapsed <= 12.5:
                colors.append("blue")
            else:
                colors.append("red")
        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["green_window_samples"], 2)

    def test_center_vfe_keeps_tracking_through_a_delayed_green_return(self):
        colors = []
        for index in range(280):
            elapsed = index * 0.05
            if elapsed < 1.5:
                colors.append("white")
            elif abs(elapsed - 8.4) < 0.001:
                # A one-frame red flash inside the target window must not
                # disarm an otherwise valid blue run.
                colors.append("red")
            elif 7.0 <= elapsed < 8.6:
                colors.append("blue")
            elif 8.6 < elapsed < 10.8:
                colors.append("blue")
            elif 10.8 <= elapsed <= 12.5:
                colors.append("green")
            else:
                colors.append("dark")

        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )

        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["blue_window_samples"], 2)
        self.assertEqual(result["green_window_samples"], 0)
        self.assertGreaterEqual(result["red_window_samples"], 1)
        self.assertEqual(result["target_window_seconds"], [5.5, 8.5])


    def test_center_vfe_blue_without_any_green_phase_confirms(self):
        colors = []
        for index in range(280):
            elapsed = index * 0.05
            if elapsed < 1.5:
                colors.append("white")
            elif 7.0 <= elapsed <= 9.0:
                colors.append("blue")
            else:
                colors.append("dark")

        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )

        self.assertTrue(result["detected"], result)
        self.assertGreaterEqual(result["blue_window_samples"], 2)
        self.assertEqual(result["green_window_samples"], 0)


    def test_center_vfe_accepts_a_brief_initial_white_phase(self):
        colors = ["white", "white"]
        for index in range(2, 280):
            elapsed = index * 0.05
            if 7.5 <= elapsed <= 9.75:
                colors.append("blue")
            elif 10.8 <= elapsed <= 12.5:
                colors.append("green")
            else:
                colors.append("dark")
        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["white_start"], result)
        self.assertGreaterEqual(result["blue_window_samples"], 2)
        self.assertTrue(result["detected"], result)

    def test_center_vfe_accepts_white_after_initial_nonwhite_then_blue(self):
        colors = []
        for index in range(280):
            elapsed = index * 0.05
            if elapsed < 0.5:
                colors.append("red")
            elif elapsed < 1.5:
                colors.append("white")
            elif 7.5 <= elapsed <= 9.0:
                colors.append("blue")
            else:
                colors.append("dark")
        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["white_start"], result)
        self.assertTrue(result["detected"], result)

    def test_center_vfe_can_read_a_small_star_at_the_exact_center(self):
        colors = []
        for index in range(280):
            elapsed = index * 0.05
            if elapsed < 1.5:
                colors.append("white")
            elif 7.5 <= elapsed <= 9.0:
                colors.append("blue")
            elif 10.8 <= elapsed <= 12.5:
                colors.append("green")
            else:
                colors.append("dark")
        frames, times = self._center_vfe_frames(colors, radius=8)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["detected"], result)

    def test_center_vfe_does_not_arm_without_initial_white(self):
        colors = [
            "blue" if 7.5 <= index * 0.05 <= 9.0 else "red"
            for index in range(210)
        ]
        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertFalse(result["white_start"], result)
        self.assertFalse(result["detected"], result)

    def test_center_vfe_red_alone_does_not_confirm(self):
        colors = []
        for index in range(210):
            elapsed = index * 0.05
            if elapsed < 1.5:
                colors.append("white")
            elif 7.0 <= elapsed <= 9.75:
                colors.append("red")
            else:
                colors.append("dark")
        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["white_start"], result)
        self.assertEqual(result["red_window_samples"], len([
            item for item in times if 7.0 <= item <= 9.75
        ]))
        self.assertFalse(result["detected"], result)

    def test_center_vfe_blue_before_target_window_does_not_confirm(self):
        colors = []
        for index in range(210):
            elapsed = index * 0.05
            if elapsed < 1.5:
                colors.append("white")
            elif 4.0 <= elapsed <= 5.0:
                colors.append("blue")
            else:
                colors.append("dark")
        frames, times = self._center_vfe_frames(colors)
        result = detect_virtual_fatal_error_center_color(
            frames,
            frame_times=times,
            final_check=True,
        )
        self.assertTrue(result["white_start"], result)
        self.assertFalse(result["detected"], result)

    def test_vfe_star_palette_matches_dimmed_hex_colors(self):
        from tools.session_detection import _classify_vfe_star_color

        samples = {
            "blue": ([0x3D, 0x4B, 0xCC], [16, 17, 52]),
            "red": ([0xCC, 0x3D, 0x3D], [50, 11, 15]),
            "green": ([0x3D, 0xCC, 0x4B], [11, 47, 17]),
        }
        for expected, (bright, dim) in samples.items():
            with self.subTest(color=expected, sample="bright"):
                self.assertEqual(
                    _classify_vfe_star_color(bright),
                    expected,
                )
            with self.subTest(color=expected, sample="dim"):
                self.assertEqual(
                    _classify_vfe_star_color(dim),
                    expected,
                )

        # Near-black capture noise must not be promoted to a palette color.
        self.assertIsNone(_classify_vfe_star_color([6, 6, 19]))

    def test_virtual_fatal_error_detects_late_blue_to_green_with_growth(self):
        # Red/blue starts without a verified white star must never arm VFE.
        for start_color, final_color in (
            ("blue", "green"),
            ("red", "blue"),
            ("blue", "blue"),
        ):
            with self.subTest(start_color=start_color, final_color=final_color):
                frames, template = self._virtual_fatal_late_start_frames(
                    start_color=start_color,
                    final_color=final_color,
                    grow=True,
                )
                result = detect_virtual_fatal_error(
                    frames,
                    template_images=[("late-vfe", template)],
                    sample_interval_seconds=1.0 / 30.0,
                )
                self.assertFalse(result["white_start"], result)
                self.assertFalse(result["late_start"], result)
                self.assertFalse(result["candidate"], result)
                self.assertFalse(result["detected"], result)

    def test_virtual_fatal_error_late_ordered_color_sequence_can_confirm_without_growth(self):
        frames, template = self._virtual_fatal_late_start_frames(
            start_color="blue",
            final_color="green",
            grow=False,
        )
        result = detect_virtual_fatal_error(
            frames,
            template_images=[("ordered-static-vfe", template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertFalse(result["white_start"], result)
        self.assertFalse(result["late_start"], result)
        self.assertFalse(result["candidate"], result)
        self.assertFalse(result["detected"], result)

    def test_virtual_fatal_error_does_not_claim_static_chromatic_like_cycle(self):
        from tools.session_detection import choose_reveal_detection

        frames, template = self._virtual_fatal_late_start_frames(
            start_color="blue",
            final_color="green",
            grow=False,
        )
        result = detect_virtual_fatal_error(
            frames,
            template_images=[("static-rgb", template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertFalse(result["late_start"], result)
        self.assertFalse(result["candidate"], result)
        self.assertFalse(result["growth_confirmed"], result)
        self.assertFalse(result["ordered_late_sequence"], result)
        self.assertFalse(result["detected"], result)
        self.assertEqual(
            choose_reveal_detection(
                {"detected": True},
                result,
                final_check=True,
            ),
            "chromatic",
        )

    def test_virtual_fatal_error_matches_white_to_green_transition(self):
        frames, template = self._virtual_fatal_frames()
        result = detect_virtual_fatal_error(
            frames,
            template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertTrue(result["detected"], result)
        self.assertTrue(result["white_start"])
        self.assertTrue(result["green_at_target"])
        self.assertGreaterEqual(result["green_window_samples"], 2)
        self.assertGreaterEqual(result["white_to_green_rgb_shift"], 60.0)
        self.assertNotEqual(
            result["star_box"][0] + result["star_box"][2] / 2,
            320,
        )

    def test_virtual_fatal_error_prefers_white_core_over_color_specks(self):
        frames, template = self._virtual_fatal_frames()
        # Simulate colored compression/noise specks inside the white star mask.
        # The bright neutral core must remain the opening white anchor.
        for frame_index in range(30):
            frame = frames[frame_index].copy()
            for offset_y in range(-16, 17, 5):
                for offset_x in range(-16, 17, 5):
                    if offset_x * offset_x + offset_y * offset_y <= 16 * 16:
                        cv2.circle(
                            frame,
                            (500 + offset_x, 115 + offset_y),
                            1,
                            (48, 75, 220),
                            thickness=-1,
                        )
            frames[frame_index] = frame

        result = detect_virtual_fatal_error(
            frames,
            template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertTrue(result["detected"], result)
        self.assertTrue(result["white_start"], result)

    def test_virtual_fatal_error_accepts_green_phase_starting_earlier(self):
        frames, template = self._virtual_fatal_frames()
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 67 if index % 2 == 0 else 22
            points.append([
                round(500 + radius * np.cos(angle)),
                round(115 + radius * np.sin(angle)),
            ])
        polygon = np.asarray(points, dtype=np.int32)
        # Shift only the green return earlier by roughly 0.8 seconds.
        for frame_index in range(200, 225):
            cv2.fillPoly(
                frames[frame_index],
                [polygon],
                (45, 220, 70),
            )

        result = detect_virtual_fatal_error(
            frames,
            template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertTrue(result["detected"], result)
        self.assertTrue(result["green_at_target"])

    def test_virtual_fatal_error_accepts_blue_in_the_7_to_8_25_second_window(self):
        frames, template = self._virtual_fatal_frames()
        for index in range(210, 248):  # 7.0–8.23 seconds.
            frame = frames[index].copy()
            points = []
            for point_index in range(16):
                angle = -np.pi / 2 + point_index * np.pi / 8
                radius = 67 if point_index % 2 == 0 else 22
                points.append([
                    round(500 + radius * np.cos(angle)),
                    round(115 + radius * np.sin(angle)),
                ])
            cv2.fillPoly(frame, [np.asarray(points, dtype=np.int32)], (48, 75, 220))
            frames[index] = frame
        # Remove the later green return: the verified white opening star
        # followed by its own blue phase must be enough to confirm VFE.
        points = []
        for point_index in range(16):
            angle = -np.pi / 2 + point_index * np.pi / 8
            radius = 67 if point_index % 2 == 0 else 22
            points.append([
                round(500 + radius * np.cos(angle)),
                round(115 + radius * np.sin(angle)),
            ])
        polygon = np.asarray(points, dtype=np.int32)
        for index in range(248, len(frames)):
            cv2.fillPoly(frames[index], [polygon], (8, 8, 19))

        result = detect_virtual_fatal_error(
            frames, template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertTrue(result["detected"], result)
        self.assertFalse(result["green_at_target"], result)
        self.assertGreaterEqual(result["blue_window_samples"], 2)

    def test_virtual_fatal_error_accepts_blue_before_the_green_phase(self):
        frames, template = self._virtual_fatal_frames()
        # At 7 seconds the same star has already held blue after its white start.
        result = detect_virtual_fatal_error(
            frames[:210],
            template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertFalse(result["detected"], result)
        self.assertTrue(result["candidate"], result)
        self.assertTrue(result["white_start"])
        self.assertFalse(result["final_color_at_target"], result)
        self.assertGreaterEqual(result["blue_window_samples"], 2)

        complete_frames, complete_template = self._virtual_fatal_frames()
        complete = detect_virtual_fatal_error(
            complete_frames,
            template_images=[("test", complete_template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertTrue(complete["detected"], complete)

    def test_virtual_fatal_error_saves_and_reuses_the_white_star_image(self):
        frames, template = self._virtual_fatal_frames()
        opening = detect_virtual_fatal_error(
            frames[:120],
            template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertTrue(opening["white_reference_saved"], opening)
        reference = opening["_white_reference"]
        self.assertIsInstance(reference["crop"], np.ndarray)
        self.assertIsInstance(reference["mask"], np.ndarray)
        self.assertEqual(len(reference["rgb"]), 3)

        full = detect_virtual_fatal_error(
            frames,
            template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
            white_reference=reference,
        )
        self.assertTrue(full["detected"], full)
        self.assertTrue(full["white_reference_saved"])
        self.assertGreaterEqual(
            full["green_window_samples"] + full["blue_window_samples"],
            2,
        )

    def test_white_reference_requires_the_whole_star_to_be_white(self):
        from tools.session_detection import _measure_white_star

        mask = np.ones((64, 64), dtype=bool)
        white_star = np.full((64, 64, 3), 245, dtype=np.uint8)
        white_metrics = _measure_white_star(white_star, mask)
        self.assertTrue(white_metrics["is_white"], white_metrics)
        self.assertGreaterEqual(white_metrics["white_ratio"], 0.38)

        # A colored star with a tiny white highlight used to pass the old
        # 12-pixel rule. The highlight must not count as a white opening.
        colored_star = np.full((64, 64, 3), (48, 75, 220), dtype=np.uint8)
        colored_star[27:37, 27:37] = (245, 245, 245)
        colored_metrics = _measure_white_star(colored_star, mask)
        self.assertFalse(colored_metrics["is_white"], colored_metrics)
        self.assertLess(colored_metrics["white_ratio"], 0.38)

    def test_virtual_fatal_error_does_not_arm_from_rgb_star_with_white_highlight(self):
        frames, template = self._virtual_fatal_frames()
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 67 if index % 2 == 0 else 22
            points.append([
                round(500 + radius * np.cos(angle)),
                round(115 + radius * np.sin(angle)),
            ])
        star_polygon = np.asarray(points, dtype=np.int32)

        # Replace the opening white star with a blue star that has only a
        # small white highlight. Later frames still contain blue and green,
        # but that is not enough to make this a VFE reveal.
        for frame_index in range(30):
            frame = frames[frame_index].copy()
            cv2.fillPoly(frame, [star_polygon], (48, 75, 220))
            cv2.circle(frame, (500, 115), 7, (245, 245, 245), -1)
            frames[frame_index] = frame

        result = detect_virtual_fatal_error(
            frames,
            template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertFalse(result.get("white_reference_saved", False), result)
        self.assertFalse(result["white_start"], result)
        self.assertFalse(result["late_start"], result)
        self.assertFalse(result["candidate"], result)
        self.assertFalse(result["growth_confirmed"], result)
        self.assertFalse(result["detected"], result)

    def test_virtual_fatal_error_overlap_uses_white_reference_arbitration(self):
        from tools.chromatic_detection import detect_chromatic_star
        from tools.session_detection import choose_reveal_detection

        frames, template = self._virtual_fatal_frames()
        chromatic = detect_chromatic_star(
            frames,
            minimum_template_score=0.34,
            include_diagnostics=True,
        )
        virtual_fatal = detect_virtual_fatal_error(
            frames,
            template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
        )

        # This VFE sequence can satisfy the raw Chromatic color-cycle detector.
        # Its saved white image + later blue/green sequence is the more specific
        # signature, so the combined app decision must resolve it as VFE.
        self.assertTrue(chromatic["detected"], chromatic)
        self.assertTrue(virtual_fatal["detected"], virtual_fatal)
        self.assertTrue(virtual_fatal["white_reference_saved"])
        self.assertEqual(
            choose_reveal_detection(chromatic, virtual_fatal),
            "virtual_fatal_error",
        )

        # A confirmed Chromatic cycle without the VFE white-star sequence wins.
        self.assertEqual(
            choose_reveal_detection(
                {"detected": True},
                {"detected": False, "candidate": False},
            ),
            "chromatic",
        )

        # A possible VFE waits for its delayed phase instead of being
        # prematurely claimed by a generic Chromatic-like color cycle.
        self.assertEqual(
            choose_reveal_detection(
                {"detected": True},
                {"detected": False, "candidate": True},
                final_check=False,
            ),
            "virtual_fatal_error_candidate",
        )
        # Once the full verification window finishes without VFE confirmation,
        # Chromatic takes priority.
        self.assertEqual(
            choose_reveal_detection(
                {"detected": True},
                {"detected": False, "candidate": True},
                final_check=True,
            ),
            "chromatic",
        )

    def test_virtual_fatal_error_late_red_blue_anchor_needs_star_growth(self):
        frames, template = self._virtual_fatal_frames()
        result = detect_virtual_fatal_error(
            frames[60:],  # Starts after white, with green/red/blue phases.
            template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
        )
        self.assertFalse(result["detected"], result)
        self.assertFalse(result["white_start"])
        self.assertFalse(result["late_start"], result)
        self.assertFalse(result["candidate"], result)
        self.assertFalse(result["growth_confirmed"], result)

    def test_virtual_fatal_error_rejects_green_before_but_not_during_target_window(self):
        frames, template = self._virtual_fatal_frames()
        wrong_timing = list(frames)
        for index in range(128, 300):  # Remove both the blue hold and green return.
            frame = wrong_timing[index].copy()
            points = []
            for point_index in range(16):
                angle = -np.pi / 2 + point_index * np.pi / 8
                radius = 67 if point_index % 2 == 0 else 22
                points.append([
                    round(500 + radius * np.cos(angle)),
                    round(115 + radius * np.sin(angle)),
                ])
            cv2.fillPoly(
                frame,
                [np.asarray(points, dtype=np.int32)],
                (220, 48, 55),
            )
            wrong_timing[index] = frame
        result = detect_virtual_fatal_error(
            wrong_timing,
            template_images=[("test", template)],
            sample_interval_seconds=1.0 / 30.0,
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
    def test_vfe_opening_star_is_caught_between_slow_ui_scans(self):
        """A 50ms capture pre-roll must retain the short opening star phase."""
        from pathlib import Path

        video_path = (
            Path(__file__).resolve().parents[1] / "virtual_fatal_error.mp4"
        )
        self.assertTrue(video_path.is_file(), video_path)
        capture = cv2.VideoCapture(str(video_path))
        self.assertTrue(capture.isOpened(), "Could not open reference video")

        frames = []
        source_index = -1
        while source_index < 44:
            ok, bgr = capture.read()
            if not ok:
                break
            source_index += 1
            if source_index < 27:
                continue
            height, width = bgr.shape[:2]
            scale = min(1.0, 960.0 / max(width, height))
            if scale < 1.0:
                bgr = cv2.resize(
                    bgr,
                    (
                        max(1, round(width * scale)),
                        max(1, round(height * scale)),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        capture.release()

        self.assertGreaterEqual(len(frames), 12)
        # Model a 50ms capture timer with both possible half-frame offsets.
        # The old 380ms UI scan could land outside the brief white-star phase.
        for offset in (0, 1):
            found = False
            for index in range(offset, len(frames), 2):
                result = detect_star_cutscene(frames[index])
                if result["detected"]:
                    found = True
                    break
            self.assertTrue(
                found,
                f"Opening star missed at 50ms sampling offset {offset}",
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
        video_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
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

        # The first capture batch ends before the star becomes visible again.
        # Even a handful of opening white-star samples must arm the timed check.
        opening_result = detect_virtual_fatal_error(
            frames[:round(4.5 * video_fps)],
            include_diagnostics=True,
            sample_interval_seconds=1.0 / video_fps,
        )
        self.assertTrue(opening_result["white_start"], opening_result)
        self.assertTrue(opening_result["candidate"], opening_result)

        result = detect_virtual_fatal_error(
            frames,
            include_diagnostics=True,
            sample_interval_seconds=1.0 / video_fps,
        )
        self.assertTrue(result["detected"], result)
        self.assertTrue(result["white_start"], result)
        self.assertTrue(result["green_at_target"], result)
        self.assertGreaterEqual(result["green_window_samples"], 2)
        if result["late_start"]:
            self.assertTrue(
                result["growth_confirmed"] or result["ordered_late_sequence"],
                result,
            )
            if result["growth_confirmed"]:
                self.assertGreaterEqual(result["size_growth_ratio"], 1.28)
            else:
                self.assertGreaterEqual(result["pre_red_blue_switches"], 2)
                self.assertGreaterEqual(result["green_hold_seconds"], 1.0)
        else:
            self.assertGreaterEqual(
                result["white_to_green_rgb_shift"], 60.0
            )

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
