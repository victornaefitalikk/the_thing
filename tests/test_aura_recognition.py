import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from aura_recognition import (
    AuraReferenceLibrary,
    _center_star_background_histograms,
    _context_tile_histograms,
    _context_tiles_similarity,
    _center_gradient_signature,
    _center_gradient_similarity,
    _center_crop_signatures,
    _center_crop_similarity,
    _hist_similarity,
    _hsv_histogram,
    _recognition_worker_count,
    _spatial_lab_signature,
    _spatial_lab_similarity,
    _spatial_gradient_similarity,
)


class AuraRecognitionPipelineTests(unittest.TestCase):
    def make_library(self):
        library = object.__new__(AuraReferenceLibrary)
        library.auras = [{
            "name": "Color-only false match",
            "references": [{
                "kind": "star crop",
                "center_color_samples": [[255, 20, 20]],
            }],
        }]
        library.reference_count = 1
        library._recognize_image_references = Mock(return_value=None)
        return library

    def test_center_crop_nearest_match_uses_star_region_not_outer_scene(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library_dir = root / "library"
            library_dir.mkdir()

            def make_reference(name, reverse_gradient, outside_color):
                image = np.full((450, 800, 3), outside_color, dtype=np.uint8)
                image[:] = (11, 15, 24)
                for x in range(320, 481):
                    amount = (x - 320) / 160.0
                    if reverse_gradient:
                        amount = 1.0 - amount
                    color = (
                        int(30 + 210 * amount),
                        int(28 + 20 * amount),
                        int(235 - 205 * amount),
                    )
                    image[145:306, x] = color
                image[:35, :] = outside_color
                image[-35:, :] = outside_color
                image[:, :35] = outside_color
                image[:, -35:] = outside_color
                return image

            references = [
                ("Aura Gradient A", make_reference(
                    "Aura Gradient A", False, (170, 20, 20)
                )),
                ("Aura Gradient B", make_reference(
                    "Aura Gradient B", True, (20, 20, 170)
                )),
            ]
            entries = []
            for name, image in references:
                filename = name.replace(" ", "_") + ".png"
                self.assertTrue(cv2.imwrite(
                    str(library_dir / filename),
                    cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                ))
                entries.append({
                    "name": name,
                    "slug": name.lower().replace(" ", "-"),
                    "tier": "10M",
                    "images": [{
                        "file": filename,
                        "kind": "cutscene full-frame context",
                    }],
                })

            (library_dir / "catalog.json").write_text(
                json.dumps({
                    "schema_version": 7,
                    "local_only": True,
                    "aura_count": len(entries),
                    "image_count": len(entries),
                    "auras": entries,
                }),
                encoding="utf-8",
            )
            target = references[1][1].copy()
            # Change the outer cutscene while leaving every centered crop
            # unchanged. The result must follow the center gradient alone.
            target[:35, :] = (235, 190, 30)
            target[-35:, :] = (235, 190, 30)
            target[:, :35] = (235, 190, 30)
            target[:, -35:] = (235, 190, 30)
            library = AuraReferenceLibrary(library_dir)
            result = library.recognize([target.copy() for _ in range(6)])

        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Aura Gradient B")
        self.assertEqual(result["verification_basis"], "center_crop_nearest")
        self.assertGreaterEqual(result["visual_score"], 0.85)

    def test_near_twin_center_references_are_left_unconfirmed(self):
        from unittest.mock import patch
        import aura_recognition

        library = object.__new__(AuraReferenceLibrary)
        library.auras = [
            {
                "name": "Gravitational",
                "references": [{
                    "center_crop_signatures": [{"reference": "gravitational"}],
                    "center_crop_same_scale": True,
                }],
            },
            {
                "name": "Hades",
                "references": [{
                    "center_crop_signatures": [{"reference": "hades"}],
                    "center_crop_same_scale": True,
                }],
            },
        ]
        library.last_diagnostics = {}
        frames = [
            np.full((48, 48, 3), index, dtype=np.uint8)
            for index in range(6)
        ]

        def similar(_query, reference, same_scale=False):
            identity = reference[0]["reference"]
            # The correct reference is slightly closer, but not by enough
            # to safely tell these visually similar auras apart.
            return 0.94 if identity == "gravitational" else 0.88

        with (
            patch.object(
                aura_recognition,
                "_center_crop_signatures",
                return_value=[{"reference": "query"}],
            ),
            patch.object(
                aura_recognition,
                "_center_crop_similarity",
                side_effect=similar,
            ),
        ):
            result = library._recognize_center_crops(frames)

        self.assertIsNone(result)
        self.assertIn("winner led the runner-up", library.last_diagnostics["reason"])
        self.assertLess(library.last_diagnostics["margin"], 0.10)

    def test_near_twin_center_references_are_left_unconfirmed(self):
        from unittest.mock import patch
        import aura_recognition

        library = object.__new__(AuraReferenceLibrary)
        library.auras = [
            {
                "name": "Gravitational",
                "references": [{
                    "center_crop_signatures": [{"reference": "gravitational"}],
                    "center_crop_same_scale": True,
                }],
            },
            {
                "name": "Hades",
                "references": [{
                    "center_crop_signatures": [{"reference": "hades"}],
                    "center_crop_same_scale": True,
                }],
            },
        ]
        library.last_diagnostics = {}
        frames = [
            np.full((48, 48, 3), index, dtype=np.uint8)
            for index in range(6)
        ]

        def similar(_query, reference, same_scale=False):
            identity = reference[0]["reference"]
            return 0.94 if identity == "gravitational" else 0.88

        with (
            patch.object(
                aura_recognition,
                "_center_crop_signatures",
                return_value=[{"reference": "query"}],
            ),
            patch.object(
                aura_recognition,
                "_center_crop_similarity",
                side_effect=similar,
            ),
        ):
            result = library._recognize_center_crops(frames)

        self.assertIsNone(result)
        self.assertIn(
            "winner led the runner-up",
            library.last_diagnostics["reason"],
        )
        self.assertLess(library.last_diagnostics["margin"], 0.10)

    def test_center_crop_similarity_distinguishes_star_vividness(self):
        def make_star(color):
            image = np.full((240, 240, 3), (9, 10, 16), dtype=np.uint8)
            points = []
            for index in range(16):
                angle = -np.pi / 2 + index * np.pi / 8
                radius = 48 if index % 2 == 0 else 17
                points.append([
                    round(120 + radius * np.cos(angle)),
                    round(120 + radius * np.sin(angle)),
                ])
            cv2.fillPoly(
                image, [np.asarray(points, dtype=np.int32)], color
            )
            return image

        vivid = _center_crop_signatures(make_star((255, 45, 185)))
        muted = _center_crop_signatures(make_star((185, 110, 155)))

        self.assertEqual(len(vivid), 1)
        self.assertEqual(len(muted), 1)
        self.assertGreater(
            _center_crop_similarity(vivid, vivid, same_scale=True), 0.99
        )
        self.assertLess(
            _center_crop_similarity(vivid, muted, same_scale=True), 0.92
        )
        self.assertIn("core_hsv", vivid[0])
        self.assertIn("core_coverage", vivid[0])

    def test_center_match_discards_gameplay_hud_frames_before_voting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library_dir = root / "library"
            library_dir.mkdir()

            def make_reference(reverse):
                image = np.full((450, 800, 3), (12, 14, 24), dtype=np.uint8)
                for x in range(300, 501):
                    amount = (x - 300) / 200.0
                    if reverse:
                        amount = 1.0 - amount
                    color = (
                        int(25 + 220 * amount),
                        int(30 + 18 * amount),
                        int(238 - 215 * amount),
                    )
                    image[125:326, x] = color
                return image

            entries = []
            for name, reverse in (
                ("Gradient Aura", False),
                ("Reverse Gradient Aura", True),
            ):
                filename = name.replace(" ", "_") + ".png"
                image = make_reference(reverse)
                self.assertTrue(cv2.imwrite(
                    str(library_dir / filename),
                    cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                ))
                entries.append({
                    "name": name,
                    "slug": name.lower().replace(" ", "-"),
                    "tier": "10M",
                    "images": [{
                        "file": filename,
                        "kind": "cutscene full-frame context",
                    }],
                })

            (library_dir / "catalog.json").write_text(
                json.dumps({
                    "schema_version": 7,
                    "local_only": True,
                    "aura_count": len(entries),
                    "image_count": len(entries),
                    "auras": entries,
                }),
                encoding="utf-8",
            )
            rng = np.random.default_rng(20261223)
            gameplay = [
                rng.integers(0, 255, (450, 800, 3), dtype=np.uint8)
                for _ in range(8)
            ]
            # Include obvious HUD-like bars and a center reticle in the
            # gameplay frames; these should not enter the aura vote.
            for frame in gameplay:
                cv2.rectangle(frame, (30, 20), (220, 45), (245, 245, 245), -1)
                cv2.line(frame, (395, 220), (405, 230), (255, 255, 255), 2)
                cv2.line(frame, (405, 220), (395, 230), (255, 255, 255), 2)

            reveal = make_reference(False)
            reveal_frames = [reveal.copy() for _ in range(4)]
            library = AuraReferenceLibrary(library_dir)
            result = library.recognize(gameplay + reveal_frames)

        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Gradient Aura")
        self.assertEqual(result["frames_considered"], 12)
        self.assertGreaterEqual(result["frames_dropped"], 8)
        self.assertGreaterEqual(result["visual_score"], 0.75)

    def test_center_crop_query_uses_only_one_scale(self):
        from aura_recognition import _center_crop_signatures

        frame = np.full((450, 800, 3), (20, 30, 40), dtype=np.uint8)
        signatures = _center_crop_signatures(frame)
        self.assertEqual(len(signatures), 1)
        self.assertEqual(signatures[0]["spatial_lab"].shape, (12, 12, 3))

    def test_color_similarity_alone_never_assigns_an_aura_name(self):
        library = self.make_library()
        frames = [
            np.full((160, 160, 3), (255, 20, 20), dtype=np.uint8)
            for _ in range(6)
        ]
        self.assertIsNone(library.recognize(frames))
        library._recognize_image_references.assert_called_once()

    def test_visual_matcher_is_used_and_frame_sampling_is_bounded(self):
        library = self.make_library()
        expected = {"name": "Verified Aura", "confidence": 0.91}
        library._recognize_image_references = Mock(return_value=expected)
        frames = [
            np.full((160, 160, 3), (30, index, 90), dtype=np.uint8)
            for index in range(40)
        ]
        result = library.recognize(frames)
        self.assertIs(result, expected)
        passed_frames = library._recognize_image_references.call_args.args[0]
        self.assertLessEqual(len(passed_frames), 8)
        self.assertEqual(result["recognition_basis"], "center_star_color")
        self.assertEqual(result["verification_basis"], "local_visual_references")
        self.assertEqual(result["captured_frames"], 40)


    def test_all_aura_entries_are_scored_even_when_their_coarse_rank_is_low(self):
        library = object.__new__(AuraReferenceLibrary)
        library.auras = [
            {
                "name": f"Aura {index}",
                "references": [{
                    "kind": "cutscene full-frame context",
                    "coarse": 1.0 - index * 0.001,
                }],
            }
            for index in range(24)
        ]
        library.reference_count = len(library.auras)
        signature = {
            "crops": [],
            "star_points": None,
            "star_hue": None,
            "center_hsv": None,
            "center_contrast": 0.0,
            "background_luma": 130.0,
            "background_saturation": 35.0,
        }
        library._frame_signature = lambda _frame: signature
        library._coarse_reference_score = (
            lambda _signature, reference: reference["coarse"]
        )
        scored_names = []

        def score_aura(_signature, aura):
            scored_names.append(aura["name"])
            return 0.92 if aura["name"] == "Aura 23" else 0.31

        library._score_aura = score_aura
        frames = [
            np.full((48, 48, 3), 120, dtype=np.uint8)
            for _ in range(4)
        ]
        result = library._recognize_image_references(frames)

        self.assertEqual(len(scored_names), 24 * 4)
        self.assertIn("Aura 23", scored_names)
        self.assertEqual(result["name"], "Aura 23")
        self.assertEqual(result["votes"], 4)

    def test_safe_upper_bound_stops_after_runner_up_is_proven(self):
        library = object.__new__(AuraReferenceLibrary)
        library.auras = [
            {
                "name": f"Aura {index}",
                "references": [{
                    "kind": "cutscene full-frame context",
                    "coarse": 0.95 if index == 0 else (
                        0.90 if index == 1 else 0.05
                    ),
                    "star_points": None,
                }],
            }
            for index in range(24)
        ]
        library.reference_count = len(library.auras)
        signature = {
            "crops": [],
            "star_points": None,
            "star_hue": None,
            "center_hsv": None,
            "center_contrast": 0.0,
            "background_luma": 130.0,
            "background_saturation": 35.0,
        }
        library._frame_signature = lambda _frame: signature
        library._coarse_reference_score = (
            lambda _signature, reference: reference["coarse"]
        )
        scored_names = []

        def score_aura(_signature, aura):
            scored_names.append(aura["name"])
            return 0.96 if aura["name"] == "Aura 0" else (
                0.85 if aura["name"] == "Aura 1" else 0.10
            )

        library._score_aura = score_aura
        frames = [
            np.full((48, 48, 3), 120, dtype=np.uint8)
            for _ in range(4)
        ]
        result = library._recognize_image_references(frames)

        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Aura 0")
        self.assertLess(len(scored_names), 24 * 4)


    def test_center_gradient_signature_detects_a_multihue_star(self):
        frame = np.full((240, 240, 3), (92, 92, 92), dtype=np.uint8)
        side = 72
        cx = cy = 120
        points = []
        for index in range(16):
            angle = -np.pi / 2 + index * np.pi / 8
            radius = 33 if index % 2 == 0 else 15
            points.append([
                round(cx + radius * np.cos(angle)),
                round(cy + radius * np.sin(angle)),
            ])
        mask = np.zeros((side, side), dtype=np.uint8)
        local_points = np.asarray([
            [p[0] - (cx - side // 2), p[1] - (cy - side // 2)]
            for p in points
        ], dtype=np.int32)
        cv2.fillPoly(mask, [local_points], 1)
        left, top = cx - side // 2, cy - side // 2
        for x in range(side):
            hue = int(round(np.interp(x, [0, side - 1], [145, 25])))
            color = cv2.cvtColor(
                np.uint8([[[hue, 230, 90]]]),
                cv2.COLOR_HSV2RGB,
            )[0, 0]
            column = frame[top:top + side, left + x]
            column[mask[:, x] > 0] = color

        signature = _center_gradient_signature(frame)

        self.assertIsNotNone(signature)
        self.assertGreater(signature["strength"], 12.0)
        self.assertGreater(signature["coverage"], 0.035)
        self.assertIsNotNone(signature["center_hsv"])

    def test_center_gradient_signature_distinguishes_reversed_gradient(self):
        first = np.full((240, 240, 3), (30, 28, 36), dtype=np.uint8)
        second = first.copy()
        for x in range(86, 154):
            amount = (x - 86) / 67.0
            first_color = (
                int(35 + 215 * amount), 30, int(245 - 210 * amount)
            )
            second_color = (
                int(250 - 210 * amount), 30, int(35 + 215 * amount)
            )
            first[86:154, x] = first_color
            second[86:154, x] = second_color

        a = _center_gradient_signature(first)
        b = _center_gradient_signature(second)

        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertGreater(_center_gradient_similarity(a, a), 0.98)
        self.assertLess(_center_gradient_similarity(a, b), 0.78)

    def test_center_gradient_similarity_tolerates_global_glow_changes(self):
        frame = np.full((240, 240, 3), (30, 25, 38), dtype=np.uint8)
        for x in range(86, 154):
            amount = (x - 86) / 67.0
            frame[86:154, x] = (
                int(35 + 215 * amount),
                28,
                int(245 - 210 * amount),
            )
        brighter = np.clip(
            frame.astype(np.float32) * 0.72 + 34.0, 0, 255
        ).astype(np.uint8)

        a = _center_gradient_signature(frame)
        b = _center_gradient_signature(brighter)

        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertGreater(_center_gradient_similarity(a, b), 0.72)

    def test_frame_signature_reduces_4k_frames_before_feature_extraction(self):
        library = object.__new__(AuraReferenceLibrary)
        frame = np.full((2160, 3840, 3), (40, 60, 100), dtype=np.uint8)
        signature = library._frame_signature(frame)
        self.assertEqual(signature["spatial_lab"].shape, (4, 4, 3))
        self.assertEqual(len(signature["crops"]), 3)
        self.assertIn("center_gradient", signature)
        self.assertIsNotNone(signature["center_gradient"])

    def test_spatial_signature_distinguishes_reversed_color_gradients(self):
        left_to_right = np.zeros((160, 160, 3), dtype=np.uint8)
        right_to_left = np.zeros((160, 160, 3), dtype=np.uint8)
        for x in range(160):
            amount = int(round(255 * x / 159))
            left_to_right[:, x] = (amount, 0, 255 - amount)
            right_to_left[:, x] = (255 - amount, 0, amount)

        first = _spatial_lab_signature(left_to_right)
        reversed_gradient = _spatial_lab_signature(right_to_left)

        self.assertIsNotNone(first)
        self.assertAlmostEqual(_spatial_lab_similarity(first, first), 1.0)
        self.assertLess(_spatial_lab_similarity(first, reversed_gradient), 0.45)
        self.assertLess(
            _spatial_gradient_similarity(first, reversed_gradient), 0.70
        )

    def test_gradient_pattern_survives_glow_and_brightness_variation(self):
        gradient = np.zeros((160, 160, 3), dtype=np.uint8)
        for x in range(160):
            amount = int(round(255 * x / 159))
            gradient[:, x] = (amount, 24, 255 - amount)

        brighter = np.clip(
            gradient.astype(np.float32) * 0.68 + 42.0, 0, 255
        ).astype(np.uint8)
        first = _spatial_lab_signature(gradient)
        second = _spatial_lab_signature(brighter)

        self.assertGreater(_spatial_lab_similarity(first, second), 0.90)
        self.assertGreater(_spatial_gradient_similarity(first, second), 0.85)

    def test_spatial_pattern_and_palette_are_separate_signals(self):
        vivid = np.zeros((160, 160, 3), dtype=np.uint8)
        vivid[:, :80] = (255, 20, 20)
        vivid[:, 80:] = (20, 20, 255)
        muted = np.zeros((160, 160, 3), dtype=np.uint8)
        muted[:, :80] = (160, 90, 90)
        muted[:, 80:] = (90, 90, 160)

        vivid_signature = _spatial_lab_signature(vivid)
        muted_signature = _spatial_lab_signature(muted)

        # Same spatial arrangement is still recognized as the same pattern,
        # while the independent HSV palette feature preserves saturation.
        self.assertGreater(
            _spatial_lab_similarity(vivid_signature, muted_signature), 0.90
        )
        self.assertLess(
            _hist_similarity(_hsv_histogram(vivid), _hsv_histogram(muted)),
            0.75,
        )

    def test_spatial_tiles_distinguish_swapped_full_screen_gradients(self):
        first = np.zeros((180, 270, 3), dtype=np.uint8)
        first[:, :90] = (235, 25, 20)
        first[:, 90:180] = (20, 220, 30)
        first[:, 180:] = (25, 35, 235)

        swapped = np.zeros_like(first)
        swapped[:, :90] = (25, 35, 235)
        swapped[:, 90:180] = (20, 220, 30)
        swapped[:, 180:] = (235, 25, 20)

        first_tiles = _context_tile_histograms(first)
        swapped_tiles = _context_tile_histograms(swapped)

        self.assertEqual(len(first_tiles), 9)
        self.assertEqual(len(swapped_tiles), 9)
        self.assertGreater(_context_tiles_similarity(first_tiles, first_tiles), 0.99)
        self.assertLess(_context_tiles_similarity(first_tiles, swapped_tiles), 0.70)

    def test_full_screenshot_context_rejects_ambiguous_shared_center_stars(self):
        with tempfile.TemporaryDirectory() as temporary:
            library_dir = Path(temporary) / "library"
            library_dir.mkdir()
            height, width = 450, 800

            # Keep the central region (including the star) identical. Only
            # the outer cutscene background/gradient layout distinguishes
            # the two full-screen references.
            rng = np.random.default_rng(20261223)
            common = np.zeros((height, width, 3), dtype=np.uint8)
            common[:] = (16, 18, 28)
            for y in range(height):
                tint = int(28 * y / max(1, height - 1))
                common[y, :, 0] += tint

            center = np.zeros((270, 480, 3), dtype=np.uint8)
            center[:] = (22, 24, 38)
            for x in range(center.shape[1]):
                amount = int(30 * x / max(1, center.shape[1] - 1))
                center[:, x, 2] += amount
            common[90:360, 160:640] = center

            def make_reference(seed, label, palette):
                image = common.copy()
                local_rng = np.random.default_rng(seed)
                # Textured side bands give the whole screenshot stable,
                # spatially distributed features without altering the
                # shared central star region.
                for x0, x1 in ((0, 150), (650, 800)):
                    texture = local_rng.integers(
                        0, 65, (height, x1 - x0, 3), dtype=np.uint8
                    )
                    image[:, x0:x1] = texture
                    image[:, x0:x1] = np.clip(
                        image[:, x0:x1].astype(np.int16)
                        + np.asarray(palette, dtype=np.int16),
                        0, 255,
                    ).astype(np.uint8)
                    for index in range(12):
                        px = x0 + int(local_rng.integers(8, max(9, x1 - x0 - 8)))
                        py = int(local_rng.integers(8, height - 8))
                        cv2.circle(
                            image, (px, py), int(local_rng.integers(2, 8)),
                            (245, 245, 245), -1,
                        )
                cv2.putText(
                    image, label, (12, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2,
                )
                points = []
                for index in range(16):
                    angle = -np.pi / 2 + index * np.pi / 8
                    radius = 86 if index % 2 == 0 else 29
                    points.append([
                        round(width / 2 + radius * np.cos(angle)),
                        round(height / 2 + radius * np.sin(angle)),
                    ])
                cv2.fillPoly(
                    image, [np.asarray(points, dtype=np.int32)],
                    (35, 120, 245),
                )
                return image

            references = [
                ("Background Amber", make_reference(10, "AMBER", (12, 4, 0))),
                ("Background Violet", make_reference(20, "VIOLET", (0, 4, 14))),
            ]
            aura_entries = []
            for name, image in references:
                filename = name.replace(" ", "_") + ".png"
                self.assertTrue(cv2.imwrite(str(library_dir / filename), image))
                aura_entries.append({
                    "name": name,
                    "slug": name.lower().replace(" ", "-"),
                    "tier": "10M",
                    "images": [{
                        "file": filename,
                        "kind": "cutscene full-frame context",
                    }],
                })

            (library_dir / "catalog.json").write_text(
                json.dumps({
                    "schema_version": 7,
                    "local_only": True,
                    "aura_count": len(aura_entries),
                    "image_count": len(aura_entries),
                    "auras": aura_entries,
                }),
                encoding="utf-8",
            )
            query_bgr = references[1][1]
            query_rgb = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2RGB)
            library = AuraReferenceLibrary(library_dir)
            result = library.recognize([query_rgb.copy() for _ in range(6)])

        self.assertIsNone(result)
        self.assertIn("winner led the runner-up", library.last_diagnostics["reason"])

    def test_star_and_immediate_background_colours_are_compared_separately(self):
        green_backdrop = np.full((160, 160, 3), (0, 180, 0), dtype=np.uint8)
        blue_backdrop = np.full((160, 160, 3), (0, 0, 180), dtype=np.uint8)
        for frame in (green_backdrop, blue_backdrop):
            frame[55:105, 55:105] = (230, 20, 20)

        green_star, green_ring = _center_star_background_histograms(
            green_backdrop
        )
        blue_star, blue_ring = _center_star_background_histograms(
            blue_backdrop
        )

        self.assertGreater(_hist_similarity(green_star, blue_star), 0.99)
        self.assertLess(
            _hist_similarity(green_ring, blue_ring),
            _hist_similarity(green_star, blue_star) - 0.25,
        )

    def test_background_ring_colour_changes_the_reference_score(self):
        histogram = np.full((24, 8), 1.0 / (24 * 8), dtype=np.float32)
        frame = np.full((160, 160, 3), (0, 180, 0), dtype=np.uint8)
        frame[55:105, 55:105] = (230, 20, 20)
        other_backdrop = np.full((160, 160, 3), (0, 0, 180), dtype=np.uint8)
        other_backdrop[55:105, 55:105] = (230, 20, 20)
        star_hist, ring_hist = _center_star_background_histograms(frame)
        _other_star_hist, other_ring_hist = (
            _center_star_background_histograms(other_backdrop)
        )

        signature = {
            "crops": [{"hist": histogram}],
            "star_hist": star_hist,
            "background_ring_hist": ring_hist,
            "background_luma": 100.0,
            "background_saturation": 180.0,
            "star_hue": 0.0,
        }
        base_reference = {
            "hist": histogram,
            "star_hist": star_hist,
            "background_ring_hist": ring_hist,
            "background_luma": 100.0,
            "background_saturation": 180.0,
            "dominant_hue": 0.0,
        }
        mismatched_reference = {
            **base_reference,
            "background_ring_hist": other_ring_hist,
        }
        library = object.__new__(AuraReferenceLibrary)

        matching_score = library._coarse_reference_score(
            signature, base_reference
        )
        mismatched_score = library._coarse_reference_score(
            signature, mismatched_reference
        )
        self.assertGreater(matching_score, mismatched_score + 0.04)

    def test_recognition_uses_multiple_cpu_workers_but_caps_concurrency(self):
        from unittest.mock import patch

        with patch("aura_recognition.os.cpu_count", return_value=16):
            self.assertEqual(_recognition_worker_count(12), 6)
            self.assertEqual(_recognition_worker_count(3), 3)

    def test_full_frame_context_match_does_not_require_star_geometry(self):
        library = object.__new__(AuraReferenceLibrary)
        library.auras = [{
            "name": "No-star cutscene",
            "tier": "10M",
            "references": [{
                "kind": "cutscene full-frame context",
                "star_points": None,
            }],
        }]
        library.reference_count = 1
        signature = {
            "crops": [],
            "star_points": None,
            "star_hue": None,
            "center_hsv": None,
            "center_contrast": 0.0,
            "background_luma": 165.0,
            "background_saturation": 70.0,
        }
        library._frame_signature = lambda _frame: signature
        library._coarse_reference_score = lambda _signature, _reference: 0.8
        library._score_aura = lambda _signature, _aura: 0.88
        frames = [
            np.full((48, 48, 3), 165, dtype=np.uint8)
            for _ in range(4)
        ]

        result = library._recognize_image_references(frames)

        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "No-star cutscene")
        self.assertEqual(result["votes"], 4)


    def test_clear_per_frame_winner_passes_stricter_margin(self):
        library = object.__new__(AuraReferenceLibrary)
        library.auras = [
            {"name": "Candidate A", "references": [{"kind": "cutscene full-frame context"}]},
            {"name": "Candidate B", "references": [{"kind": "cutscene full-frame context"}]},
        ]
        library._coarse_aura_upper_bound = lambda _signature, _aura: 0.9
        scores = {"Candidate A": 0.62, "Candidate B": 0.53}
        library._score_aura = lambda _signature, aura: scores[aura["name"]]

        result = library._score_frame_signature({
            "star_points": None,
            "star_hue": None,
            "center_hsv": None,
            "background_luma": 100.0,
            "background_saturation": 40.0,
        })

        self.assertEqual(result["winner"], 0)
        self.assertAlmostEqual(result["score"], 0.62)
        self.assertAlmostEqual(result["margin"], 0.09)

    def test_five_of_eight_consistent_frames_can_confirm_an_aura(self):
        library = object.__new__(AuraReferenceLibrary)
        library.auras = [
            {"name": "Stable aura", "references": [{"kind": "cutscene full-frame context"}]},
            {"name": "Runner-up", "references": [{"kind": "cutscene full-frame context"}]},
        ]
        library.reference_count = 2

        frame_results = []
        for index in range(8):
            if index < 5:
                winner = 0
                top = [(0, 0.65), (1, 0.52)]
                margin = 0.13
            else:
                winner = None
                top = [(1, 0.52), (0, 0.50)]
                margin = 0.02
            frame_results.append({
                "winner": winner,
                "score": 0.65 if winner == 0 else 0.52,
                "margin": margin,
                "star_points": None,
                "center_hsv": None,
                "background_luma": 120.0,
                "background_saturation": 45.0,
                "top_candidates": top,
            })

        library._frame_signature = lambda frame: {
            "index": int(frame[0, 0, 0]),
            "star_points": None,
        }
        library._score_frame_signature = lambda signature: frame_results[
            signature["index"]
        ]
        frames = [
            np.full((32, 32, 3), index, dtype=np.uint8)
            for index in range(8)
        ]

        result = library._recognize_image_references(frames)

        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Stable aura")
        self.assertEqual(result["votes"], 5)
        self.assertAlmostEqual(result["stability"], 0.625)

    def test_four_of_eight_clear_frames_can_confirm_an_aura(self):
        library = object.__new__(AuraReferenceLibrary)
        library.auras = [
            {"name": "Stable aura", "references": [{"kind": "cutscene full-frame context"}]},
            {"name": "Runner-up", "references": [{"kind": "cutscene full-frame context"}]},
        ]
        library.reference_count = 2
        frame_results = []
        for index in range(8):
            if index < 4:
                winner = 0
                top = [(0, 0.66), (1, 0.51)]
                margin = 0.15
                score = 0.66
            else:
                winner = None
                top = [(1, 0.52), (0, 0.50)]
                margin = 0.02
                score = 0.52
            frame_results.append({
                "winner": winner,
                "score": score,
                "margin": margin,
                "star_points": None,
                "center_hsv": None,
                "background_luma": 120.0,
                "background_saturation": 45.0,
                "top_candidates": top,
            })
        library._frame_signature = lambda frame: {
            "index": int(frame[0, 0, 0]),
            "star_points": None,
        }
        library._score_frame_signature = lambda signature: frame_results[
            signature["index"]
        ]
        frames = [
            np.full((32, 32, 3), index, dtype=np.uint8)
            for index in range(8)
        ]

        result = library._recognize_image_references(frames)

        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Stable aura")
        self.assertEqual(result["votes"], 4)
        self.assertEqual(result["stability"], 0.5)

    def test_equal_multi_frame_votes_remain_unconfirmed(self):
        library = object.__new__(AuraReferenceLibrary)
        library.auras = [
            {"name": "Candidate A", "references": [{"kind": "cutscene full-frame context"}]},
            {"name": "Candidate B", "references": [{"kind": "cutscene full-frame context"}]},
        ]
        library.reference_count = 2
        frame_results = []
        for index in range(8):
            winner = 0 if index < 4 else 1
            other = 1 - winner
            frame_results.append({
                "winner": winner,
                "score": 0.62,
                "margin": 0.09,
                "star_points": None,
                "center_hsv": None,
                "background_luma": 120.0,
                "background_saturation": 45.0,
                "top_candidates": [(winner, 0.62), (other, 0.53)],
            })
        library._frame_signature = lambda frame: {
            "index": int(frame[0, 0, 0]),
            "star_points": None,
        }
        library._score_frame_signature = lambda signature: frame_results[
            signature["index"]
        ]
        frames = [
            np.full((32, 32, 3), index, dtype=np.uint8)
            for index in range(8)
        ]

        self.assertIsNone(library._recognize_image_references(frames))


if __name__ == "__main__":
    unittest.main()
