import unittest
from unittest.mock import Mock

import numpy as np

from aura_recognition import (
    AuraReferenceLibrary,
    _center_star_background_histograms,
    _hist_similarity,
    _recognition_worker_count,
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
                0.91 if aura["name"] == "Aura 1" else 0.10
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


    def test_borderline_per_frame_match_is_kept_for_multi_frame_consensus(self):
        library = object.__new__(AuraReferenceLibrary)
        library.auras = [
            {"name": "Candidate A", "references": [{"kind": "cutscene full-frame context"}]},
            {"name": "Candidate B", "references": [{"kind": "cutscene full-frame context"}]},
        ]
        library._coarse_aura_upper_bound = lambda _signature, _aura: 0.9
        scores = {"Candidate A": 0.52, "Candidate B": 0.49}
        library._score_aura = lambda _signature, aura: scores[aura["name"]]

        result = library._score_frame_signature({
            "star_points": None,
            "star_hue": None,
            "center_hsv": None,
            "background_luma": 100.0,
            "background_saturation": 40.0,
        })

        self.assertEqual(result["winner"], 0)
        self.assertAlmostEqual(result["score"], 0.52)
        self.assertAlmostEqual(result["margin"], 0.03)

    def test_four_of_eight_consistent_frames_can_confirm_an_aura(self):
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
                top = [(0, 0.53), (1, 0.50)]
                margin = 0.03
            else:
                winner = None
                top = [(1, 0.50), (0, 0.49)]
                margin = 0.01
            frame_results.append({
                "winner": winner,
                "score": 0.53 if winner == 0 else 0.50,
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
        self.assertAlmostEqual(result["stability"], 0.50)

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
                "score": 0.53,
                "margin": 0.03,
                "star_points": None,
                "center_hsv": None,
                "background_luma": 120.0,
                "background_saturation": 45.0,
                "top_candidates": [(winner, 0.53), (other, 0.50)],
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
