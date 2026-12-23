import unittest
from unittest.mock import patch

import numpy as np

from tools.reveal_detection import analyze_reveal_batch


def make_record(index):
    return {
        "sequence": index + 1,
        "captured_at": 10.0 + index * 0.08,
        "gray": np.full((180, 320), 0, dtype=np.uint8),
        "color": np.full((180, 320, 3), 30, dtype=np.uint8),
    }


def star(box, score=0.62):
    return {
        "detected": True,
        "template": "test",
        "template_score": score,
        "shape_similarity": 0.70,
        "shape_precision": 0.8,
        "shape_recall": 0.8,
        "star_contrast": 44.0,
        "dark_ratio": 0.8,
        "background_mean": 40.0,
        "background_edge_ratio": 0.03,
        "box": box,
    }


class RevealDetectionTests(unittest.TestCase):
    @patch("tools.reveal_detection.detect_center_star_color", return_value={"detected": False})
    @patch("tools.reveal_detection.detect_star_cutscene")
    @patch("tools.reveal_detection.detect_reveal_transition", return_value={"detected": False})
    @patch("tools.reveal_detection.detect_cutscene_obscuration", return_value={"detected": True})
    def test_two_stable_obscured_star_frames_confirm(self, obscuration, transition, detector, color):
        detector.side_effect = [
            {"detected": False, "template_score": 0.1},
            star((145, 70, 32, 32)),
            star((147, 71, 34, 34)),
        ]
        result = analyze_reveal_batch([make_record(i) for i in range(3)], None)
        self.assertTrue(result["star_cutscene"]["detected"], result["star_cutscene"])
        self.assertEqual(result["star_cutscene"]["batch_hits"], 2)
        self.assertEqual(len(result["star_capture_frames"]), 2)

    @patch("tools.reveal_detection.detect_center_star_color", return_value={"detected": False})
    @patch("tools.reveal_detection.detect_star_cutscene", return_value=star((145, 70, 32, 32)))
    @patch("tools.reveal_detection.detect_reveal_transition", return_value={"detected": False})
    @patch("tools.reveal_detection.detect_cutscene_obscuration", return_value={"detected": True})
    def test_one_ordinary_star_candidate_is_only_pending_confirmation(self, obscuration, transition, detector, color):
        result = analyze_reveal_batch([make_record(0)], None)
        self.assertTrue(result["star_cutscene"]["detected"], result["star_cutscene"])
        self.assertTrue(result["star_cutscene"]["candidate_only"], result["star_cutscene"])
        self.assertTrue(result["star_cutscene"]["needs_confirmation"], result["star_cutscene"])
        self.assertEqual(result["star_cutscene"]["batch_hits"], 1)

    @patch("tools.reveal_detection.detect_center_star_color", return_value={"detected": False})
    @patch("tools.reveal_detection.detect_star_cutscene", return_value={"detected": False, "template_score": 0.1})
    @patch("tools.reveal_detection.detect_reveal_transition", return_value={"detected": True, "changed_ratio": 0.3})
    @patch("tools.reveal_detection.detect_cutscene_obscuration", return_value={"detected": True})
    def test_no_star_fallback_requires_repeated_obscured_transitions(self, obscuration, transition, detector, color):
        result = analyze_reveal_batch(
            [make_record(i) for i in range(3)],
            np.zeros((180, 320), dtype=np.uint8),
        )
        self.assertTrue(result["star_cutscene"]["detected"], result["star_cutscene"])
        self.assertEqual(result["star_cutscene"]["trigger_mode"], "full_frame_context")
        self.assertEqual(result["star_cutscene"]["batch_hits"], 3)

    def test_star_candidate_requires_same_location_between_scan_cycles(self):
        from tools.reveal_detection import same_star_candidate_location

        self.assertTrue(same_star_candidate_location(
            (310, 165, 40, 40), (312, 166, 44, 44), (360, 640)
        ))
        self.assertFalse(same_star_candidate_location(
            (310, 165, 40, 40), (80, 80, 40, 40), (360, 640)
        ))


if __name__ == "__main__":
    unittest.main()
