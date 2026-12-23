import unittest
from unittest.mock import Mock

import numpy as np

from aura_recognition import AuraReferenceLibrary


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
        self.assertLessEqual(len(passed_frames), 24)
        self.assertEqual(result["recognition_basis"], "center_star_color")
        self.assertEqual(result["verification_basis"], "local_visual_references")
        self.assertEqual(result["captured_frames"], 40)


if __name__ == "__main__":
    unittest.main()
