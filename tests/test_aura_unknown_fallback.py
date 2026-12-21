"""Tests for the Unknown Aura fallback when local reference data is unavailable."""
import unittest
from unittest.mock import patch

import numpy as np

from main import recognize_chromatic_or_library


class UnknownAuraFallbackTests(unittest.TestCase):
    def setUp(self):
        self.frames = [
            np.zeros((32, 32, 3), dtype=np.uint8)
            for _ in range(4)
        ]

    @patch(
        "main.detect_chromatic_center_color",
        return_value={"detected": False, "chromatic_candidate": False},
    )
    @patch(
        "main.detect_virtual_fatal_error_center_color",
        return_value={"detected": False},
    )
    def test_marks_reveal_unknown_when_local_library_is_unavailable(
        self, _virtual_detector, _chromatic_detector
    ):
        result = recognize_chromatic_or_library(self.frames, library=None)

        self.assertIsNone(result["name"])
        self.assertTrue(result["_unknown_aura_reference_miss"])

    @patch(
        "main.detect_chromatic_center_color",
        return_value={"detected": False, "chromatic_candidate": False},
    )
    @patch(
        "main.detect_virtual_fatal_error_center_color",
        return_value={"detected": False},
    )
    def test_marks_reveal_unknown_when_ready_library_has_no_match(
        self, _virtual_detector, _chromatic_detector
    ):
        class UnmatchedLibrary:
            ready = True

            def recognize(self, _frames):
                return None

        result = recognize_chromatic_or_library(
            self.frames, library=UnmatchedLibrary()
        )

        self.assertIsNone(result["name"])
        self.assertTrue(result["_unknown_aura_reference_miss"])

    @patch(
        "main.detect_chromatic_center_color",
        return_value={"detected": False, "chromatic_candidate": False},
    )
    @patch(
        "main.detect_virtual_fatal_error_center_color",
        return_value={"detected": False},
    )
    def test_does_not_mark_short_capture_as_unknown(
        self, _virtual_detector, _chromatic_detector
    ):
        result = recognize_chromatic_or_library(
            self.frames[:3], library=None
        )

        self.assertFalse(result["_unknown_aura_reference_miss"])

    @patch(
        "main.detect_chromatic_center_color",
        return_value={
            "detected": True,
            "name": "Chromatic",
            "recognition_basis": "chromatic_center_color_sequence",
        },
    )
    @patch(
        "main.detect_virtual_fatal_error_center_color",
        return_value={"detected": False},
    )
    def test_does_not_mark_successfully_recognized_chromatic_as_unknown(
        self, _virtual_detector, _chromatic_detector
    ):
        result = recognize_chromatic_or_library(self.frames, library=None)

        self.assertEqual(result["name"], "Chromatic")
        self.assertNotIn("_unknown_aura_reference_miss", result)
