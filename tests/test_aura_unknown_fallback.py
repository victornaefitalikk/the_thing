"""Tests for deciding when a reveal should use the Unknown Aura fallback."""
import unittest

from aura_recognition import should_flag_unknown_aura


class UnknownAuraFallbackTests(unittest.TestCase):
    def test_flags_unmatched_reveal_after_minimum_capture(self):
        self.assertTrue(should_flag_unknown_aura([object()] * 4, None))

    def test_does_not_flag_incomplete_capture(self):
        self.assertFalse(should_flag_unknown_aura([object()] * 3, None))

    def test_does_not_flag_when_an_aura_was_recognized(self):
        self.assertFalse(
            should_flag_unknown_aura([object()] * 4, {"name": "Sirius"})
        )

    def test_does_not_flag_empty_or_invalid_capture(self):
        self.assertFalse(should_flag_unknown_aura([], None))
        self.assertFalse(should_flag_unknown_aura(None, None))


if __name__ == "__main__":
    unittest.main()
