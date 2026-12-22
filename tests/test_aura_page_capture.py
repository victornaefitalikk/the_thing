"""Tests for TXT-driven aura wiki article screenshot input parsing."""

import tempfile
import unittest
from pathlib import Path

from tools.capture_aura_wiki_pages import read_link_entries, safe_slug


class AuraWikiPageInputTests(unittest.TestCase):
    def test_reads_bare_urls_with_optional_comment_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "links.txt"
            path.write_text(
                "# Apostolos\n"
                "https://solsrngwiki.com/wiki/apostolos/\n"
                "\n"
                "https://solsrngwiki.com/wiki/unknown/\n",
                encoding="utf-8",
            )
            entries = read_link_entries(path)

        self.assertEqual(entries, [
            ("Apostolos", "https://solsrngwiki.com/wiki/apostolos/"),
            (None, "https://solsrngwiki.com/wiki/unknown/"),
        ])

    def test_reads_inline_name_and_url_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "links.txt"
            path.write_text(
                "Matrix : Overdrive | https://solsrngwiki.com/wiki/matrix-overdrive/\n",
                encoding="utf-8",
            )
            entries = read_link_entries(path)

        self.assertEqual(entries[0][0], "Matrix : Overdrive")
        self.assertTrue(entries[0][1].endswith("/matrix-overdrive/"))

    def test_ignores_instruction_comments_and_duplicate_urls(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "links.txt"
            path.write_text(
                "# Add one aura wiki article URL per line.\n"
                "# Optional: put a label before a URL.\n"
                "https://solsrngwiki.com/wiki/example/\n"
                "https://solsrngwiki.com/wiki/example/\n",
                encoding="utf-8",
            )
            entries = read_link_entries(path)

        self.assertEqual(len(entries), 1)
        self.assertIsNone(entries[0][0])

    def test_safe_slug_produces_windows_friendly_names(self):
        self.assertEqual(safe_slug("Matrix : Overdrive"), "matrix-overdrive")
        self.assertEqual(safe_slug(""), "aura-page")


if __name__ == "__main__":
    unittest.main()
