"""Tests for report-driven aura wiki article screenshot input."""

import json
import tempfile
import unittest
from pathlib import Path

from tools.capture_aura_wiki_pages import read_report_entries, safe_slug


class AuraWikiPageReportTests(unittest.TestCase):
    def test_reads_selected_missing_and_skipped_pages(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "current_cutscene_link_report.json"
            path.write_text(json.dumps({
                "generated_at": "2026-12-22T00:00:00Z",
                "counts": {"wiki_auras": 3},
                "selected": [
                    {
                        "name": "Apostolos", "tier": "MYTHIC",
                        "article_url": "https://sol-rng.fandom.com/wiki/Apostolos",
                        "selection_method": "only_match",
                    }
                ],
                "missing": [
                    {
                        "name": "Prologue", "tier": "GLORIOUS",
                        "article_url": "https://sol-rng.fandom.com/wiki/Prologue",
                        "match_status": "no_match",
                    }
                ],
                "multiple_versions": [
                    {
                        "name": "Apostolos", "tier": "MYTHIC",
                        "article_url": "https://sol-rng.fandom.com/wiki/Apostolos",
                    }
                ],
                "skipped": [
                    {
                        "name": "Impeached", "tier": "GLORIOUS",
                        "article_url": "https://sol-rng.fandom.com/wiki/Impeached",
                    }
                ],
            }), encoding="utf-8")

            entries, metadata = read_report_entries(path)

        self.assertEqual(
            [entry["name"] for entry in entries],
            ["Apostolos", "Prologue", "Impeached"],
        )
        self.assertEqual(
            [entry["report_section"] for entry in entries],
            ["selected", "missing", "skipped"],
        )
        self.assertEqual(metadata["counts"], {"wiki_auras": 3})
        self.assertTrue(metadata["included_skipped"])

    def test_supports_older_report_rows_with_missing_or_wrong_article_urls(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "current_cutscene_link_report.json"
            path.write_text(json.dumps({
                "source_wiki_url": "https://sol-rng.fandom.com/wiki/Auras",
                "counts": {"wiki_auras": 4},
                "selected": [
                    {
                        "name": "Apostolos",
                        "tier": "MYTHIC",
                        "article_url": "https://sol-rng.fandom.com/wiki/Apostolos",
                        "url": "https://static.wikia.nocookie.net/cutscene.mp4",
                    },
                    {
                        "name": "Refraction",
                        "tier": "MYTHIC",
                        "article_url": "https://static.wikia.nocookie.net/refraction.mp4",
                        "normalized": "Refraction",
                    },
                    {
                        "name": "Flutter : Buggify",
                        "tier": "MYTHIC",
                        "url": "https://static.wikia.nocookie.net/bug.mp4",
                        "normalized": "Flutter_:_Buggify",
                    },
                ],
            }), encoding="utf-8")

            entries, metadata = read_report_entries(path)

        self.assertEqual(
            [entry["article_url"] for entry in entries],
            [
                "https://sol-rng.fandom.com/wiki/Apostolos",
                "https://sol-rng.fandom.com/wiki/Refraction",
                "https://sol-rng.fandom.com/wiki/Flutter_:_Buggify",
            ],
        )
        self.assertEqual(
            [entry["article_url_derived"] for entry in entries],
            [False, True, True],
        )
        self.assertEqual(metadata["unrepresented_aura_count"], 1)

    def test_can_exclude_skipped_entries(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            path.write_text(json.dumps({
                "selected": [{
                    "name": "A", "article_url": "https://example.com/wiki/A"
                }],
                "missing": [],
                "skipped": [{
                    "name": "B", "article_url": "https://example.com/wiki/B"
                }],
            }), encoding="utf-8")

            entries, metadata = read_report_entries(path, include_skipped=False)

        self.assertEqual([entry["name"] for entry in entries], ["A"])
        self.assertFalse(metadata["included_skipped"])

    def test_derives_page_urls_for_missing_and_invalid_article_urls(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            path.write_text(json.dumps({
                "selected": [
                    {"name": "No article", "url": "https://cdn.example/cutscene.mp4"},
                    {"name": "Bad article", "article_url": "not-a-url"},
                    {"name": "Good", "article_url": "https://sol-rng.fandom.com/wiki/Good"},
                ],
                "missing": [],
                "skipped": [],
            }), encoding="utf-8")

            entries, metadata = read_report_entries(path)

        self.assertEqual(
            [entry["article_url"] for entry in entries],
            [
                "https://sol-rng.fandom.com/wiki/No_article",
                "https://sol-rng.fandom.com/wiki/Bad_article",
                "https://sol-rng.fandom.com/wiki/Good",
            ],
        )
        self.assertEqual(
            [entry["article_url_derived"] for entry in entries],
            [True, True, False],
        )
        self.assertEqual(metadata["ignored_rows"], [])

    def test_requires_selected_list(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            path.write_text(json.dumps({"missing": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_report_entries(path)

    def test_safe_slug_produces_windows_friendly_names(self):
        self.assertEqual(safe_slug("Matrix : Overdrive"), "matrix-overdrive")
        self.assertEqual(safe_slug(""), "aura-page")


if __name__ == "__main__":
    unittest.main()
