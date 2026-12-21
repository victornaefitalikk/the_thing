import unittest
from tools.build_current_cutscene_links import (
    TARGET_TIERS,
    choose_candidate,
    normalize_name,
    read_wiki_auras,
)


class CurrentCutsceneLinkBuilderTests(unittest.TestCase):
    def test_reads_only_the_five_requested_tier_sections(self):
        html = """
        <h2>MYTHIC</h2>
        <h3>MYTHIC Auras</h3>
        <a href="/wiki/arcane/">Arcane 1/1,000,000 (Only in DREAMSPACE)</a>
        <h2>EXALTED</h2>
        <h3>EXALTED Auras</h3>
        <a href="/wiki/chromatic/">CHROMATIC</a>
        <h2>GLORIOUS</h2>
        <h3>GLORIOUS Auras</h3>
        <a href="/wiki/overture/">Overture</a>
        <h2>CHALLENGED</h2>
        <h3>CHALLENGED Auras</h3>
        <a href="/wiki/true-kyawthuite/">True Kyawthuite Obtainable after rolling all variants</a>
        <h2>CHALLENGED+</h2>
        <h3>CHALLENGED+ Auras</h3>
        <a href="/wiki/dreammetric/">Dreammetric</a>
        <h2>CRAFTABLE</h2>
        <a href="/wiki/not-included/">Not Included</a>
        """

        auras = read_wiki_auras(html, "https://solsrngwiki.com/wiki/auras/")

        self.assertEqual({item["tier"] for item in auras}, set(TARGET_TIERS))
        self.assertEqual(
            {item["name"] for item in auras},
            {"Arcane", "CHROMATIC", "Overture", "True Kyawthuite", "Dreammetric"},
        )
        self.assertNotIn("Not Included", {item["name"] for item in auras})

    def test_handles_alt_text_for_image_only_aura_links(self):
        html = """
        <h2>MYTHIC</h2><a href="/wiki/arcane/"><img alt="Arcane"></a>
        <h2>EXALTED</h2><a href="/wiki/chromatic/">Chromatic</a>
        <h2>GLORIOUS</h2><a href="/wiki/overture/">Overture</a>
        <h2>CHALLENGED</h2><a href="/wiki/true-kyawthuite/">True Kyawthuite</a>
        <h2>CHALLENGED+</h2><a href="/wiki/dreammetric/">Dreammetric</a>
        """
        auras = read_wiki_auras(html, "https://solsrngwiki.com/wiki/auras/")
        self.assertIn("Arcane", {item["name"] for item in auras})

    def test_normalizes_eon_revision_suffixes(self):
        self.assertEqual(
            normalize_name("OvertureEon1-20Cutscene.mp4", filename=True),
            "overture",
        )
        self.assertEqual(
            normalize_name("EnchantedCutsceneEon132.mp4", filename=True),
            "enchanted",
        )

    def test_selects_newest_revision_when_multiple_versions_match(self):
        aura = {"name": "Gravitational"}
        candidates = [
            {
                "label": "Gravitational_cutscene",
                "url": "https://example.invalid/old.mp4?cb=20240511013521",
                "revision_timestamp": 20240511013521,
            },
            {
                "label": "GravitationalEon23Cutscene",
                "url": "https://example.invalid/new.mp4?cb=20260613084501",
                "revision_timestamp": 20260613084501,
            },
        ]
        selected, method = choose_candidate(aura, candidates, {}, candidates)
        self.assertEqual(selected["label"], "GravitationalEon23Cutscene")
        self.assertEqual(method, "newest_cdn_revision")

    def test_manual_override_can_choose_a_fuzzy_name_match(self):
        aura = {"name": "Reverse Polarity"}
        source_link = {
            "label": "ReversePolarityEon1Cs",
            "url": "https://example.invalid/reverse.mp4",
            "revision_timestamp": 0,
        }
        selected, method = choose_candidate(
            aura,
            [],
            {"Reverse Polarity": "ReversePolarityEon1Cs"},
            [source_link],
        )
        self.assertIs(selected, source_link)
        self.assertEqual(method, "manual_override")


if __name__ == "__main__":
    unittest.main()
