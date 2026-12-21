"""Tests for Discord notification formatting, URL validation and image selection."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.discord_webhook import (
    build_aura_embed,
    build_biome_embed,
    build_multipart_body,
    normalize_current_server_url,
    normalize_discord_webhook_url,
    normalize_private_server_url,
    parse_wiki_aura_page,
    protect_webhook_secret,
    sample_center_star_rgb,
    select_best_star_preview,
    send_aura_notification,
)


class DiscordWebhookTests(unittest.TestCase):
    def test_accepts_only_official_discord_webhook_urls(self):
        url = "https://discord.com/api/webhooks/123456789012345678/" + "a" * 50
        self.assertEqual(normalize_discord_webhook_url(url), url)

        for invalid in (
            "http://discord.com/api/webhooks/123456789012345678/" + "a" * 50,
            "https://discord.com.evil.example/api/webhooks/123456789012345678/" + "a" * 50,
            "https://example.com/api/webhooks/123456789012345678/" + "a" * 50,
            "https://discord.com/api/webhooks/123456789012345678/" + "a" * 50 + "?x=1",
            "https://user:pass@discord.com/api/webhooks/123456789012345678/" + "a" * 50,
        ):
            with self.subTest(url=invalid):
                with self.assertRaises(ValueError):
                    normalize_discord_webhook_url(invalid)

    def test_embed_includes_name_tier_rarity_wiki_description_and_image(self):
        embed = build_aura_embed(
            {
                "name": "Sirius",
                "tier": "EXALTED",
                "rarity": 14_000_000,
            },
            {
                "url": "https://solsrngwiki.com/wiki/sirius/",
                "image_url": "https://solsrngwiki.com/images/sirius.png",
                "description": "A star-themed aura created for the game.",
            },
            star_attached=True,
            star_rgb=[12, 34, 56],
            app_icon_attached=True,
            session_count=2,
        )

        self.assertEqual(embed["title"], "You've obtained Sirius!")
        self.assertEqual(embed["url"], "https://solsrngwiki.com/wiki/sirius/")
        self.assertEqual(embed["image"]["url"], "https://solsrngwiki.com/images/sirius.png")
        self.assertEqual(embed["thumbnail"]["url"], "attachment://jane-star-preview.jpg")
        self.assertEqual(embed["color"], 0x0C2238)
        self.assertEqual(embed["footer"]["text"], "Abyssal's Aura Detector")
        self.assertEqual(embed["footer"]["icon_url"], "attachment://anchor_icon.png")
        fields = {item["name"]: item["value"] for item in embed["fields"]}
        self.assertEqual(fields["Tier"], "EXALTED")
        self.assertEqual(fields["Rarity"], "1 in 14,000,000")
        self.assertEqual(fields["Session copies"], "x2")
        self.assertIn("star-themed", embed["description"])


    def test_unknown_aura_embed_explains_missing_local_reference_data(self):
        embed = build_aura_embed(
            {
                "name": "Unknown Aura",
                "recognition_basis": "unmatched_local_reference",
            }
        )

        self.assertEqual(embed["title"], "You've obtained Unknown Aura!")
        self.assertIn("no local reference data matched it", embed["description"])
        self.assertEqual(embed["fields"], [])

    def test_unknown_aura_notification_skips_wiki_lookup_and_posts_embed(self):
        webhook_url = (
            "https://discord.com/api/webhooks/123456789012345678/" + "a" * 50
        )
        with (
            patch("tools.discord_webhook.fetch_wiki_aura_metadata") as wiki_lookup,
            patch("tools.discord_webhook.load_app_icon_bytes", return_value=None),
            patch("tools.discord_webhook.post_discord_webhook") as post_webhook,
        ):
            send_aura_notification(
                webhook_url,
                {
                    "name": "Unknown Aura",
                    "recognition_basis": "unmatched_local_reference",
                },
                [],
            )

        wiki_lookup.assert_not_called()
        payload = post_webhook.call_args.args[1]
        embed = payload["embeds"][0]
        self.assertEqual(embed["title"], "You've obtained Unknown Aura!")
        self.assertIn("no local reference data matched it", embed["description"])

    def test_chromatic_uses_original_paraphrase_for_game_flavor_text(self):
        embed = build_aura_embed(
            {"name": "CHROMATIC", "tier": "EXALTED"},
            {
                "url": "https://solsrngwiki.com/wiki/chromatic/",
                "description": "Wiki source text should not override the tailored summary.",
            },
        )

        self.assertEqual(
            embed["description"],
            "A lively declaration of color and rhythm that refuses to slow down.",
        )
        self.assertEqual(
            embed["url"],
            "https://solsrngwiki.com/wiki/chromatic/",
        )

    def test_biome_embed_uses_detector_icons_and_wiki_preview(self):
        embed = build_biome_embed(
            "STARFALL",
            {
                "url": "https://solsrngwiki.com/wiki/biomes/",
                "image_url": "https://example.invalid/starfall.gif",
                "description": "A dark blue, star-filled atmosphere.",
            },
            app_icon_attached=True,
            biome_icon_attached=True,
            timestamp="2026-12-19T18:00:00Z",
        )

        self.assertEqual(embed["title"], "STARFALL")
        self.assertEqual(
            embed["description"],
            "Beautiful and dreamy starlight pours into the world.."
            "\n\n**Breakthrough multiplier:** 5x",
        )
        self.assertEqual(embed["color"], 13311)
        self.assertEqual(embed["author"]["name"], "New Biome Detected...")
        self.assertEqual(embed["footer"]["text"], "Abyssal's Biome Detector")
        self.assertEqual(embed["footer"]["icon_url"], "attachment://anchor_icon.png")
        self.assertEqual(embed["timestamp"], "2026-12-19T18:00:00Z")
        self.assertEqual(embed["image"]["url"], "https://example.invalid/starfall.gif")
        self.assertEqual(
            embed["thumbnail"]["url"],
            "https://raw.githubusercontent.com/victornaefitalikk/the_thing/main/jane_biome.png",
        )
        self.assertEqual(embed["url"], "https://solsrngwiki.com/wiki/biomes/")

    def test_biome_embed_uses_custom_description_instead_of_wiki_copy(self):
        embed = build_biome_embed(
            "SNOWY",
            {"description": "Wiki text must not replace custom text."},
        )
        self.assertEqual(
            embed["description"],
            "White snow and cold begin to cover the surroundings.."
            "\n\n**Breakthrough multiplier:** 3x",
        )

    def test_private_server_link_is_a_clickable_embed_field(self):
        url = "https://www.roblox.com/share?code=abc123&type=Server"
        embed = build_biome_embed("RAINY", private_server_url=url)
        self.assertEqual(
            embed["fields"][0]["value"],
            f"[Join the server]({url})",
        )

    def test_current_server_link_is_a_clickable_embed_field(self):
        url = (
            "https://www.roblox.com/games/start?placeId=12345"
            "&jobId=12345678-1234-5678-9abc-1234567890ab"
        )
        embed = build_biome_embed("RAINY", current_server_url=url)
        self.assertEqual(
            embed["fields"][0]["name"],
            "Current server · best effort",
        )
        self.assertEqual(
            embed["fields"][0]["value"],
            f"[Try joining this server]({url})",
        )

    def test_current_server_link_falls_back_to_manual_private_invite(self):
        private_url = "https://www.roblox.com/share?code=abc123&type=Server"
        embed = build_biome_embed("RAINY", private_server_url=private_url)
        self.assertEqual(embed["fields"][0]["name"], "Private server")
        self.assertIn(private_url, embed["fields"][0]["value"])

    def test_current_server_url_accepts_only_roblox_instance_links(self):
        valid = (
            "https://www.roblox.com/games/start?placeId=12345"
            "&jobId=12345678-1234-5678-9abc-1234567890ab"
        )
        self.assertEqual(normalize_current_server_url(valid), valid)
        self.assertEqual(normalize_current_server_url(""), "")
        for invalid in (
            "http://www.roblox.com/games/start?placeId=12345&jobId=12345678-1234-5678-9abc-1234567890ab",
            "https://evil.example/games/start?placeId=12345&jobId=12345678-1234-5678-9abc-1234567890ab",
            "https://www.roblox.com/games/start?placeId=abc&jobId=12345678-1234-5678-9abc-1234567890ab",
            "https://www.roblox.com/games/start?placeId=12345&jobId=not-a-job-id",
            "https://www.roblox.com/games/start?placeId=12345&gameInstanceId=12345678-1234-5678-9abc-1234567890ab",
        ):
            with self.subTest(url=invalid):
                with self.assertRaises(ValueError):
                    normalize_current_server_url(invalid)

    def test_private_server_url_accepts_only_roblox_private_server_links(self):
        share = "https://www.roblox.com/share?code=abc123&type=Server"
        legacy = "https://www.roblox.com/games/123?privateServerLinkCode=secret"
        self.assertEqual(normalize_private_server_url(share), share)
        self.assertEqual(normalize_private_server_url(legacy), legacy)
        self.assertEqual(normalize_private_server_url(""), "")
        for invalid in (
            "http://www.roblox.com/share?code=abc123&type=Server",
            "https://evil.example/share?code=abc123&type=Server",
            "https://www.roblox.com/games/123",
            "https://www.roblox.com/share?code=abc123&type=Place",
        ):
            with self.subTest(url=invalid):
                with self.assertRaises(ValueError):
                    normalize_private_server_url(invalid)

    def test_wiki_parser_extracts_preview_description_and_rarity(self):
        html = """
        <html><head>
          <meta property="og:image" content="/images/sirius.png">
          <meta property="og:description" content="A star-themed aura.">
        </head><body>
          <p>Rarity: 1 in 14,000,000</p>
        </body></html>
        """
        metadata = parse_wiki_aura_page(
            "Sirius", "https://solsrngwiki.com/wiki/sirius/", html
        )
        self.assertEqual(metadata["image_url"], "https://solsrngwiki.com/images/sirius.png")
        self.assertEqual(metadata["description"], "A star-themed aura.")
        self.assertEqual(metadata["rarity"], 14_000_000)

    def test_best_center_star_frame_is_attached_as_jpeg(self):
        frames = []
        for radius in (3, 18):
            frame = np.full((360, 640, 3), 8, dtype=np.uint8)
            cv2.circle(frame, (320, 180), radius, (245, 245, 245), -1)
            frames.append(frame)

        image_bytes, frame_index = select_best_star_preview(frames)
        self.assertIsNotNone(image_bytes)
        self.assertEqual(frame_index, 1)
        decoded = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape[0], decoded.shape[1])

    def test_selected_star_frame_color_is_sampled_for_embed_accent(self):
        frame = np.full((360, 640, 3), 8, dtype=np.uint8)
        cv2.circle(frame, (320, 180), 18, (245, 120, 60), -1)
        self.assertEqual(sample_center_star_rgb([frame], 0), [245, 120, 60])

    def test_multipart_body_contains_embed_and_star_attachment(self):
        body, content_type = build_multipart_body(
            {"embeds": [{"title": "Sirius"}]},
            b"jane-test-image",
            extra_files={"anchor_icon.png": b"jane-app-icon"},
        )
        self.assertIn("multipart/form-data; boundary=", content_type)
        self.assertIn(b'"title":"Sirius"', body)
        self.assertIn(b'filename="jane-star-preview.jpg"', body)
        self.assertIn(b'name="files[1]"; filename="anchor_icon.png"', body)
        self.assertIn(b"jane-test-image", body)
        self.assertIn(b"jane-app-icon", body)


    def test_multipart_body_can_send_biome_assets_without_star_attachment(self):
        body, content_type = build_multipart_body(
            {"embeds": [{"title": "SNOWY"}]},
            extra_files={
                "anchor_icon.png": b"anchor",
                "biome_icon.png": b"biome",
            },
        )
        self.assertIn("multipart/form-data; boundary=", content_type)
        self.assertIn(b'filename="anchor_icon.png"', body)
        self.assertIn(b'filename="biome_icon.png"', body)
        self.assertIn(b"anchor", body)
        self.assertIn(b"biome", body)

    @unittest.skipUnless(__import__("sys").platform == "win32", "Windows DPAPI only")
    def test_webhook_secret_is_encrypted_before_storage(self):
        url = "https://discord.com/api/webhooks/123456789012345678/" + "a" * 50
        stored = protect_webhook_secret(url)
        self.assertTrue(stored.startswith("dpapi:"))
        self.assertNotIn(url, stored)


if __name__ == "__main__":
    unittest.main()
