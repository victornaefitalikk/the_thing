"""Discord webhook notifications and optional Sol's RNG Wiki metadata.

All network requests are opt-in and happen outside the UI thread. Webhook URLs
are validated to the official Discord HTTPS endpoint and encrypted with Windows
DPAPI before being saved in QSettings by the caller.
"""
from __future__ import annotations

import base64
import ctypes
import json
import re
import sys
from datetime import datetime, timezone
import uuid
from pathlib import Path
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
)

import cv2
import numpy as np

from tools.session_detection import detect_center_star_color
from tools.biome_detection import (
    BIOME_DESCRIPTIONS,
    BIOME_NAMES,
    format_biome_description,
)


WIKI_BASE_URL = "https://solsrngwiki.com"
WIKI_AURAS_INDEX_URL = f"{WIKI_BASE_URL}/wiki/auras/"
WIKI_USER_AGENT = "JaneSolRNGCompanion/1.0 (+https://solsrngwiki.com)"
APP_ICON_PATH = Path(__file__).resolve().parent.parent / "anchor_icon.png"
BIOME_ICON_PATH = Path(__file__).resolve().parent.parent / "biome_icon.png"
BIOME_ICON_URL = (
    "https://raw.githubusercontent.com/"
    "victornaefitalikk/the_thing/main/jane_biome.png"
)
BIOME_WIKI_URL = f"{WIKI_BASE_URL}/wiki/biomes/"
STARFALL_PREVIEW_URL = "https://static.wikia.nocookie.net/sol-rng/images/c/cd/0-3-10-26.Starfall.gif/revision/latest?cb=20261003091407"

# Original summaries for selected aura flavor text. Keep these paraphrased rather
# than copying the in-game/Wiki wording into notifications.
_AURA_DESCRIPTION_OVERRIDES = {
    "chromatic": "A lively declaration of color and rhythm that refuses to slow down.",
}
_ALLOWED_WEBHOOK_HOSTS = {"discord.com", "discordapp.com"}
_WEBHOOK_PATH_RE = re.compile(r"^/api/webhooks/\d{15,25}/[A-Za-z0-9._-]{20,200}/?$")


def normalize_discord_webhook_url(value: str) -> str:
    """Validate and normalize an official Discord webhook URL."""
    text = str(value or "").strip()
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("That Discord webhook URL is not valid.") from exc

    if (
        parsed.scheme != "https"
        or parsed.hostname not in _ALLOWED_WEBHOOK_HOSTS
        or port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or not _WEBHOOK_PATH_RE.fullmatch(parsed.path)
    ):
        raise ValueError(
            "Use a Discord webhook URL from discord.com or discordapp.com."
        )

    return f"https://{parsed.hostname}{parsed.path.rstrip('/')}"


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_uint32),
        ("pbData", ctypes.POINTER(ctypes.c_byte)),
    ]


def _dpapi_transform(data: bytes, *, protect: bool) -> bytes:
    if sys.platform != "win32":
        raise RuntimeError(
            "Webhook secrets can only be saved securely on Windows."
        )

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    data_buffer = ctypes.create_string_buffer(data)
    input_blob = _DataBlob(
        len(data),
        ctypes.cast(data_buffer, ctypes.POINTER(ctypes.c_byte)),
    )
    output_blob = _DataBlob()

    if protect:
        function = crypt32.CryptProtectData
        function.argtypes = [
            ctypes.POINTER(_DataBlob), ctypes.c_wchar_p,
            ctypes.POINTER(_DataBlob), ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.POINTER(_DataBlob),
        ]
        function.restype = ctypes.c_int
        success = function(
            ctypes.byref(input_blob),
            "Jane Discord webhook",
            None, None, None,
            0x1,  # CRYPTPROTECT_UI_FORBIDDEN
            ctypes.byref(output_blob),
        )
    else:
        function = crypt32.CryptUnprotectData
        function.argtypes = [
            ctypes.POINTER(_DataBlob), ctypes.c_void_p,
            ctypes.POINTER(_DataBlob), ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.POINTER(_DataBlob),
        ]
        function.restype = ctypes.c_int
        success = function(
            ctypes.byref(input_blob),
            None, None, None, None,
            0x1,  # CRYPTPROTECT_UI_FORBIDDEN
            ctypes.byref(output_blob),
        )

    if not success:
        error_code = ctypes.get_last_error()
        raise OSError(error_code, "Windows could not protect the webhook secret.")

    try:
        return ctypes.string_at(output_blob.pbData, output_blob.cbData)
    finally:
        if output_blob.pbData:
            kernel32.LocalFree.argtypes = [ctypes.c_void_p]
            kernel32.LocalFree.restype = ctypes.c_void_p
            kernel32.LocalFree(ctypes.cast(output_blob.pbData, ctypes.c_void_p))


def protect_webhook_secret(webhook_url: str) -> str:
    """Encrypt a webhook URL for the current Windows user account."""
    normalized = normalize_discord_webhook_url(webhook_url)
    encrypted = _dpapi_transform(normalized.encode("utf-8"), protect=True)
    return "dpapi:" + base64.b64encode(encrypted).decode("ascii")


def unprotect_webhook_secret(stored_value: str) -> str:
    """Decrypt a value created by protect_webhook_secret."""
    value = str(stored_value or "")
    if not value.startswith("dpapi:"):
        raise ValueError("The saved webhook secret is not encrypted.")
    try:
        encrypted = base64.b64decode(value[6:], validate=True)
        decrypted = _dpapi_transform(encrypted, protect=False).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("The saved webhook secret could not be read.") from exc
    return normalize_discord_webhook_url(decrypted)


def normalize_current_server_url(value: str) -> str:
    """Accept a Roblox PlaceId + JobId server-instance join URL."""
    text = str(value or "").strip()
    if not text:
        return ""

    try:
        parsed = urlsplit(text)
        port = parsed.port
        query = parse_qs(parsed.query)
    except ValueError as exc:
        raise ValueError("That Roblox current-server link is not valid.") from exc

    host = (parsed.hostname or "").casefold()
    if (
        parsed.scheme != "https"
        or host not in {"roblox.com", "www.roblox.com"}
        or port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
        or parsed.path.rstrip("/").casefold() != "/games/start"
    ):
        raise ValueError("Use a Roblox HTTPS game-start server link.")

    place_id = query.get("placeId", [""])[0].strip()
    job_id = query.get("jobId", [""])[0].strip()
    if (
        not place_id.isdigit()
        or int(place_id) <= 0
        or not re.fullmatch(
            r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
            job_id,
        )
    ):
        raise ValueError("The Roblox link is missing a valid Place ID or Job ID.")

    query_string = urlencode({
        "placeId": str(int(place_id)),
        "jobId": job_id,
    })
    return urlunsplit(("https", "www.roblox.com", "/games/start", query_string, ""))


def normalize_private_server_url(value: str) -> str:
    """Accept only HTTPS Roblox private-server invite/share links."""
    text = str(value or "").strip()
    if not text:
        return ""

    try:
        parsed = urlsplit(text)
        port = parsed.port
        query = parse_qs(parsed.query)
    except ValueError as exc:
        raise ValueError("That Roblox private-server link is not valid.") from exc

    host = (parsed.hostname or "").casefold()
    if (
        parsed.scheme != "https"
        or host not in {"roblox.com", "www.roblox.com", "web.roblox.com"}
        or port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise ValueError(
            "Use an HTTPS private-server link from www.roblox.com."
        )

    query_by_key = {
        str(key).casefold(): values for key, values in query.items()
    }
    share_code = bool(
        query_by_key.get("code", [""])[0].strip()
    )
    is_share_link = (
        parsed.path.rstrip("/").casefold() == "/share"
        and query_by_key.get("type", [""])[0].casefold() == "server"
        and share_code
    )
    legacy_private_code = bool(
        query_by_key.get("privateserverlinkcode", [""])[0].strip()
    )
    if not (is_share_link or legacy_private_code):
        raise ValueError(
            "Use a Roblox private-server share link, not a public game link."
        )

    return urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, ""))


def _clean_text(value: str, limit: int = 900) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit]


def _normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _slugify_aura_name(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(value or "").casefold())
    return slug.strip("-")


def load_app_icon_bytes() -> bytes | None:
    """Read the bundled anchor logo used in Discord embed footers."""
    try:
        return APP_ICON_PATH.read_bytes() if APP_ICON_PATH.is_file() else None
    except OSError:
        return None


def load_biome_icon_bytes() -> bytes | None:
    """Read the bundled biome thumbnail used in biome notifications."""
    try:
        return BIOME_ICON_PATH.read_bytes() if BIOME_ICON_PATH.is_file() else None
    except OSError:
        return None


def fetch_wiki_biome_metadata(name: str) -> dict:
    """Find a matching biome article and its preview on the current Sol's RNG Wiki."""
    biome_name = str(name or "").strip().upper()
    if biome_name not in BIOME_NAMES:
        biome_name = "NORMAL"

    page_url = BIOME_WIKI_URL
    image_url = STARFALL_PREVIEW_URL if biome_name == "STARFALL" else None
    description = BIOME_DESCRIPTIONS.get(
        biome_name,
        "A Sol's RNG biome has appeared.",
    )

    try:
        index_html = _fetch_wiki_html(BIOME_WIKI_URL)
        index_parser = _WikiHTMLParser()
        index_parser.feed(index_html)
        wanted = _normalized_name(biome_name)
        aliases = {
            "LOST FOREST": ("LOSTFLOREST",),
            "THE RADIANT FOREST": ("RADIANTFOREST",),
            "CYBERSPACE": ("CYBERSPACE", "CYBER SPACE"),
        }
        targets = (wanted,) + aliases.get(biome_name, ())
        for label, href in index_parser.links:
            normalized_label = _normalized_name(label)
            if not any(
                target and (
                    normalized_label == _normalized_name(target)
                    or _normalized_name(target) in normalized_label
                )
                for target in targets
            ):
                continue
            candidate = urljoin(WIKI_BASE_URL, href)
            parsed = urlsplit(candidate)
            if parsed.scheme == "https" and parsed.hostname == "solsrngwiki.com":
                page_url = candidate
                try:
                    article_html = _fetch_wiki_html(page_url)
                    article = parse_wiki_aura_page(
                        biome_name, page_url, article_html
                    )
                    image_url = article.get("image_url") or image_url
                    description = article.get("description") or description
                except (OSError, ValueError, URLError, HTTPError):
                    pass
                break

        if image_url is None:
            for source, alt in index_parser.images:
                normalized_alt = _normalized_name(alt)
                if any(
                    target and _normalized_name(target) in normalized_alt
                    for target in targets
                ):
                    candidate = urljoin(BIOME_WIKI_URL, source)
                    parsed = urlsplit(candidate)
                    if parsed.scheme == "https" and parsed.hostname:
                        image_url = candidate
                        break
    except (OSError, ValueError, URLError, HTTPError):
        pass

    return {
        "name": biome_name,
        "url": page_url,
        "image_url": image_url,
        "description": description,
    }

def build_biome_embed(
    biome_name: str,
    wiki_metadata: dict | None = None,
    *,
    app_icon_attached: bool = False,
    biome_icon_attached: bool = False,
    private_server_url: str | None = None,
    current_server_url: str | None = None,
    timestamp: str | None = None,
) -> dict:
    """Build a biome alert with Jane's icon in Discord's upper-right thumbnail."""
    name = str(biome_name or "UNKNOWN").strip().upper()
    if name not in BIOME_NAMES:
        name = "UNKNOWN"
    wiki = wiki_metadata if isinstance(wiki_metadata, dict) else {}
    footer = {"text": "Abyssal's Biome Detector"}
    if app_icon_attached:
        footer["icon_url"] = "attachment://anchor_icon.png"

    # Keep the user's custom descriptions authoritative over fetched Wiki copy.
    description = BIOME_DESCRIPTIONS.get(name) or wiki.get("description")
    embed = {
        "title": name,
        "description": _clean_text(
            format_biome_description(
                name,
                description or "A new Sol's RNG biome has been detected.",
            ),
            900,
        ),
        "color": 13311,
        "author": {"name": "New Biome Detected..."},
        "footer": footer,
        "thumbnail": {"url": BIOME_ICON_URL},
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    wiki_url = wiki.get("url")
    wiki_image = wiki.get("image_url")
    if wiki_url:
        embed["url"] = wiki_url
    if wiki_image:
        embed["image"] = {"url": wiki_image}

    live_server_url = normalize_current_server_url(current_server_url or "")
    if live_server_url:
        embed["fields"] = [{
            "name": "Current server · best effort",
            "value": f"[Try joining this server]({live_server_url})",
            "inline": False,
        }]
    else:
        server_url = normalize_private_server_url(private_server_url or "")
        if server_url:
            embed["fields"] = [{
                "name": "Private server",
                "value": f"[Join the server]({server_url})",
                "inline": False,
            }]
    return embed


def sample_center_star_rgb(frames, frame_index: int | None) -> list[int] | None:
    """Return the detected center-star RGB color from the selected preview frame."""
    if not isinstance(frames, (list, tuple)) or frame_index is None:
        return None
    try:
        frame = frames[int(frame_index)]
    except (IndexError, TypeError, ValueError):
        return None
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    if frame.ndim == 2:
        rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    elif frame.ndim == 3 and frame.shape[2] >= 3:
        rgb = frame[:, :, :3]
    else:
        return None
    quality = detect_center_star_color(rgb)
    color = quality.get("rgb") if quality.get("detected") else None
    if not isinstance(color, (list, tuple, np.ndarray)) or len(color) < 3:
        return None
    try:
        return [max(0, min(255, int(round(float(value))))) for value in color[:3]]
    except (TypeError, ValueError, OverflowError):
        return None


def _discord_color_from_rgb(rgb) -> int:
    """Convert an RGB triplet to Discord's integer embed color."""
    if not isinstance(rgb, (list, tuple, np.ndarray)) or len(rgb) < 3:
        return 0xFFFFFF
    try:
        red, green, blue = (
            max(0, min(255, int(round(float(value))))) for value in rgb[:3]
        )
    except (TypeError, ValueError, OverflowError):
        return 0xFFFFFF
    return (red << 16) | (green << 8) | blue

class _WikiHTMLParser(HTMLParser):
    """Small standard-library parser for the wiki index and article metadata."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.links: list[tuple[str, str]] = []
        self.images: list[tuple[str, str]] = []
        self.paragraphs: list[str] = []
        self.all_text: list[str] = []
        self._anchor_href = None
        self._anchor_text: list[str] = []
        self._paragraph_depth = 0
        self._paragraph_text: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "meta":
            key = (
                attrs.get("property")
                or attrs.get("name")
                or attrs.get("itemprop")
                or ""
            ).casefold()
            content = attrs.get("content") or ""
            if key and content:
                self.meta[key] = content.strip()
        elif tag == "a":
            self._anchor_href = attrs.get("href")
            self._anchor_text = []
        elif tag == "img":
            source = attrs.get("src") or attrs.get("data-src") or ""
            alt = attrs.get("alt") or ""
            if source:
                self.images.append((source, alt))
        elif tag == "p":
            self._paragraph_depth += 1
            if self._paragraph_depth == 1:
                self._paragraph_text = []

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg") and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "a" and self._anchor_href is not None:
            label = _clean_text(" ".join(self._anchor_text), 180)
            if label:
                self.links.append((label, self._anchor_href))
            self._anchor_href = None
            self._anchor_text = []
        elif tag == "p" and self._paragraph_depth:
            self._paragraph_depth -= 1
            if self._paragraph_depth == 0:
                paragraph = _clean_text(" ".join(self._paragraph_text), 1400)
                if paragraph:
                    self.paragraphs.append(paragraph)

    def handle_data(self, data):
        if self._skip_depth:
            return
        text = _clean_text(data, 2000)
        if not text:
            return
        self.all_text.append(text)
        if self._anchor_href is not None:
            self._anchor_text.append(text)
        if self._paragraph_depth:
            self._paragraph_text.append(text)


def parse_wiki_aura_page(name: str, page_url: str, html: str) -> dict:
    """Extract public preview image, collection description and article URL."""
    parser = _WikiHTMLParser()
    parser.feed(str(html or ""))

    image = (
        parser.meta.get("og:image")
        or parser.meta.get("twitter:image")
        or parser.meta.get("image")
    )
    if not image:
        normalized = _normalized_name(name)
        for source, alt in parser.images:
            if normalized and normalized in _normalized_name(alt):
                image = source
                break
    if image:
        image = urljoin(page_url, image)
        if urlsplit(image).scheme not in ("http", "https"):
            image = None

    description = (
        parser.meta.get("og:description")
        or parser.meta.get("description")
        or parser.meta.get("twitter:description")
        or ""
    )
    if not description:
        description = next(
            (
                paragraph for paragraph in parser.paragraphs
                if len(paragraph) >= 35
                and "click on an image" not in paragraph.casefold()
            ),
            "",
        )

    page_text = " ".join(parser.all_text)
    rarity_match = re.search(
        r"(?:1\s*(?:in|/)\s*)([\d][\d,._ ]{1,18})",
        page_text,
        flags=re.IGNORECASE,
    )
    rarity = None
    if rarity_match:
        digits = re.sub(r"\D", "", rarity_match.group(1))
        if digits:
            rarity = int(digits)

    return {
        "name": _clean_text(name, 100),
        "url": page_url,
        "image_url": image,
        "description": _clean_text(description, 900) or None,
        "rarity": rarity,
    }


def _fetch_wiki_html(url: str, timeout: float = 5.0) -> str:
    request = Request(
        url,
        headers={
            "User-Agent": WIKI_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    with build_opener(HTTPRedirectHandler()).open(request, timeout=timeout) as response:
        body = response.read(3_000_001)
    if len(body) > 3_000_000:
        raise ValueError("Wiki response was too large.")
    return body.decode("utf-8", errors="replace")


def fetch_wiki_aura_metadata(name: str) -> dict | None:
    """Find an aura article from the wiki index and read its public metadata."""
    aura_name = _clean_text(name, 100)
    if not aura_name:
        return None

    page_url = None
    try:
        index_html = _fetch_wiki_html(WIKI_AURAS_INDEX_URL)
        index_parser = _WikiHTMLParser()
        index_parser.feed(index_html)
        wanted = _normalized_name(aura_name)
        for label, href in index_parser.links:
            if _normalized_name(label) == wanted:
                candidate = urljoin(WIKI_BASE_URL, href)
                parsed = urlsplit(candidate)
                if parsed.scheme == "https" and parsed.hostname == "solsrngwiki.com":
                    page_url = candidate
                    break
    except (OSError, ValueError, URLError, HTTPError):
        page_url = None

    if page_url is None:
        page_url = f"{WIKI_BASE_URL}/wiki/{_slugify_aura_name(aura_name)}/"

    try:
        article_html = _fetch_wiki_html(page_url)
    except (OSError, ValueError, URLError, HTTPError):
        return None

    # Keep the resolved article URL even when the page has no preview image
    # or description, so the aura title and details dialog can still link to it.
    return parse_wiki_aura_page(aura_name, page_url, article_html)


def fetch_wiki_aura_details(name: str) -> dict:
    """Fetch aura metadata and its optional preview image for the session dialog."""
    aura_name = _clean_text(name, 100) or "Unknown aura"
    metadata = fetch_wiki_aura_metadata(aura_name)
    if metadata is None:
        metadata = {
            "name": aura_name,
            "url": f"{WIKI_BASE_URL}/wiki/{_slugify_aura_name(aura_name)}/",
            "image_url": None,
            "description": None,
            "rarity": None,
        }

    image_bytes = None
    image_url = metadata.get("image_url")
    if image_url:
        parsed = urlsplit(str(image_url))
        if parsed.scheme == "https" and parsed.hostname:
            try:
                request = Request(
                    image_url,
                    headers={"User-Agent": WIKI_USER_AGENT},
                )
                with build_opener(HTTPRedirectHandler()).open(
                    request, timeout=5.0
                ) as response:
                    data = response.read(8_000_001)
                if 0 < len(data) <= 8_000_000:
                    image_bytes = data
            except (OSError, ValueError, URLError, HTTPError):
                image_bytes = None

    metadata["image_bytes"] = image_bytes
    return metadata


def select_best_star_preview(frames) -> tuple[bytes | None, int | None]:
    """Select and crop the clearest centered star frame for a Discord attachment."""
    if not isinstance(frames, (list, tuple)) or not frames:
        return None, None

    best_score = -1.0
    best_crop = None
    best_index = None
    stride = max(1, len(frames) // 48)

    for frame_index in range(0, len(frames), stride):
        frame = frames[frame_index]
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            continue
        if frame.ndim == 2:
            rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.ndim == 3 and frame.shape[2] >= 3:
            rgb = frame[:, :, :3]
        else:
            continue

        quality = detect_center_star_color(rgb)
        if not quality.get("detected"):
            continue
        coverage = float(quality.get("coverage") or 0.0)
        contrast = float(quality.get("contrast") or 0.0)
        score = coverage * 0.70 + min(255.0, max(0.0, contrast)) / 255.0 * 0.30
        if score <= best_score:
            continue

        height, width = rgb.shape[:2]
        side = max(24, min(min(height, width), int(round(min(height, width) * 0.70))))
        center_x, center_y = width // 2, height // 2
        left = max(0, center_x - side // 2)
        top = max(0, center_y - side // 2)
        crop = np.ascontiguousarray(rgb[
            top:min(height, top + side),
            left:min(width, left + side),
        ])
        if crop.size == 0:
            continue
        best_crop = crop
        best_score = score
        best_index = frame_index

    if best_crop is None:
        return None, None
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(best_crop, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 90],
    )
    if not ok:
        return None, None
    return encoded.tobytes(), best_index


def build_aura_embed(
    aura: dict,
    wiki_metadata: dict | None = None,
    *,
    star_attached: bool = False,
    star_rgb: list[int] | tuple[int, ...] | None = None,
    app_icon_attached: bool = False,
    session_count: int | None = None,
) -> dict:
    """Build a Discord embed for one recognized aura."""
    aura = aura if isinstance(aura, dict) else {}
    wiki = wiki_metadata if isinstance(wiki_metadata, dict) else {}
    name = _clean_text(aura.get("name") or "Unknown aura", 200)
    is_unknown_aura = name.casefold() in {"unknown", "unknown aura"}
    tier = _clean_text(aura.get("tier") or "", 80)
    rarity = aura.get("rarity") or wiki.get("rarity")
    rarity_text = None
    try:
        if rarity is not None:
            rarity_text = f"1 in {int(rarity):,}"
    except (TypeError, ValueError, OverflowError):
        rarity_text = _clean_text(rarity, 80) or None

    fields = []
    if tier:
        fields.append({"name": "Tier", "value": tier, "inline": True})
    if rarity_text:
        fields.append({"name": "Rarity", "value": rarity_text, "inline": True})
    if session_count is not None:
        fields.append({
            "name": "Session copies",
            "value": f"x{max(1, int(session_count))}",
            "inline": True,
        })

    description = (
        "Jane detected an aura reveal, but no local reference data matched it."
        if is_unknown_aura
        else (
            _AURA_DESCRIPTION_OVERRIDES.get(_normalized_name(name))
            or _clean_text(wiki.get("description"), 900)
        )
    )
    wiki_url = wiki.get("url")
    wiki_image = wiki.get("image_url")
    footer = {"text": "Abyssal's Aura Detector"}
    if app_icon_attached:
        footer["icon_url"] = "attachment://anchor_icon.png"
    embed = {
        "title": f"You've obtained {name}!",
        "description": description or "A new aura was recognized by Jane.",
        "color": _discord_color_from_rgb(star_rgb),
        "fields": fields,
        "footer": footer,
    }
    # Discord makes an embed title clickable when the embed has a top-level URL.
    if wiki_url:
        embed["url"] = wiki_url
    # The Wiki's aura demonstration is the main image; Jane's capture is the thumbnail.
    if wiki_image:
        embed["image"] = {"url": wiki_image}
    if star_attached:
        embed["thumbnail"] = {"url": "attachment://jane-star-preview.jpg"}
    if not description and wiki_url:
        embed["description"] = f"[View {name} on the Sol's RNG Wiki]({wiki_url})"
    elif not description and wiki_image:
        embed["description"] = f"Preview from the [Sol's RNG Wiki]({wiki_url or WIKI_BASE_URL})."
    return embed


def build_test_embed(app_icon_attached: bool = False) -> dict:
    footer = {"text": "Abyssal's Aura Detector"}
    if app_icon_attached:
        footer["icon_url"] = "attachment://anchor_icon.png"
    return {
        "title": "Jane webhook test",
        "description": "Discord notifications are connected. Jane can now report recognized auras here.",
        "color": 0xFFFFFF,
        "footer": footer,
    }



def build_multipart_body(
    payload: dict,
    image_bytes: bytes | None = None,
    extra_files: dict[str, bytes] | None = None,
) -> tuple[bytes, str]:
    """Build Discord's payload_json and multipart file upload request."""
    boundary = "----JaneWebhook" + uuid.uuid4().hex
    files = []
    if image_bytes:
        files.append(("jane-star-preview.jpg", bytes(image_bytes), "image/jpeg"))
    for filename, data in (extra_files or {}).items():
        safe_name = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
        if not safe_name or not data:
            continue
        content_type = "image/png" if safe_name.casefold().endswith(".png") else "application/octet-stream"
        files.append((safe_name, bytes(data), content_type))

    pieces = [
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="payload_json"\r\n'
        "Content-Type: application/json\r\n\r\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + "\r\n"
    ]
    body = "".join(pieces).encode("utf-8")
    for index, (filename, data, content_type) in enumerate(files):
        file_part = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files[{index}]"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
        body += file_part + data + b"\r\n"
    body += f"--{boundary}--\r\n".encode("ascii")
    return body, f"multipart/form-data; boundary={boundary}"




class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward the webhook token in the URL to another host.
        return None


def post_discord_webhook(
    webhook_url: str,
    payload: dict,
    image_bytes: bytes | None = None,
    timeout: float = 10.0,
    extra_files: dict[str, bytes] | None = None,
) -> None:
    """Send a Discord webhook request without following redirects or leaking its URL."""
    endpoint = normalize_discord_webhook_url(webhook_url)
    if image_bytes or extra_files:
        body, content_type = build_multipart_body(
            payload, image_bytes, extra_files=extra_files
        )
    else:
        body = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        content_type = "application/json"

    request = Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": content_type,
            "User-Agent": "JaneSolRNGCompanion/1.0",
        },
        method="POST",
    )
    try:
        opener = build_opener(_NoRedirectHandler())
        with opener.open(request, timeout=timeout) as response:
            status = int(getattr(response, "status", 200))
            if status >= 400:
                raise RuntimeError(f"Discord returned HTTP {status}.")
    except HTTPError as exc:
        # HTTPError.__str__ includes the webhook URL/token; never expose it.
        raise RuntimeError(f"Discord returned HTTP {exc.code}.") from None
    except URLError:
        raise RuntimeError(
            "Could not reach Discord. Check the internet connection and webhook."
        ) from None


def send_test_notification(webhook_url: str) -> dict:
    icon_bytes = load_app_icon_bytes()
    post_discord_webhook(
        webhook_url,
        {"embeds": [build_test_embed(app_icon_attached=bool(icon_bytes))]},
        extra_files={"anchor_icon.png": icon_bytes} if icon_bytes else None,
    )
    return {"test": True, "app_icon_attached": bool(icon_bytes)}


def send_biome_notification(
    webhook_url: str,
    biome_name: str,
    *,
    mention: str | None = None,
    private_server_url: str | None = None,
    current_server_url: str | None = None,
) -> dict:
    """Post a biome alert with optional ping and current-server link."""
    name = str(biome_name or "UNKNOWN").strip().upper()
    if name == "NORMAL" or name not in BIOME_NAMES:
        return {"biome": name or "UNKNOWN", "skipped": True}

    metadata = fetch_wiki_biome_metadata(name)
    app_icon = load_app_icon_bytes()
    embed = build_biome_embed(
        name,
        metadata,
        app_icon_attached=bool(app_icon),
        private_server_url=private_server_url,
        current_server_url=current_server_url,
    )
    payload = {"embeds": [embed]}
    mention_text = _clean_text(mention or "", 160)
    if mention_text:
        payload["content"] = mention_text
        payload["allowed_mentions"] = {
            "parse": ["everyone", "roles", "users"]
        }

    extra_files = {"anchor_icon.png": app_icon} if app_icon else None
    post_discord_webhook(
        webhook_url,
        payload,
        extra_files=extra_files,
    )
    return {
        "biome": name,
        "wiki_preview_attached": bool(metadata.get("image_url")),
        "app_icon_attached": bool(app_icon),
        "biome_icon_attached": True,
        "mention_included": bool(mention_text),
        "private_server_included": bool(
            embed.get("fields")
            and embed["fields"][0].get("name") == "Private server"
        ),
        "current_server_included": bool(
            embed.get("fields")
            and embed["fields"][0].get("name") == "Current server · best effort"
        ),
    }


def send_aura_notification(
    webhook_url: str,
    aura: dict,
    frames,
    session_count: int | None = None,
) -> dict:
    """Fetch optional wiki metadata, select a best star frame and post the embed."""
    result = dict(aura or {})
    aura_name = str(result.get("name") or "").strip()
    is_unknown_aura = aura_name.casefold() in {"unknown", "unknown aura"}
    metadata = (
        None if is_unknown_aura
        else fetch_wiki_aura_metadata(aura_name)
    )
    image_bytes, frame_index = select_best_star_preview(frames)
    star_rgb = sample_center_star_rgb(frames, frame_index)
    icon_bytes = load_app_icon_bytes()
    embed = build_aura_embed(
        result,
        metadata,
        star_attached=bool(image_bytes),
        star_rgb=star_rgb,
        app_icon_attached=bool(icon_bytes),
        session_count=session_count,
    )
    post_discord_webhook(
        webhook_url,
        {"embeds": [embed]},
        image_bytes=image_bytes,
        extra_files={"anchor_icon.png": icon_bytes} if icon_bytes else None,
    )
    return {
        "aura_name": _clean_text(result.get("name") or "Unknown aura", 100),
        "wiki_found": bool(metadata),
        "star_image_attached": bool(image_bytes),
        "star_frame_index": frame_index,
        "star_rgb": star_rgb,
        "app_icon_attached": bool(icon_bytes),
    }
