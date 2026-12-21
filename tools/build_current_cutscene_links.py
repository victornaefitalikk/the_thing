#!/usr/bin/env python3
"""Build a cutscene list for currently obtainable high-tier Sol's RNG auras.

The current aura index is the source of truth for membership. Only entries in
MYTHIC, EXALTED, GLORIOUS, CHALLENGED and CHALLENGED+ are included.

Cutscene URLs are first matched against all_cutscene_links.txt. Unresolved auras
are then checked on their own wiki pages: Current Cutscene is preferred, with
Opening Cutscene as the fallback. Generic placeholders and ambiguous page links
remain unresolved; manual overrides can be supplied in cutscene_link_overrides.json.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import sys
import time
import unicodedata
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, unquote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WIKI_URL = "https://sol-rng.fandom.com/wiki/Auras"
DEFAULT_SOURCE_LINKS = ROOT / "all_cutscene_links.txt"
DEFAULT_OUTPUT = ROOT / "current_cutscene_links.txt"
DEFAULT_REPORT = ROOT / "current_cutscene_link_report.json"
DEFAULT_OVERRIDES = ROOT / "cutscene_link_overrides.json"

TARGET_TIERS = ("MYTHIC", "EXALTED", "GLORIOUS", "CHALLENGED", "CHALLENGED+")
USER_AGENT = "JaneSolRNGCompanion/1.0 (current cutscene list builder)"
MAX_PAGE_BYTES = 5_000_000

# These are file-name decorations, not part of the aura's name.
FILE_MARKERS = {
    "cutscene", "cutscenes", "opening", "intro", "video", "clip", "cs",
    "new", "newest", "current", "latest", "fixed", "fix", "rework",
    "reworked", "afterework", "better", "quality", "global", "effect",
    "cutsene", "cutscener", "era", "actually", "but",
    "leak", "short", "placeholder", "actuallyfixed", "orig", "original",
    "with", "collection", "collect", "coll",
}
GENERIC_CUTSCENE_NAMES = {"cutscene", "cutscene3star", "playercutscene", "showcutscene", "whitestar", "genericcutscene", "defaultcutscene", "testcutscene"}
NON_AURA_ARTICLE_SLUGS = {"biomes", "oblivion_potion", "eden_(npc)"}

IGNORED_ANCHOR_LABELS = {
    "click on an image of an aura to view its associated article",
    "edit", "read more", "view source",
}


def clean_heading(value: str) -> str:
    value = re.sub(r"\[[^\]]*\]", " ", value)
    value = re.sub(r"\bedit\b", " ", value, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", value).strip().upper()


def tier_from_heading(value: str) -> str | None:
    heading = clean_heading(value)
    for tier in TARGET_TIERS:
        if heading == tier or heading == f"{tier} AURAS":
            return tier
    return None


def normalize_name(value: str, *, filename: bool = False) -> str:
    """Normalize names across snake_case, kebab-case and fused CamelCase filenames."""
    text = str(value or "")
    if filename:
        text = re.sub(r"\.(?:mp4|webm|mov)$", "", text, flags=re.IGNORECASE)

    text = text.replace("’", "'")
    # Treat possessives as the aura name itself (Faith's -> Faith).
    text = re.sub(r"(?<=[A-Za-z0-9])'s(?=$|[^A-Za-z0-9])", "", text, flags=re.IGNORECASE)
    # Split fused CamelCase and version tags before removing file decorations.
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    text = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", text)

    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    tokens = re.findall(r"[a-z0-9]+", text.casefold())

    result: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in {"eon", "era"}:
            index += 1
            # Eon/era versions may be written as Eon1, Eon 1.32 or Era 7.
            while index < len(tokens) and tokens[index].isdigit():
                index += 1
            continue
        if token in FILE_MARKERS or re.fullmatch(r"v\d+", token):
            index += 1
            continue
        result.append(token)
        index += 1

    normalized = "".join(result)
    # Some older filenames use lowercase fused decorations (for example,
    # Stargazeropening or Newglitchcutscene) that CamelCase splitting cannot see.
    fused_suffixes = (
        "cutscenes", "cutscene", "cutsene", "cutscener", "opening",
        "placeholder", "reworked", "rework", "fixed", "latest",
        "current", "newest", "intro", "video", "clip", "original",
        "orig", "cs",
    )
    fused_prefixes = ("placeholder", "newest", "current", "latest", "original", "orig", "new")
    changed = True
    while normalized and changed:
        changed = False
        for marker in fused_suffixes:
            if normalized.endswith(marker) and len(normalized) > len(marker):
                normalized = normalized[:-len(marker)]
                changed = True
                break
        if changed:
            continue
        for marker in fused_prefixes:
            if normalized.startswith(marker) and len(normalized) > len(marker):
                normalized = normalized[len(marker):]
                changed = True
                break
    return normalized


def is_generic_placeholder(candidate: dict) -> bool:
    """Reject generic/template videos even when their filename resembles an aura."""
    label = str(candidate.get("label") or "")
    compact = re.sub(r"[^a-z0-9]+", "", label.casefold())
    return (
        compact in GENERIC_CUTSCENE_NAMES
        or any(marker in compact for marker in (
            "placeholder", "whitestar", "genericstar", "genericcutscene",
            "defaultcutscene", "testcutscene",
        ))
    )

class AuraTierParser(HTMLParser):
    """Collect aura article links while inside the five requested tier sections."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.auras: list[dict] = []
        self.seen_tiers: set[str] = set()
        self.current_tier: str | None = None
        self.tier_heading_level: int | None = None
        self.heading_tag: str | None = None
        self.heading_level: int | None = None
        self.heading_parts: list[str] = []
        self.anchor: dict | None = None
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        attrs_dict = dict(attrs)
        if tag in ("script", "style", "noscript", "svg"):
            self.skip_depth += 1
            return
        if self.skip_depth:
            return

        if re.fullmatch(r"h[1-6]", tag):
            self.heading_tag = tag
            self.heading_level = int(tag[1])
            self.heading_parts = []

        # MediaWiki/Fandom often stores the section name on a nested span ID
        # (for example <span id="MYTHIC">), not only as heading text.
        raw_id = unquote(str(attrs_dict.get("id") or "")).replace("_", " ")
        id_tier = tier_from_heading(raw_id) if raw_id else None
        if id_tier:
            self.current_tier = id_tier
            self.tier_heading_level = self.heading_level or 3
            self.seen_tiers.add(id_tier)

        if re.fullmatch(r"h[1-6]", tag):
            return

        if tag == "a":
            if self.anchor is not None:
                self._finish_anchor()
            self.anchor = {
                "href": attrs_dict.get("href") or "",
                "title": attrs_dict.get("title") or "",
                "text": [],
                "alt": [],
                "has_image": False,
            }
            return

        if tag == "img" and self.anchor is not None:
            self.anchor["has_image"] = True
            alt = attrs_dict.get("alt") or attrs_dict.get("title") or ""
            if alt:
                self.anchor["alt"].append(alt)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript", "svg") and self.skip_depth:
            self.skip_depth -= 1
            return
        if self.skip_depth:
            return

        if self.heading_tag == tag and self.heading_tag:
            self._finish_heading()
            self.heading_tag = None
            self.heading_level = None
            self.heading_parts = []
            return

        if tag == "a" and self.anchor is not None:
            self._finish_anchor()

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if self.heading_tag:
            self.heading_parts.append(data)
        if self.anchor is not None:
            self.anchor["text"].append(data)

    def _finish_heading(self) -> None:
        text = " ".join(self.heading_parts)
        tier = tier_from_heading(text)
        level = self.heading_level or 6

        if tier:
            self.current_tier = tier
            self.tier_heading_level = level
            self.seen_tiers.add(tier)
        elif (
            self.current_tier is not None
            and self.tier_heading_level is not None
            and level <= self.tier_heading_level
        ):
            self.current_tier = None
            self.tier_heading_level = None

    def _finish_anchor(self) -> None:
        anchor = self.anchor
        self.anchor = None
        if not anchor or not self.current_tier:
            return

        # The tier sections contain explanatory links to biomes, NPCs and
        # other pages. Aura entries are image cards; plain text links are not
        # reliable evidence that the linked page is an aura.
        if not anchor.get("has_image"):
            return

        href = str(anchor.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            return
        if "/wiki/" not in urlsplit(href).path:
            return
        slug = unquote(urlsplit(href).path.rsplit("/", 1)[-1]).casefold()
        if slug in NON_AURA_ARTICLE_SLUGS:
            return

        text = re.sub(r"\s+", " ", " ".join(anchor["text"])).strip()
        # Prefer the linked article title, then image alt text, then link text.
        label = anchor.get("title", "").strip() or " ".join(anchor["alt"]).strip() or text
        label = re.sub(r"\s+", " ", label).strip()
        if not label or label.casefold() in IGNORED_ANCHOR_LABELS:
            return
        label = re.sub(r"\([^)]*\)", " ", label)
        label = re.sub(r"\b1\s*(?:/|in)\s*[\d,._]+", " ", label, flags=re.IGNORECASE)
        label = re.split(
            r"\b(?:obtainable|obtained)\s+(?:after|through)\b",
            label,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        label = re.sub(r"\s+", " ", label).strip(" |·,:;.-")
        if not label or len(label) > 100:
            return

        self.auras.append({
            "name": label,
            "tier": self.current_tier,
            "article_url": href,
        })


def find_librewolf_binary() -> Path | None:
    """Find a standard Windows LibreWolf installation."""
    found = shutil.which("librewolf") or shutil.which("librewolf.exe")
    if found:
        return Path(found)

    candidates = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "LibreWolf" / "librewolf.exe",
    ]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def create_browser(browser_name: str):
    """Start a visible browser so Fandom can complete its browser checks."""
    try:
        from selenium import webdriver
    except ImportError as error:
        raise RuntimeError(
            "Selenium is required to read Fandom. Run: "
            "py -m pip install -r requirements-download.txt"
        ) from error

    choices = ["librewolf", "firefox", "chrome", "edge"] if browser_name == "auto" else [browser_name]
    errors: list[str] = []

    for choice in choices:
        try:
            if choice in ("librewolf", "firefox"):
                options = webdriver.FirefoxOptions()
                if choice == "librewolf":
                    binary = find_librewolf_binary()
                    if binary is None:
                        raise FileNotFoundError("LibreWolf was not found in a standard Windows install location.")
                    options.binary_location = str(binary)
                options.page_load_strategy = "eager"
                driver = webdriver.Firefox(options=options)
            elif choice == "chrome":
                options = webdriver.ChromeOptions()
                options.page_load_strategy = "eager"
                driver = webdriver.Chrome(options=options)
            elif choice == "edge":
                options = webdriver.EdgeOptions()
                options.page_load_strategy = "eager"
                driver = webdriver.Edge(options=options)
            else:
                raise ValueError(f"Unsupported browser: {choice}")

            driver.set_page_load_timeout(60)
            return driver, choice
        except Exception as error:
            errors.append(f"{choice}: {error}")

    details = "\n".join(f"  - {item}" for item in errors)
    raise RuntimeError(
        "Could not start a supported browser. Install LibreWolf, Firefox, Chrome, or Edge.\n"
        f"{details}"
    )


def wait_for_fandom_verification(driver, context: str) -> None:
    """Pause until a visible Fandom/Cloudflare human-verification page is cleared.

    This wait is intentionally not time-limited. Previously, the short article
    timeout let the builder mistake a verification screen for a missing page.
    Press Ctrl+C in the terminal to cancel while the browser is waiting.
    """
    script = r"""
        const title = (document.title || "").toLowerCase();
        const body = (document.body?.innerText || "").toLowerCase().slice(0, 5000);
        const url = (location.href || "").toLowerCase();
        const phrases = [
            "just a moment",
            "checking your browser",
            "verify you are human",
            "verify that you are human",
            "performing security verification",
            "please wait while we verify",
            "complete the security check",
            "additional verification is required",
            "attention required! | cloudflare"
        ];
        const isVisible = element => {
            if (!element) return false;
            const style = window.getComputedStyle(element);
            return style.display !== "none" &&
                   style.visibility !== "hidden" &&
                   element.getClientRects().length > 0;
        };
        const challengeFrame = Array.from(document.querySelectorAll("iframe"))
            .some(frame => {
                const value = ((frame.title || "") + " " + (frame.src || "")).toLowerCase();
                return isVisible(frame) &&
                       (value.includes("challenge") ||
                        value.includes("turnstile") ||
                        value.includes("captcha"));
            });
        const challengeElement = Array.from(document.querySelectorAll(
            "#challenge-form, .cf-challenge, [data-testid='challenge-page'], " +
            "[aria-label*='verification' i]"
        )).some(isVisible);
        return {
            active: phrases.some(phrase => title.includes(phrase) || body.includes(phrase)) ||
                    url.includes("/cdn-cgi/challenge") ||
                    challengeFrame || challengeElement,
            title: document.title || "(loading page)",
            url: location.href || ""
        };
    """
    waiting = False
    consecutive_errors = 0
    while True:
        try:
            state = driver.execute_script(script)
            consecutive_errors = 0
        except Exception as error:
            consecutive_errors += 1
            if consecutive_errors >= 10:
                raise RuntimeError(
                    f"Browser became unavailable while waiting for Fandom verification "
                    f"({context}): {error}"
                ) from error
            time.sleep(1)
            continue

        if not isinstance(state, dict) or not state.get("active"):
            if waiting:
                print(
                    f"Fandom verification cleared ({context}); resuming automatically.",
                    flush=True,
                )
            return

        if not waiting:
            print(
                f"\nFandom human verification required ({context}). "
                "Complete the check in the open browser window. "
                "The script will resume automatically when the page clears; "
                "press Ctrl+C here to cancel.\n",
                flush=True,
            )
            waiting = True
        time.sleep(1)


def fetch_page(url: str, timeout: float, browser_name: str) -> str:
    """Read the rendered Fandom page with Selenium rather than direct HTTP.

    Fandom may return HTTP 403 to plain Python requests. A visible browser can
    complete the normal site verification and expose the rendered page HTML.
    """
    driver = None
    try:
        driver, selected_browser = create_browser(browser_name)
        print(f"Opening {url} in {selected_browser}...", flush=True)
        print("If Fandom displays a verification page, complete it in the browser window.", flush=True)

        try:
            driver.get(url)
        except Exception:
            # A page-load timeout can occur while the document is still rendering.
            pass

        wait_for_fandom_verification(driver, "the Auras index")
        deadline = time.monotonic() + timeout
        last_message = None
        while time.monotonic() < deadline:
            try:
                html = driver.page_source or ""
                parser = AuraTierParser()
                parser.feed(html)
                found = parser.seen_tiers
                if all(tier in found for tier in TARGET_TIERS):
                    if len(html.encode("utf-8", errors="replace")) > MAX_PAGE_BYTES:
                        raise ValueError(f"Wiki page exceeded {MAX_PAGE_BYTES:,} bytes.")
                    counts = {tier: sum(1 for item in parser.auras if item["tier"] == tier) for tier in TARGET_TIERS}
                    print(f"Fandom page loaded; detected tier sections. Aura links by tier: {counts}", flush=True)
                    return html

                title = driver.title or "(loading page)"
                body = driver.execute_script(
                    "return (document.body && document.body.innerText || '').slice(0, 1200);"
                )
                combined = f"{title} {body}".casefold()
                if any(phrase in combined for phrase in (
                    "just a moment",
                    "checking your browser",
                    "verify you are human",
                    "verify that you are human",
                    "performing security verification",
                    "please wait while we verify",
                    "complete the security check",
                    "additional verification is required",
                )):
                    wait_for_fandom_verification(driver, "the Auras index")
                    # Give the verified article a fresh render window; the
                    # original timeout must not expire during human verification.
                    deadline = time.monotonic() + timeout
                    last_message = None
                    continue
                elif "403" in title.casefold() or "forbidden" in combined[:500]:
                    message = "Fandom returned a forbidden page in the browser; waiting for it to clear."
                else:
                    present = ", ".join(tier for tier in TARGET_TIERS if tier in found) or "none yet"
                    message = f"Waiting for the aura sections to render (found: {present})."

                if message != last_message:
                    print(message, flush=True)
                    last_message = message
            except ValueError:
                raise
            except Exception as error:
                message = f"Waiting for the browser page to finish loading ({error})."
                if message != last_message:
                    print(message)
                    last_message = message
            time.sleep(1)

        try:
            title = driver.title or "(no page title)"
        except Exception:
            title = "(browser unavailable)"
        raise RuntimeError(
            f"Fandom did not expose all five requested aura sections within {timeout:.0f} seconds "
            f"(browser title: {title}; current URL: {getattr(driver, 'current_url', '(unknown)')}). "
            "No output files were replaced. Check whether the browser shows a verification page "
            "or whether it was redirected away from the Auras article."
        )
    finally:
        if driver is not None:
            try:
                driver.quit()
            except Exception:
                pass


def read_wiki_auras(html: str, page_url: str) -> list[dict]:
    parser = AuraTierParser()
    parser.feed(html)
    found_tiers = {item["tier"] for item in parser.auras}
    missing_tiers = [tier for tier in TARGET_TIERS if tier not in found_tiers]
    if missing_tiers:
        raise RuntimeError(
            "Could not find aura links in these wiki sections: "
            + ", ".join(missing_tiers)
            + ". The page layout may have changed; no output files were replaced."
        )

    unique: dict[tuple[str, str], dict] = {}
    for item in parser.auras:
        key = (item["tier"], normalize_name(item["name"]))
        if not key[1]:
            continue
        item["article_url"] = urljoin(page_url, item["article_url"])
        path_parts = [part for part in urlsplit(item["article_url"]).path.split("/") if part]
        item["article_slug"] = unquote(path_parts[-1]) if path_parts else ""
        unique.setdefault(key, item)

    return sorted(
        unique.values(),
        key=lambda item: (TARGET_TIERS.index(item["tier"]), item["name"].casefold()),
    )


def read_cutscene_links(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Cutscene source file not found: {path}")

    entries: list[dict] = []
    pending_label = ""
    seen_urls: set[str] = set()
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            pending_label = line[1:].strip()
            continue
        if not line.lower().startswith(("https://", "http://")):
            print(f"[WARN] Ignoring non-URL line {line_number}: {line}")
            continue
        if line in seen_urls:
            pending_label = ""
            continue
        seen_urls.add(line)
        label = pending_label or Path(unquote(urlsplit(line).path)).name
        label = re.sub(r"\.(?:mp4|webm|mov)$", "", label, flags=re.IGNORECASE)
        query = parse_qs(urlsplit(line).query)
        cb_values = query.get("cb", [])
        timestamp = 0
        if cb_values and cb_values[0].isdigit():
            timestamp = int(cb_values[0])
        entries.append({
            "label": label,
            "url": line,
            "normalized": normalize_name(label, filename=True),
            "revision_timestamp": timestamp,
        })
        pending_label = ""
    return entries


def load_overrides(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read override file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("Override file must be a JSON object mapping aura names to cutscene labels.")
    return {str(key): str(value) for key, value in data.items()}


def choose_candidate(
    aura: dict,
    candidates: list[dict],
    overrides: dict[str, str],
    all_links: list[dict],
) -> tuple[dict | None, str]:
    override_value = next(
        (
            value for key, value in overrides.items()
            if normalize_name(key) == normalize_name(aura["name"])
        ),
        None,
    )
    if override_value is not None and override_value.strip():
        if override_value.strip().casefold() in {"skip", "none", "exclude"}:
            return None, "manual_skip"

        raw_wanted = re.sub(r"\.(?:mp4|webm|mov)$", "", override_value.strip(), flags=re.IGNORECASE).casefold()
        wanted = normalize_name(override_value, filename=True)
        exact_matches = [
            candidate for candidate in all_links
            if candidate["label"].casefold() == raw_wanted
        ]
        normalized_matches = [
            candidate for candidate in all_links
            if wanted and wanted in {
                normalize_name(candidate["label"], filename=True),
                normalize_name(Path(unquote(urlsplit(candidate["url"]).path)).name, filename=True),
            }
        ]
        matches = exact_matches or normalized_matches
        # A manual override must still identify one concrete file, not a generic
        # placeholder or an arbitrary first item from a collision.
        unique_matches = {item["url"]: item for item in matches}
        if len(unique_matches) > 1:
            raise RuntimeError(
                f"Override for {aura['name']!r} matches multiple files: {override_value!r}. "
                "Use the complete cutscene label from all_cutscene_links.txt."
            )
        selected = next(iter(unique_matches.values()), None)
        if selected is None:
            raise RuntimeError(
                f"Override for {aura['name']!r} does not match a cutscene label: {override_value!r}"
            )
        if is_generic_placeholder(selected):
            raise RuntimeError(
                f"Override for {aura['name']!r} points to a generic placeholder: "
                f"{selected['label']!r}. Choose a real aura cutscene or use 'skip'."
            )
        return selected, "manual_override"

    usable_candidates = [item for item in candidates if not is_generic_placeholder(item)]
    if not usable_candidates:
        return (None, "generic_placeholder") if candidates else (None, "no_match")

    # A later CDN upload does not prove that a video is the current in-game
    # cutscene. Multiple exact-name candidates remain unresolved for review.
    if len(usable_candidates) > 1:
        return None, "ambiguous_versions"

    return usable_candidates[0], "only_match"


def find_suggestions(aura: dict, links: list[dict], limit: int = 5) -> list[dict]:
    wanted = normalize_name(aura["name"])
    if not wanted:
        return []
    scored = []
    for item in links:
        if is_generic_placeholder(item):
            continue
        candidate = item["normalized"]
        if not candidate:
            continue
        ratio = difflib.SequenceMatcher(None, wanted, candidate).ratio()
        if wanted in candidate or candidate in wanted:
            ratio = max(ratio, min(len(wanted), len(candidate)) / max(len(wanted), len(candidate)))
        if ratio >= 0.48:
            scored.append({**item, "similarity": round(ratio, 3)})
    return sorted(
        scored,
        key=lambda item: (item["similarity"], item["revision_timestamp"]),
        reverse=True,
    )[:limit]


def find_alias_or_fuzzy_match(aura: dict, links: list[dict]) -> tuple[dict | None, str]:
    """Recover common mutation aliases and only accept very strong fuzzy matches.

    Exact normalized matching remains the first choice. This second pass handles
    aura mutation names such as "Ruby : Brimstone" whose file is named only
    "Brimstone_Cutscene", plus small spelling differences in filenames.
    """
    raw_name = str(aura.get("name") or "")
    components = re.split(r"\s*[:：]\s*", raw_name)
    aliases: set[str] = set()

    for component in components:
        normalized = normalize_name(component)
        if len(normalized) >= 4:
            aliases.add(normalized)
        # Names such as "Flying Dutchman" may be shortened to one meaningful
        # filename token. Very short tokens are deliberately ignored.
        for token in re.findall(r"[A-Za-z0-9]+", component):
            token_key = normalize_name(token)
            if len(token_key) >= 5:
                aliases.add(token_key)

    usable = [item for item in links if item.get("normalized") and not is_generic_placeholder(item)]
    alias_matches = {
        item["url"]: item
        for item in usable
        if item["normalized"] in aliases
    }
    if len(alias_matches) == 1:
        return next(iter(alias_matches.values())), "alias_match"
    if len(alias_matches) > 1:
        return None, "ambiguous_alias_versions"

    full_key = normalize_name(raw_name)
    scored: list[tuple[float, dict]] = []
    for item in usable:
        candidate = item["normalized"]
        keys = aliases | ({full_key} if full_key else set())
        best = 0.0
        for key in keys:
            if not key:
                continue
            ratio = difflib.SequenceMatcher(None, key, candidate).ratio()
            if key in candidate or candidate in key:
                ratio = max(ratio, min(len(key), len(candidate)) / max(len(key), len(candidate)))
            best = max(best, ratio)
        if best >= 0.90:
            scored.append((best, item))

    scored.sort(key=lambda pair: (pair[0], pair[1].get("revision_timestamp", 0)), reverse=True)
    if not scored:
        return None, "no_confident_match"

    best_score, best_item = scored[0]
    distinct_urls = {}
    for score, item in scored:
        if score >= best_score - 0.06:
            distinct_urls[item["url"]] = item
    if len(distinct_urls) > 1:
        return None, "ambiguous_fuzzy_matches"
    return best_item, "fuzzy_name_match"


class OpeningCutsceneParser(HTMLParser):
    """Extract ordered video links from Cutscenes / Opening Cutscene sections.

    Fandom aura pages often render the tabs as labels (Current, Previous, Old)
    followed by their linked file panels. The panels stay in that same order,
    so the first video link in the section is the Current version.
    """

    LINK_ATTRIBUTES = {
        "href", "src", "data-src", "data-video", "data-video-url",
        "data-url", "data-file", "content", "srcset",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.heading_tag: str | None = None
        self.heading_level: int | None = None
        self.heading_parts: list[str] = []
        self.active_section: str | None = None
        self.active_section_level: int | None = None
        self.seen_sections: set[str] = set()
        self.links: dict[str, list[str]] = {
            "current": [],
            "opening": [],
        }

    @staticmethod
    def _compact(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())

    def handle_starttag(self, tag: str, attrs) -> None:
        if re.fullmatch(r"h[1-6]", tag):
            self.heading_tag = tag
            self.heading_level = int(tag[1])
            self.heading_parts = []

        if self.active_section:
            self._capture_links(attrs)

    def handle_startendtag(self, tag: str, attrs) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self.heading_tag:
            self.heading_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self.heading_tag != tag or not self.heading_tag:
            return

        heading = self._compact(" ".join(self.heading_parts))
        level = self.heading_level or 6

        if heading == "cutscenes":
            # Current / Previous / Old are tab panels in DOM order. Capture the
            # whole section and let the caller use only its first video link.
            self.active_section = "current"
            self.active_section_level = level
            self.seen_sections.add("current")
        elif "currentcutscene" in heading:
            self.active_section = "current"
            self.active_section_level = level
            self.seen_sections.add("current")
        elif "openingcutscene" in heading:
            # Opening Cutscene pages can also contain Current / Previous / Old
            # panels. Their first linked video is the Current one.
            self.active_section = "opening"
            self.active_section_level = level
            self.seen_sections.add("opening")
        elif (
            self.active_section is not None
            and self.active_section_level is not None
            and level <= self.active_section_level
        ):
            self.active_section = None
            self.active_section_level = None

        self.heading_tag = None
        self.heading_level = None
        self.heading_parts = []

    def _capture_links(self, attrs) -> None:
        for key, raw_value in attrs:
            if key not in self.LINK_ATTRIBUTES or not raw_value:
                continue
            value = str(raw_value).strip()
            candidates = (
                [part.strip().split()[0] for part in value.split(",") if part.strip()]
                if key == "srcset"
                else [value]
            )
            for candidate in candidates:
                if re.search(r"\.(?:mp4|webm|mov)(?:/|[?#]|$)", candidate, flags=re.IGNORECASE):
                    target = self.links[self.active_section]
                    if candidate not in target:
                        target.append(candidate)


def _article_file_redirect(raw_url: str, article_url: str) -> tuple[str | None, str | None]:
    """Return a direct URL or a Special:Redirect URL for a File: link."""
    absolute = urljoin(article_url, raw_url)
    parsed = urlsplit(absolute)
    path = unquote(parsed.path)

    if not re.search(r"\.(?:mp4|webm|mov)(?:/|$)", path, flags=re.IGNORECASE):
        return None, None

    if "/wiki/file:" in path.casefold():
        filename = path.rsplit(":", 1)[-1]
    elif "/wiki/special:redirect/file/" in path.casefold():
        filename = re.split(r"/file/", path, flags=re.IGNORECASE)[-1]
    elif "/wiki/special:filepath/" in path.casefold():
        filename = re.split(r"/filepath/", path, flags=re.IGNORECASE)[-1]
    else:
        return absolute, None

    filename_match = re.search(r"([^/]+\.(?:mp4|webm|mov))", filename, flags=re.IGNORECASE)
    if not filename_match:
        return None, None
    filename = filename_match.group(1)
    origin = (
        f"{parsed.scheme or 'https'}://{parsed.netloc}"
        if parsed.netloc
        else "https://sol-rng.fandom.com"
    )
    redirect = (
        origin.rstrip("/")
        + "/wiki/Special:Redirect/file/"
        + quote(filename, safe="()!,'._-")
    )
    return None, redirect


def _resolve_article_cutscene_link(
    driver,
    raw_url: str,
    article_url: str,
    timeout: float,
) -> str | None:
    """Resolve a direct MP4 or a Fandom File: page to its CDN URL."""
    direct_url, redirect_url = _article_file_redirect(raw_url, article_url)
    if direct_url:
        return direct_url
    if not redirect_url:
        return None

    try:
        driver.get(redirect_url)
    except Exception:
        pass

    wait_for_fandom_verification(driver, "a cutscene file redirect")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        final_url = str(getattr(driver, "current_url", "") or "")
        if re.search(r"\.(?:mp4|webm|mov)(?:/|$)", urlsplit(final_url).path, flags=re.IGNORECASE):
            return final_url
        time.sleep(0.2)
    return None


def _cutscene_revision_timestamp(url: str) -> int:
    values = parse_qs(urlsplit(url).query).get("cb", [])
    return int(values[0]) if values and values[0].isdigit() else 0


def _cutscene_label_from_url(url: str) -> str:
    match = re.search(r"([^/]+\.(?:mp4|webm|mov))", unquote(urlsplit(url).path), flags=re.IGNORECASE)
    return re.sub(r"\.(?:mp4|webm|mov)$", "", match.group(1), flags=re.IGNORECASE) if match else "Article_Opening_Cutscene"


def extract_rendered_cutscene_links(driver) -> dict[str, list[str]]:
    """Read active video sources and visible 'Video source' links from the rendered DOM.

    The static HTML parser misses players whose source is attached after page
    load, or whose source link is exposed by the rendered video control.
    """
    script = r"""
        const visible = element => {
            if (!element) return false;
            const style = window.getComputedStyle(element);
            return style.display !== "none" &&
                   style.visibility !== "hidden" &&
                   element.getClientRects().length > 0;
        };
        const isVideoUrl = value => {
            if (!value) return false;
            let path = String(value);
            try { path = new URL(path, location.href).pathname; } catch (_) {}
            return /\.(?:mp4|webm|mov)(?:$|\/)/i.test(path) ||
                   /\/wiki\/(?:file:|special:redirect\/file\/|special:filepath\/)/i.test(path);
        };
        const headings = Array.from(document.querySelectorAll("h1,h2,h3,h4,h5,h6"));
        const headingInfo = headings.map(heading => ({
            element: heading,
            level: Number(heading.tagName.slice(1)),
            text: (heading.innerText || heading.textContent || "")
                .toLowerCase().replace(/[^a-z0-9]+/g, "")
        }));
        const output = {current: [], opening: []};
        const addUnique = (list, value) => {
            if (value && isVideoUrl(value) && !list.includes(value)) list.push(value);
        };
        const inSection = (element, heading, nextHeading) => {
            if (!(heading.compareDocumentPosition(element) & Node.DOCUMENT_POSITION_FOLLOWING)) {
                return false;
            }
            if (nextHeading &&
                (nextHeading.compareDocumentPosition(element) & Node.DOCUMENT_POSITION_PRECEDING)) {
                return false;
            }
            return true;
        };
        for (let index = 0; index < headingInfo.length; index++) {
            const item = headingInfo[index];
            let section = null;
            if (item.text.includes("currentcutscene") || item.text === "current") {
                section = "current";
            } else if (item.text.includes("openingcutscene")) {
                section = "opening";
            } else if (item.text === "cutscenes") {
                // Prefer a nested Current/Opening heading when the page has one.
                const hasSpecificChild = headingInfo.slice(index + 1).some(next =>
                    next.level > item.level &&
                    (next.text.includes("currentcutscene") ||
                     next.text.includes("openingcutscene"))
                );
                if (!hasSpecificChild) section = "current";
            }
            if (!section) continue;

            let nextHeading = null;
            for (let j = index + 1; j < headingInfo.length; j++) {
                if (headingInfo[j].level <= item.level) {
                    nextHeading = headingInfo[j].element;
                    break;
                }
            }
            const targets = Array.from(document.querySelectorAll(
                "video,source,a[href],iframe[src],[src],[data-src],[data-video],[data-video-url],[data-file]"
            ));
            for (const element of targets) {
                if (!inSection(element, item.element, nextHeading)) continue;
                const parentVisible = element.tagName.toLowerCase() === "source"
                    ? visible(element.parentElement) : visible(element);
                if (!parentVisible) continue;

                const tag = element.tagName.toLowerCase();
                if (tag === "video") {
                    addUnique(output[section], element.currentSrc);
                    addUnique(output[section], element.src);
                } else if (tag === "source") {
                    addUnique(output[section], element.src || element.getAttribute("src"));
                } else if (tag === "iframe") {
                    addUnique(output[section], element.src);
                } else if (tag === "a") {
                    const label = (element.innerText || element.textContent || "").toLowerCase();
                    const href = element.href || element.getAttribute("href");
                    if (label.includes("video source") || isVideoUrl(href)) {
                        addUnique(output[section], href);
                    }
                } else {
                    for (const key of ["src", "data-src", "data-video", "data-video-url", "data-file"]) {
                        addUnique(output[section], element.getAttribute(key));
                    }
                }
            }
        }
        return output;
    """
    try:
        result = driver.execute_script(script)
    except Exception:
        return {"current": [], "opening": []}
    if not isinstance(result, dict):
        return {"current": [], "opening": []}
    return {
        "current": list(dict.fromkeys(result.get("current") or [])),
        "opening": list(dict.fromkeys(result.get("opening") or [])),
    }


def fetch_article_cutscene_fallbacks(
    auras: list[dict],
    browser_name: str,
    timeout: float,
) -> dict[str, dict]:
    """Inspect unresolved aura pages, preferring Current Cutscene over Opening Cutscene."""
    if not auras:
        return {}

    driver = None
    results: dict[str, dict] = {}
    try:
        driver, selected_browser = create_browser(browser_name)
        driver.set_page_load_timeout(max(15, timeout + 5))
        print(
            f"Checking {len(auras)} unresolved aura pages for Current Cutscene / Opening Cutscene "
            f"using {selected_browser}...",
            flush=True,
        )
        print(
            "If Fandom asks for browser verification, complete it in the open browser window.",
            flush=True,
        )

        for index, aura in enumerate(auras, 1):
            aura_key = normalize_name(aura.get("name", ""))
            article_url = str(aura.get("article_url") or "")
            result = {
                "status": "not_found",
                "section": None,
                "url": None,
                "article_url": article_url,
            }
            if not article_url:
                result["status"] = "missing_article_url"
                results[aura_key] = result
                continue

            try:
                try:
                    driver.get(article_url)
                except Exception:
                    pass

                wait_for_fandom_verification(driver, f"{aura['name']} article")
                started = time.monotonic()
                parser = OpeningCutsceneParser()
                while time.monotonic() - started < timeout:
                    html = driver.page_source or ""
                    parser = OpeningCutsceneParser()
                    parser.feed(html)

                    rendered_links = extract_rendered_cutscene_links(driver)
                    for section in ("current", "opening"):
                        parser.links[section] = list(dict.fromkeys(
                            rendered_links.get(section, []) + parser.links[section]
                        ))

                    if parser.links["current"] or parser.links["opening"]:
                        break

                    body = html[:300_000].casefold()
                    challenge = any(
                        phrase in body
                        for phrase in (
                            "checking your browser",
                            "verify you are human",
                            "performing security verification",
                            "just a moment",
                        )
                    )
                    elapsed = time.monotonic() - started
                    has_section_heading = bool(parser.seen_sections)
                    if (
                        not challenge
                        and not has_section_heading
                        and elapsed >= min(3.0, timeout)
                    ):
                        break
                    time.sleep(0.35)

                resolved: list[str] = []
                resolved_section: str | None = None
                placeholder_label: str | None = None

                # Current is authoritative. If the article exposes its versions
                # inside an Opening Cutscene section, the first link is the
                # Current tab; the later links are Previous and Old.
                for section in ("current", "opening"):
                    raw_links = parser.links[section]
                    if not raw_links:
                        continue

                    # Do not compare every version or select by CDN timestamp.
                    # The first link in Current is the one the wiki marks Current.
                    first_link = raw_links[0]
                    url = _resolve_article_cutscene_link(
                        driver,
                        first_link,
                        article_url,
                        min(8.0, timeout),
                    )
                    if url:
                        label = _cutscene_label_from_url(url)
                        if is_generic_placeholder({"label": label}):
                            placeholder_label = label
                            resolved_section = section
                            break
                        resolved = [url]
                        resolved_section = section
                        break

                if placeholder_label:
                    result.update({
                        "status": "generic_placeholder",
                        "section": resolved_section,
                        "placeholder_label": placeholder_label,
                    })
                elif len(resolved) == 1 and resolved_section:
                    result.update({
                        "status": "matched_current_cutscene",
                        "section": resolved_section,
                        "tab": "Current",
                        "url": resolved[0],
                        "selection_rule": (
                            "first_current_link"
                            if resolved_section == "current"
                            else "first_link_in_opening_cutscene"
                        ),
                    })
                else:
                    result["status"] = "not_found"

                results[aura_key] = result
                print(
                    f"[{index}/{len(auras)}] {aura['name']}: {result['status']}",
                    flush=True,
                )
            except Exception as error:
                result.update({
                    "status": "page_error",
                    "error": str(error),
                })
                results[aura_key] = result
                print(
                    f"[{index}/{len(auras)}] {aura['name']}: page error ({error})",
                    flush=True,
                )
    finally:
        if driver is not None:
            try:
                driver.quit()
            except Exception:
                pass

    return results

def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def build(args) -> int:
    wiki_html = fetch_page(args.wiki_url, args.timeout, args.browser)
    auras = read_wiki_auras(wiki_html, args.wiki_url)
    source_links = read_cutscene_links(args.source_links)
    overrides = load_overrides(args.overrides)

    selected: list[dict] = []
    missing: list[dict] = []
    skipped: list[dict] = []
    multi_version: list[dict] = []

    by_name: dict[str, list[dict]] = {}
    for link in source_links:
        if link["normalized"]:
            by_name.setdefault(link["normalized"], []).append(link)

    for aura in auras:
        match_keys = {
            normalize_name(aura["name"]),
            normalize_name(aura.get("article_slug", "")),
        }
        candidates_by_url = {
            item["url"]: item
            for key in match_keys if key
            for item in by_name.get(key, [])
        }
        candidates = list(candidates_by_url.values())
        usable_candidates = [item for item in candidates if not is_generic_placeholder(item)]
        chosen, strategy = choose_candidate(aura, candidates, overrides, source_links)
        if chosen is None and strategy == "no_match":
            chosen, alias_strategy = find_alias_or_fuzzy_match(aura, source_links)
            if chosen is not None or alias_strategy != "no_confident_match":
                strategy = alias_strategy

        if strategy == "manual_skip":
            skipped.append({**aura, "reason": "Excluded by cutscene_link_overrides.json"})
            continue

        if chosen is None:
            missing.append({
                **aura,
                "match_status": strategy,
                "suggestions": find_suggestions(aura, source_links),
            })
            if strategy == "ambiguous_versions":
                multi_version.append({
                    **aura,
                    "candidates": [
                        {
                            "label": item["label"],
                            "url": item["url"],
                            "revision_timestamp": item["revision_timestamp"],
                        }
                        for item in usable_candidates
                    ],
                })
            continue

        alternatives = [
            {
                "label": item["label"],
                "url": item["url"],
                "revision_timestamp": item["revision_timestamp"],
            }
            for item in sorted(
                usable_candidates,
                key=lambda item: item["revision_timestamp"],
                reverse=True,
            )
            if item["url"] != chosen["url"]
        ]
        record = {
            **aura,
            "cutscene_label": chosen["label"],
            "url": chosen["url"],
            "revision_timestamp": chosen["revision_timestamp"],
            "selection_method": strategy,
            "alternative_versions": alternatives,
        }
        selected.append(record)
        if alternatives:
            multi_version.append(record)


    article_fallbacks: dict[str, dict] = {}
    if not args.no_article_fallback:
        # The aura's own article is the source of truth for the Current cutscene.
        # Check every selected-tier aura, not just unmatched filenames, so an
        # older but uniquely named source-file match cannot override Current.
        article_fallbacks = fetch_article_cutscene_fallbacks(
            auras,
            args.browser,
            args.article_timeout,
        )

        filename_matches = {
            normalize_name(item["name"]): item
            for item in selected
        }
        unresolved_matches = {
            normalize_name(item["name"]): item
            for item in missing
        }

        final_selected: list[dict] = []
        final_missing: list[dict] = []
        article_resolved_names: set[str] = set()
        manually_skipped_names = {
            normalize_name(item["name"])
            for item in skipped
        }

        for aura in auras:
            aura_key = normalize_name(aura["name"])
            # Keep explicit exclusions out of both the selected and missing
            # lists, even when the article page contains another video link.
            if aura_key in manually_skipped_names:
                continue

            fallback = article_fallbacks.get(aura_key, {})
            fallback_url = fallback.get("url")
            filename_match = filename_matches.get(aura_key)

            # A hand-checked override is an explicit choice and must not be
            # silently replaced by a parser's first-link guess.
            if filename_match and filename_match.get("selection_method") == "manual_override":
                final_selected.append(filename_match)
                article_resolved_names.add(aura_key)
                continue

            if fallback_url:
                label = _cutscene_label_from_url(fallback_url)
                section = fallback.get("section") or "opening"
                record = {
                    **aura,
                    "cutscene_label": label,
                    "url": fallback_url,
                    "revision_timestamp": _cutscene_revision_timestamp(fallback_url),
                    "selection_method": "wiki_current_cutscene",
                    "article_cutscene_section": section,
                    "article_cutscene_tab": fallback.get("tab", "Current"),
                    "article_cutscene_selection_rule": fallback.get(
                        "selection_rule",
                        "first_current_link",
                    ),
                    "alternative_versions": [],
                }
                if filename_match:
                    record["filename_match_backup"] = {
                        "label": filename_match["cutscene_label"],
                        "url": filename_match["url"],
                        "selection_method": filename_match["selection_method"],
                    }
                final_selected.append(record)
                article_resolved_names.add(aura_key)
                continue

            # An explicit placeholder in the Current tab is a hard block:
            # do not replace it with Previous/Old or a filename-only guess.
            if fallback.get("status") == "generic_placeholder":
                unresolved = unresolved_matches.get(aura_key, {
                    **aura,
                    "match_status": "generic_placeholder",
                    "suggestions": find_suggestions(aura, source_links),
                })
                unresolved["article_page_fallback"] = fallback
                final_missing.append(unresolved)
                continue

            # If the aura article has no usable current/opening file link,
            # retain the exact filename match only as a fallback.
            if filename_match:
                final_selected.append(filename_match)
                continue

            unresolved = unresolved_matches.get(aura_key, {
                **aura,
                "match_status": "no_match",
                "suggestions": find_suggestions(aura, source_links),
            })
            unresolved["article_page_fallback"] = fallback or {"status": "not_found"}
            final_missing.append(unresolved)

        selected = final_selected
        missing = final_missing
        if article_resolved_names:
            multi_version = [
                item for item in multi_version
                if normalize_name(item.get("name", "")) not in article_resolved_names
            ]

    selected.sort(
        key=lambda item: (TARGET_TIERS.index(item["tier"]), item["name"].casefold())
    )

    # Do not overwrite a previously generated list if the wiki parser found
    # fewer links than expected or if the source data appears empty.
    if len(auras) < 10 or not selected:
        raise RuntimeError(
            f"Only {len(auras)} auras and {len(selected)} cutscenes were parsed. "
            "No output files were replaced."
        )

    lines = [
        "# Generated from the current aura index: " + args.wiki_url,
        "# Included tiers: " + ", ".join(TARGET_TIERS),
        "# Generated at: " + datetime.now(timezone.utc).isoformat(),
        "# Review current_cutscene_link_report.json for missing or multiple versions.",
        "",
    ]
    for item in selected:
        lines.extend([
            f"# {item['name']}",
            item["url"],
            "",
        ])

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_wiki_url": args.wiki_url,
        "source_links_file": str(args.source_links),
        "selected_tiers": list(TARGET_TIERS),
        "counts": {
            "wiki_auras": len(auras),
            "source_cutscene_urls": len(source_links),
            "selected_cutscenes": len(selected),
            "multiple_version_matches": len(multi_version),
            "missing_matches": len(missing),
            "manual_skips": len(skipped),
            "generic_placeholder_matches": sum(1 for item in missing if item["match_status"] == "generic_placeholder" or (item.get("article_page_fallback") or {}).get("status") == "generic_placeholder"),
            "article_page_placeholder_blocks": sum(1 for item in missing if (item.get("article_page_fallback") or {}).get("status") == "generic_placeholder"),
            "article_page_fallback_matches": sum(1 for item in selected if item["selection_method"] == "wiki_current_cutscene"),
            "current_cutscene_section_matches": sum(1 for item in selected if item["selection_method"] == "wiki_current_cutscene" and item.get("article_cutscene_section") == "current"),
            "opening_cutscene_current_tab_matches": sum(1 for item in selected if item["selection_method"] == "wiki_current_cutscene" and item.get("article_cutscene_section") == "opening"),
        },
        "selected": selected,
        "multiple_versions": multi_version,
        "missing": missing,
        "skipped": skipped,
        "article_page_fallbacks": article_fallbacks,
    }

    atomic_write_text(args.output, "\n".join(lines).rstrip() + "\n")
    atomic_write_text(
        args.report,
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    )

    # Create an editable override template only once; never overwrite the user's choices.
    if not args.overrides.exists():
        template = {
            item["name"]: ""
            for item in missing
        }
        atomic_write_text(
            args.overrides,
            json.dumps(template, ensure_ascii=False, indent=2) + "\n",
        )

    print(f"Wiki auras in selected tiers: {len(auras)}")
    print(f"Cutscenes selected: {len(selected)}")
    print(f"Auras with multiple matching versions: {len(multi_version)}")
    print(f"Auras without a confident filename match: {len(missing)}")
    print(f"Manual skips: {len(skipped)}")
    print(f"Auras blocked from generic placeholder cutscenes: {report['counts']['generic_placeholder_matches']}")
    print(f"Current cutscenes selected from aura pages: {report['counts']['article_page_fallback_matches']}")
    print(f"  Cutscenes > Current links: {report['counts']['current_cutscene_section_matches']}")
    print(f"  Opening Cutscene > first (Current) tab links: {report['counts']['opening_cutscene_current_tab_matches']}")
    print(f"Article-page Current placeholders blocked: {report['counts']['article_page_placeholder_blocks']}")
    print(f"Filtered links: {args.output}")
    print(f"Review report: {args.report}")
    if args.overrides.exists():
        print(f"Manual overrides: {args.overrides}")
    if missing:
        print("\nSome aura names did not match a cutscene filename.")
        print("Review the JSON report and fill in cutscene_link_overrides.json.")
    if multi_version:
        print("\nMultiple exact-name versions were found for some auras.")
        print("The alternatives are in the report; the builder does not guess based on CDN upload dates.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a cutscene URL list from the current MYTHIC, EXALTED, GLORIOUS, CHALLENGED and CHALLENGED+ aura sections."
    )
    parser.add_argument("--wiki-url", default=DEFAULT_WIKI_URL)
    parser.add_argument("--source-links", type=Path, default=DEFAULT_SOURCE_LINKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--overrides", type=Path, default=DEFAULT_OVERRIDES)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--article-timeout", type=float, default=8.0, help="Maximum wait per aura article (default: 8 seconds).")
    parser.add_argument("--no-article-fallback", action="store_true", help="Disable checking all selected aura articles for their Current cutscene.")
    parser.add_argument("--browser", choices=("auto", "librewolf", "firefox", "chrome", "edge"), default="auto", help="Visible browser for Fandom access (default: LibreWolf first).")
    args = parser.parse_args()

    if args.timeout < 15 or args.timeout > 600:
        parser.error("--timeout must be between 15 and 600 seconds.")
    if args.article_timeout < 2 or args.article_timeout > 60:
        parser.error("--article-timeout must be between 2 and 60 seconds.")

    try:
        return build(args)
    except (OSError, ValueError, RuntimeError, HTTPError, URLError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
