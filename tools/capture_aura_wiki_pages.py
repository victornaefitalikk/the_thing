#!/usr/bin/env python3
"""Capture readable screenshots for every aura article in the cutscene report.

The report's article_url values are used directly. Selected, missing, and
multiple-version entries are included; skipped entries are included unless
--exclude-skipped is passed. No separate URL list is required.

The browser scrolls through each page and saves viewport-sized JPEGs with
overlap, preserving readable text. Human verification is completed by the
user in the visible browser; the script resumes when the challenge clears.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlsplit

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "aura_page_screenshots"
DEFAULT_MAX_SEGMENTS = 60
DEFAULT_DELAY = 0.45
SCROLL_OVERLAP_PIXELS = 150
MAX_PAGE_HEIGHT = 120_000


def safe_slug(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", str(value or "").casefold()).strip("-")
    return value or "aura-page"


def read_report_entries(path: Path, *, include_skipped: bool = True) -> tuple[list[dict], dict]:
    """Read article URLs directly from either supported report JSON format."""
    if not path.is_file():
        raise FileNotFoundError(f"Cutscene report not found: {path}")

    try:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path.name} is not valid JSON (line {error.lineno}, column {error.colno})."
        ) from error

    if not isinstance(report, dict):
        raise ValueError("The report root must be a JSON object.")
    if not isinstance(report.get("selected"), list):
        raise ValueError("The report is missing its 'selected' aura list.")

    source_wiki = urlsplit(str(report.get("source_wiki_url") or ""))
    if source_wiki.scheme in {"http", "https"} and source_wiki.hostname:
        wiki_host = source_wiki.hostname.casefold()
        wiki_path = source_wiki.path.rstrip("/")
        if "/wiki/" in wiki_path:
            wiki_base_path = wiki_path.rsplit("/", 1)[0] + "/"
        else:
            wiki_base_path = "/wiki/"
        wiki_base = f"{source_wiki.scheme}://{source_wiki.netloc}{wiki_base_path}"
    else:
        wiki_host = "sol-rng.fandom.com"
        wiki_base_path = "/wiki/"
        wiki_base = "https://sol-rng.fandom.com/wiki/"

    sections = ["selected", "missing", "multiple_versions"]
    if include_skipped:
        sections.append("skipped")

    entries = []
    seen_urls = set()
    ignored = []
    derived_urls = []
    for section in sections:
        rows = report.get(section, [])
        if rows is None:
            continue
        if not isinstance(rows, list):
            raise ValueError(f"The report section '{section}' must be a list.")
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or "").strip()
            if not name:
                ignored.append("(unnamed row)")
                continue

            article_url = str(row.get("article_url") or "").strip()
            parsed = urlsplit(article_url) if article_url else None
            valid_article_url = bool(
                parsed
                and parsed.scheme in {"http", "https"}
                and parsed.hostname
                and parsed.hostname.casefold() == wiki_host
                and parsed.path.startswith(wiki_base_path)
            )

            article_url_derived = False
            if not valid_article_url:
                article_url_derived = True
                slug = (
                    row.get("article_slug")
                    or row.get("normalized")
                    or name.replace(" ", "_")
                )
                slug = str(slug).strip().replace(" ", "_")
                if not slug:
                    ignored.append(name)
                    continue
                article_url = wiki_base + quote(slug, safe="_:-()'!,.")
                derived_urls.append(name)

            if article_url in seen_urls:
                continue
            seen_urls.add(article_url)
            entries.append({
                "name": name,
                "tier": str(row.get("tier") or "Unknown"),
                "article_url": article_url,
                "report_section": section,
                "match_status": row.get("match_status") or row.get("selection_method"),
                "article_url_derived": article_url_derived,
            })

    if not entries:
        raise ValueError(
            "No aura article pages could be read from the report's aura sections."
        )

    reported_aura_count = (
        report.get("counts", {}).get("wiki_auras")
        if isinstance(report.get("counts"), dict) else None
    )
    metadata = {
        "generated_at": report.get("generated_at"),
        "source_wiki_url": report.get("source_wiki_url"),
        "counts": report.get("counts", {}),
        "ignored_rows": ignored,
        "derived_article_urls": derived_urls,
        "reported_aura_count": reported_aura_count,
        "unrepresented_aura_count": (
            max(0, int(reported_aura_count) - len(entries))
            if isinstance(reported_aura_count, int) else None
        ),
        "included_skipped": include_skipped,
    }
    return entries, metadata


def find_librewolf_binary():
    """Find LibreWolf in the usual Windows locations."""
    import os
    import shutil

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
    """Start a visible Selenium browser, preferring LibreWolf."""
    try:
        from selenium import webdriver
    except ImportError as error:
        raise RuntimeError(
            "Selenium is not installed. Run: py -m pip install -r requirements-download.txt"
        ) from error

    choices = ["librewolf", "firefox", "chrome", "edge"] if browser_name == "auto" else [browser_name]
    errors = []

    for choice in choices:
        try:
            if choice in ("librewolf", "firefox"):
                options = webdriver.FirefoxOptions()
                if choice == "librewolf":
                    binary = find_librewolf_binary()
                    if binary is None:
                        raise FileNotFoundError(
                            "LibreWolf was not found in a standard Windows installation."
                        )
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

            driver.set_page_load_timeout(75)
            try:
                driver.set_window_size(1440, 1000)
            except Exception:
                pass
            return driver, choice
        except Exception as error:
            errors.append(f"{choice}: {error}")

    raise RuntimeError(
        "Could not start a supported browser. Install LibreWolf, Firefox, Chrome, or Edge.\n"
        + "\n".join(f"  - {item}" for item in errors)
    )


def challenge_state(driver) -> dict:
    """Detect visible human-verification pages without attempting to bypass them."""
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
        const visible = element => {
            if (!element) return false;
            const style = window.getComputedStyle(element);
            return style.display !== "none" &&
                   style.visibility !== "hidden" &&
                   element.getClientRects().length > 0;
        };
        const challengeFrame = Array.from(document.querySelectorAll("iframe")).some(frame => {
            const info = ((frame.title || "") + " " + (frame.src || "")).toLowerCase();
            return visible(frame) &&
                (info.includes("challenge") || info.includes("turnstile") || info.includes("captcha"));
        });
        const challengeElement = Array.from(document.querySelectorAll(
            "#challenge-form, .cf-challenge, [data-testid='challenge-page'], [aria-label*='verification' i]"
        )).some(visible);
        return {
            active: phrases.some(phrase => title.includes(phrase) || body.includes(phrase)) ||
                    url.includes("/cdn-cgi/challenge") || challengeFrame || challengeElement,
            title: document.title || "(loading)"
        };
    """
    return driver.execute_script(script)


def wait_for_human_verification(driver, context: str) -> None:
    waiting = False
    errors = 0
    while True:
        try:
            state = challenge_state(driver)
            errors = 0
        except Exception as error:
            errors += 1
            if errors >= 10:
                raise RuntimeError(f"Browser stopped responding during verification: {error}") from error
            time.sleep(1)
            continue

        if not isinstance(state, dict) or not state.get("active"):
            if waiting:
                print(f"[OK] Verification cleared for {context}.", flush=True)
            return

        if not waiting:
            print(
                f"\n[VERIFY] Complete the human check in the open browser ({context}). "
                "This script will resume automatically when the page clears. "
                "Press Ctrl+C here to cancel.\n",
                flush=True,
            )
            waiting = True
        time.sleep(1)


def wait_for_page(driver) -> None:
    from selenium.webdriver.support.ui import WebDriverWait

    WebDriverWait(driver, 30).until(
        lambda current: current.execute_script("return document.readyState")
        in ("interactive", "complete")
    )
    time.sleep(0.6)


def page_details(driver) -> dict:
    return driver.execute_script(
        """
        const root = document.documentElement;
        const body = document.body;
        return {
            title: document.title || "",
            height: Math.max(root?.scrollHeight || 0, body?.scrollHeight || 0),
            viewport: window.innerHeight || 800,
            width: window.innerWidth || 1200,
            scrollY: Math.round(window.scrollY || 0)
        };
        """
    )


def settle_lazy_content(driver, y: int, delay: float) -> dict:
    driver.execute_script("window.scrollTo(0, arguments[0]);", int(y))
    time.sleep(delay)
    try:
        driver.execute_async_script(
            """
            const done = arguments[arguments.length - 1];
            const images = Array.from(document.images).filter(image =>
                image.loading === "lazy" && !image.complete
            );
            if (!images.length) { done(); return; }
            let remaining = images.length;
            const finish = () => { remaining -= 1; if (remaining <= 0) done(); };
            images.forEach(image => {
                image.addEventListener("load", finish, {once: true});
                image.addEventListener("error", finish, {once: true});
            });
            setTimeout(done, 1800);
            """,
        )
    except Exception:
        pass
    return page_details(driver)


def infer_page_name(driver, supplied_name: str | None, url: str) -> str:
    if supplied_name and supplied_name.strip():
        return supplied_name.strip()
    title = (driver.title or "").strip()
    if title:
        title = re.sub(r"\s*[|–—-]\s*Sol'?s RNG Wiki.*$", "", title, flags=re.I)
        if title:
            return title
    slug = urlsplit(url).path.rstrip("/").split("/")[-1]
    return re.sub(r"[_-]+", " ", slug).strip().title() or "Aura page"


def capture_page(
    driver,
    url: str,
    supplied_name: str | None,
    output_dir: Path,
    index: int,
    max_segments: int,
    delay: float,
) -> dict:
    from selenium.common.exceptions import TimeoutException

    try:
        driver.get(url)
    except TimeoutException:
        # The article may have rendered even if an advertisement/network call
        # prevented the browser from declaring the overall load complete.
        pass

    wait_for_page(driver)
    wait_for_human_verification(driver, url)
    name = infer_page_name(driver, supplied_name, url)
    slug = safe_slug(name)
    page_dir = output_dir / f"{index:03d}_{slug}"
    page_dir.mkdir(parents=True, exist_ok=True)

    details = page_details(driver)
    if int(details.get("height") or 0) <= 0:
        raise RuntimeError("The page has no rendered document height.")

    viewport = max(400, int(details.get("viewport") or 800))
    step = max(300, viewport - SCROLL_OVERLAP_PIXELS)
    images = []
    y = 0
    part = 0
    truncated = False

    while True:
        if part >= max_segments:
            truncated = True
            break

        details = settle_lazy_content(driver, y, delay)
        wait_for_human_verification(driver, url)
        page_height = int(details.get("height") or 0)
        if page_height > MAX_PAGE_HEIGHT:
            print(
                f"[WARN] {name}: page height is {page_height:,}px; "
                f"the capture is capped at {MAX_PAGE_HEIGHT:,}px.",
                flush=True,
            )
            page_height = MAX_PAGE_HEIGHT

        screenshot = driver.get_screenshot_as_png()
        part += 1
        filename = f"{slug}_part_{part:03d}.jpg"
        destination = page_dir / filename
        frame = cv2.imdecode(
            np.frombuffer(screenshot, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if frame is None or frame.size == 0:
            raise RuntimeError("Browser screenshot could not be decoded.")
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 88, cv2.IMWRITE_JPEG_OPTIMIZE, 1],
        )
        if not ok:
            raise RuntimeError("Could not encode the page screenshot as JPEG.")
        destination.write_bytes(encoded.tobytes())
        images.append({
            "file": str(destination.relative_to(output_dir)).replace("\\", "/"),
            "scroll_y": int(details.get("scrollY") or y),
            "viewport_width": int(details.get("width") or 0),
            "viewport_height": viewport,
            "bytes": destination.stat().st_size,
        })

        actual_y = int(driver.execute_script("return Math.round(window.scrollY);"))
        current_height = int(page_details(driver).get("height") or page_height)
        max_scroll = max(0, min(current_height, MAX_PAGE_HEIGHT) - viewport)
        if actual_y >= max_scroll or max_scroll == 0:
            break
        next_y = min(max_scroll, actual_y + step)
        if next_y <= actual_y:
            break
        y = next_y

    try:
        driver.execute_script("window.scrollTo(0, 0);")
    except Exception:
        pass

    return {
        "name": name,
        "url": url,
        "title": driver.title or name,
        "directory": str(page_dir.relative_to(output_dir)).replace("\\", "/"),
        "segments": len(images),
        "truncated": truncated,
        "images": images,
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read aura article URLs from current_cutscene_link_report.json and save readable page screenshots."
    )
    parser.add_argument(
        "--report", type=Path, default=ROOT / "current_cutscene_link_report.json",
        help="Current cutscene link report JSON.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--browser", choices=("auto", "librewolf", "firefox", "chrome", "edge"), default="librewolf")
    parser.add_argument("--max-segments", type=int, default=DEFAULT_MAX_SEGMENTS)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY)
    parser.add_argument("--exclude-skipped", action="store_true", help="Exclude aura pages listed in the report skipped section.")
    parser.add_argument("--keep-open", action="store_true", help="Leave the browser open after capture.")
    args = parser.parse_args()

    if args.max_segments < 1 or args.max_segments > 300:
        parser.error("--max-segments must be from 1 to 300.")
    if args.delay < 0.1 or args.delay > 5:
        parser.error("--delay must be from 0.1 to 5 seconds.")

    report_path = args.report.expanduser()
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    output_dir = args.output.expanduser()
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    try:
        entries, report_metadata = read_report_entries(
            report_path,
            include_skipped=not args.exclude_skipped,
        )
    except (OSError, UnicodeError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "source_report": str(report_path),
        "report_generated_at": report_metadata.get("generated_at"),
        "report_counts": report_metadata.get("counts"),
        "ignored_report_rows": report_metadata.get("ignored_rows"),
        "derived_article_urls": report_metadata.get("derived_article_urls"),
        "unrepresented_aura_count": report_metadata.get("unrepresented_aura_count"),
        "included_skipped": report_metadata.get("included_skipped"),
        "browser": None,
        "pages": [],
        "errors": [],
    }
    driver = None
    try:
        driver, selected_browser = create_browser(args.browser)
        manifest["browser"] = selected_browser
        print(f"Browser opened: {selected_browser}")
        print(f"Found {len(entries)} unique aura article pages in the report.")
        derived_count = len(report_metadata.get("derived_article_urls") or [])
        if derived_count:
            print(f"Built {derived_count} article URL(s) from aura slugs because the report had missing or invalid article_url fields.")
        unrepresented = report_metadata.get("unrepresented_aura_count")
        if unrepresented:
            print(
                f"[WARN] The report claims {unrepresented} more wiki aura(s) than it contains rows for. "
                "Those missing names cannot be recovered from this report alone."
            )
        print(f"Screenshots will be saved under: {output_dir}\n")

        for index, entry in enumerate(entries, start=1):
            name = entry["name"]
            url = entry["article_url"]
            label = f"{name} · {entry['tier']}"
            print(f"[{index}/{len(entries)}] {label}", flush=True)
            try:
                record = capture_page(
                    driver,
                    url,
                    name,
                    output_dir,
                    index,
                    args.max_segments,
                    args.delay,
                )
                record["tier"] = entry["tier"]
                record["report_section"] = entry["report_section"]
                record["match_status"] = entry["match_status"]
                record["article_url_derived"] = entry["article_url_derived"]
                manifest["pages"].append(record)
                total_bytes = sum(item["bytes"] for item in record["images"])
                status = " (PARTIAL: max segments reached)" if record["truncated"] else ""
                print(
                    f"  Saved {record['segments']} screenshot(s) · "
                    f"{total_bytes:,} bytes{status}",
                    flush=True,
                )
            except KeyboardInterrupt:
                raise
            except Exception as error:
                manifest["errors"].append({
                    "name": name,
                    "tier": entry["tier"],
                    "url": url,
                    "error": str(error),
                })
                print(f"  [ERROR] {error}", flush=True)

    except KeyboardInterrupt:
        print("\n[STOP] Capture cancelled by user.", flush=True)
    except Exception as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        manifest["errors"].append({"error": str(error)})
    finally:
        manifest_path = output_dir / "capture_manifest.json"
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if driver is not None:
            if args.keep_open:
                print("\nBrowser left open. Press Enter here to close it...", flush=True)
                try:
                    input()
                except EOFError:
                    pass
            try:
                driver.quit()
            except Exception:
                pass

    captured_pages = len(manifest["pages"])
    captured_images = sum(int(page.get("segments", 0)) for page in manifest["pages"])
    total_bytes = sum(
        int(image.get("bytes", 0))
        for page in manifest["pages"]
        for image in page.get("images", [])
    )
    print("\nFinished.")
    print(f"Pages captured: {captured_pages}/{len(entries)}")
    print(f"Screenshot images: {captured_images}")
    print(f"Total screenshot size: {total_bytes:,} bytes")
    print(f"Manifest: {manifest_path}")
    print("Send the screenshots in smaller groups; the script keeps each image readable.")
    return 1 if manifest["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
