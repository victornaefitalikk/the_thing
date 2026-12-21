#!/usr/bin/env python3
"""
Download cutscene MP4s through a real browser session.

Aura labels beginning with # in all_cutscene_links.txt are ignored.
Selenium opens Firefox/Chrome/Edge, loads the Sol's RNG Wiki, and uses the
browser's own fetch/download pipeline. The browser is closed when finished.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit


BASE_DIR = Path(__file__).resolve().parent
LINKS_FILE = BASE_DIR / "all_cutscene_links.txt"
OUTPUT_DIR = BASE_DIR / "cutscene_downloads"
WIKI_START_PAGE = "https://sol-rng.fandom.com/wiki/Main_Page"


def read_urls(file_path: Path) -> list[str]:
    """Read unique HTTP(S) URLs, skipping blank lines and # comments."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Link file not found: {file_path}")

    urls: list[str] = []
    seen: set[str] = set()

    with file_path.open("r", encoding="utf-8-sig") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            if not line.lower().startswith(("http://", "https://")):
                print(f"[WARN] Ignoring non-URL line {line_number}: {line}")
                continue

            if line not in seen:
                seen.add(line)
                urls.append(line)

    return urls


def filename_from_url(url: str) -> str:
    """Extract a safe MP4 filename from a Fandom CDN URL."""
    path_parts = [
        unquote(part)
        for part in urlsplit(url).path.split("/")
        if part
    ]
    mp4_parts = [part for part in path_parts if part.lower().endswith(".mp4")]
    filename = mp4_parts[-1] if mp4_parts else "cutscene.mp4"

    filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", filename)
    filename = filename.strip(" .") or "cutscene.mp4"
    if not filename.lower().endswith(".mp4"):
        filename += ".mp4"

    stem = filename.rsplit(".", 1)[0].upper()
    reserved = {"CON", "PRN", "AUX", "NUL"} | {
        f"COM{i}" for i in range(1, 10)
    } | {f"LPT{i}" for i in range(1, 10)}
    if stem in reserved:
        filename = f"_{filename}"

    return filename


def build_destinations(urls: list[str]) -> list[tuple[str, Path]]:
    """Avoid overwriting different URLs that happen to share a filename."""
    names = [filename_from_url(url) for url in urls]
    counts = Counter(name.casefold() for name in names)
    result: list[tuple[str, Path]] = []

    for url, name in zip(urls, names):
        if counts[name.casefold()] > 1:
            suffix = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
            name = f"{name[:-4]}_{suffix}.mp4"
        result.append((url, OUTPUT_DIR / name))

    return result


def create_browser(browser_name: str, download_dir: Path):
    """Start a visible browser with automatic downloads enabled."""
    try:
        from selenium import webdriver
    except ImportError as error:
        raise RuntimeError(
            "Selenium is not installed. Run: py -m pip install -r requirements-download.txt"
        ) from error

    choices = (
        ["firefox", "chrome", "edge"]
        if browser_name == "auto"
        else [browser_name]
    )
    errors: list[str] = []

    for choice in choices:
        try:
            if choice == "firefox":
                options = webdriver.FirefoxOptions()
                options.set_preference("browser.download.folderList", 2)
                options.set_preference("browser.download.dir", str(download_dir))
                options.set_preference("browser.download.useDownloadDir", True)
                options.set_preference("browser.download.manager.showWhenStarting", False)
                options.set_preference("browser.download.alwaysOpenPanel", False)
                options.set_preference(
                    "browser.helperApps.neverAsk.saveToDisk",
                    "video/mp4,application/mp4,application/octet-stream,binary/octet-stream",
                )
                options.set_preference("media.autoplay.default", 0)
                options.page_load_strategy = "eager"
                driver = webdriver.Firefox(options=options)

            elif choice == "chrome":
                options = webdriver.ChromeOptions()
                options.page_load_strategy = "eager"
                options.add_experimental_option(
                    "prefs",
                    {
                        "download.default_directory": str(download_dir),
                        "download.prompt_for_download": False,
                        "download.directory_upgrade": True,
                        "safebrowsing.enabled": True,
                    },
                )
                options.add_argument("--disable-popup-blocking")
                driver = webdriver.Chrome(options=options)

            elif choice == "edge":
                options = webdriver.EdgeOptions()
                options.page_load_strategy = "eager"
                options.add_experimental_option(
                    "prefs",
                    {
                        "download.default_directory": str(download_dir),
                        "download.prompt_for_download": False,
                        "download.directory_upgrade": True,
                        "safebrowsing.enabled": True,
                    },
                )
                options.add_argument("--disable-popup-blocking")
                driver = webdriver.Edge(options=options)

            else:
                raise ValueError(f"Unsupported browser: {choice}")

            driver.set_page_load_timeout(60)
            return driver, choice

        except Exception as error:
            errors.append(f"{choice}: {error}")

    details = "\n".join(f"  - {item}" for item in errors)
    raise RuntimeError(
        "Could not start a supported browser. Install Firefox, Chrome, or Edge.\n"
        f"{details}"
    )


def wait_for_cloudflare(driver, timeout: int) -> None:
    """Wait for Cloudflare's interstitial to clear and the Wiki page to settle."""
    challenge_check = r"""
        const title = (document.title || "").toLowerCase();
        const body = (document.body?.innerText || "").toLowerCase().slice(0, 6000);
        const selector = [
            "#challenge-form",
            "#cf-challenge-running",
            "#cf-challenge-stage",
            ".cf-browser-verification",
            "iframe[src*='challenges.cloudflare.com']",
            "input[name='cf-turnstile-response']"
        ].join(",");
        const phrases = [
            "just a moment",
            "checking your browser",
            "verify you are human",
            "performing security verification",
            "please wait while we verify",
            "checking if the site connection is secure"
        ];
        const phraseFound = phrases.some((phrase) =>
            title.includes(phrase) || body.includes(phrase)
        );
        return {
            ready: document.readyState,
            challenge: Boolean(document.querySelector(selector)) || phraseFound,
            title: document.title || "(no page title)"
        };
    """

    deadline = time.monotonic() + timeout
    stable_checks = 0
    last_status = None

    print(
        f"Waiting for Cloudflare/Wiki to finish loading (up to {timeout} seconds). "
        "Complete any verification shown in the browser."
    )

    while time.monotonic() < deadline:
        try:
            status = driver.execute_script(challenge_check)
        except Exception as error:
            status = {
                "ready": "loading",
                "challenge": True,
                "title": f"Browser is still loading: {error}"
            }

        ready = (
            isinstance(status, dict)
            and status.get("ready") == "complete"
            and not status.get("challenge")
        )

        if ready:
            stable_checks += 1
            if stable_checks >= 4:
                print(f"Cloudflare cleared. Wiki page ready: {status.get('title')}")
                return
        else:
            stable_checks = 0
            label = (
                status.get("title", "Loading")
                if isinstance(status, dict)
                else "Loading"
            )
            if label != last_status:
                print(f"Still waiting: {label}")
                last_status = label

        time.sleep(2)

    raise TimeoutError(
        "Cloudflare did not finish within the configured wait. "
        "The browser will remain open; complete the check and run the downloader again."
    )


def wait_for_download(destination: Path, timeout: int) -> int:
    """Wait until the browser's downloaded file exists and stops growing."""
    deadline = time.monotonic() + timeout
    last_size = -1
    stable_checks = 0

    while time.monotonic() < deadline:
        partials = list(OUTPUT_DIR.glob(destination.name + "*.part"))
        if destination.is_file() and not partials:
            try:
                current_size = destination.stat().st_size
            except OSError:
                current_size = 0

            if current_size > 0 and current_size == last_size:
                stable_checks += 1
                if stable_checks >= 3:
                    return current_size
            else:
                stable_checks = 0
                last_size = current_size

        time.sleep(1)

    raise TimeoutError(f"Timed out waiting for {destination.name}")


def browser_download(driver, url: str, destination: Path, timeout: int) -> int:
    """
    Fetch a CDN URL from inside the open Wiki page, then save its Blob.
    This makes the HTTP request from the browser rather than urllib.
    """
    script = r"""
        const url = arguments[0];
        const filename = arguments[1];
        const finish = arguments[arguments.length - 1];
        let completed = false;
        const done = (result) => {
            if (!completed) {
                completed = true;
                finish(result);
            }
        };

        fetch(url, {
            method: "GET",
            credentials: "omit",
            cache: "no-store",
            referrer: "https://sol-rng.fandom.com/",
            referrerPolicy: "strict-origin-when-cross-origin"
        }).then(async (response) => {
            if (!response.ok) {
                const details = await response.text().catch(() => "");
                done({
                    ok: false,
                    error: "HTTP " + response.status + " " + response.statusText
                        + (details ? " — " + details.slice(0, 180).replace(/\s+/g, " ") : "")
                });
                return;
            }

            const blob = await response.blob();
            if (!blob.size) {
                done({ok: false, error: "The server returned an empty file."});
                return;
            }

            const type = (blob.type || "").toLowerCase();
            if (type.includes("text/html") || type.includes("application/json")) {
                done({ok: false, error: "The server returned an error page instead of an MP4."});
                return;
            }

            const objectUrl = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = objectUrl;
            link.download = filename;
            link.style.display = "none";
            document.body.appendChild(link);
            link.click();
            link.remove();

            // Keep the object URL alive while the browser begins writing the file.
            setTimeout(() => URL.revokeObjectURL(objectUrl), 120000);
            done({ok: true, size: blob.size, contentType: blob.type || "unknown"});
        }).catch((error) => {
            done({
                ok: false,
                error: String(error) + ". This may be a browser CORS restriction."
            });
        });
    """

    driver.set_script_timeout(timeout)
    result = driver.execute_async_script(script, url, destination.name)
    if not isinstance(result, dict) or not result.get("ok"):
        message = result.get("error", "Unknown browser download failure") if isinstance(result, dict) else str(result)
        raise RuntimeError(message)

    reported_size = int(result.get("size", 0))
    actual_size = wait_for_download(destination, timeout)

    if reported_size and actual_size != reported_size:
        raise RuntimeError(
            f"File size mismatch for {destination.name}: "
            f"browser received {reported_size} bytes, saved {actual_size} bytes."
        )

    return actual_size


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download cutscenes through Firefox, Chrome, or Edge."
    )
    parser.add_argument(
        "--browser",
        choices=("auto", "firefox", "chrome", "edge"),
        default="auto",
        help="Browser to open (default: try Firefox, then Chrome, then Edge).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Maximum seconds to wait for each video (default: 300).",
    )
    parser.add_argument(
        "--cloudflare-timeout",
        type=int,
        default=300,
        help="Maximum seconds to wait for Cloudflare verification (default: 300).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download again even when the file already exists.",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the browser open after successful downloads until you press Enter.",
    )
    args = parser.parse_args()

    if args.timeout < 30 or args.timeout > 3600:
        parser.error("--timeout must be between 30 and 3600 seconds.")
    if args.cloudflare_timeout < 30 or args.cloudflare_timeout > 1800:
        parser.error("--cloudflare-timeout must be between 30 and 1800 seconds.")

    try:
        urls = read_urls(LINKS_FILE)
    except (OSError, UnicodeError) as error:
        print(f"[ERROR] {error}")
        return 1

    if not urls:
        print("[ERROR] No downloadable URLs were found.")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    downloads = build_destinations(urls)

    pending: list[tuple[str, Path]] = []
    already_have = 0
    for url, destination in downloads:
        if destination.is_file() and destination.stat().st_size > 0 and not args.force:
            already_have += 1
        else:
            if args.force and destination.exists():
                try:
                    destination.unlink()
                except OSError as error:
                    print(f"[WARN] Could not remove old {destination.name}: {error}")
                    already_have += 1
                    continue
            pending.append((url, destination))

    print(f"Found {len(urls)} unique cutscene links.")
    print(f"Already downloaded: {already_have}")
    print(f"Remaining: {len(pending)}")
    print(f"Saving to: {OUTPUT_DIR}")

    if not pending:
        print("Everything is already downloaded.")
        return 0

    driver = None
    downloaded = 0
    failed = 0
    waiting_for_cloudflare = False

    try:
        print("\nOpening your browser...")
        driver, selected_browser = create_browser(args.browser, OUTPUT_DIR)
        print(f"Browser opened: {selected_browser}")

        # Do not start downloads until Cloudflare's interstitial has cleared.
        waiting_for_cloudflare = True
        try:
            driver.get(WIKI_START_PAGE)
        except Exception:
            # With eager navigation Selenium may report a load timeout while
            # Cloudflare is still running its JavaScript verification.
            pass

        wait_for_cloudflare(driver, args.cloudflare_timeout)
        waiting_for_cloudflare = False
        print("Wiki is ready. Starting browser-based downloads...\\n")

        for index, (url, destination) in enumerate(pending, start=1):
            try:
                size = browser_download(driver, url, destination, args.timeout)
                downloaded += 1
                print(
                    f"[{index}/{len(pending)}] DOWNLOADED  "
                    f"{destination.name} ({size / 1024 / 1024:.1f} MB)"
                )
            except Exception as error:
                failed += 1
                print(f"[{index}/{len(pending)}] FAILED      {destination.name}: {error}")

    except Exception as error:
        print(f"[ERROR] {error}")
        return 1

    finally:
        if driver is not None:
            # If any request failed, leave the browser visible so the user can
            # inspect the page/error instead of having it disappear immediately.
            if args.keep_open or failed or waiting_for_cloudflare:
                print("\nThe browser is being kept open so you can inspect it.")
                print("Press Enter here when you are ready to close it...")
                try:
                    input()
                except EOFError:
                    print("No interactive terminal detected; closing the browser.")
            else:
                print("\nAll downloads were confirmed. Closing the browser in 5 seconds...")
                time.sleep(5)

            try:
                driver.quit()
            except Exception:
                pass

    print("\nFinished.")
    print(
        f"Downloaded: {downloaded} | Already existed: {already_have} | "
        f"Failed: {failed}"
    )
    if failed:
        print(
            "Some videos were blocked or could not be saved. "
            "The error beside each file shows what the browser reported."
        )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
