#!/usr/bin/env python3
"""
Capture reveal snapshots from cutscene videos using aura-specific scan policies.

Most cutscenes are checked at 5 seconds. Selected unusual reveals are scanned
through 35 seconds, Unknown's eye-shaped reveal is saved at 25 seconds, and
known no-star cutscenes are recorded without forcing a star detection.

By default, direct video URLs are read from selected[].url in
current_cutscene_link_report.json. Use --links to fall back to the TXT list.
Results and the no-star list are rewritten for each fresh scan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np

try:
    from tools.star_detection import detect_star
except ImportError as error:
    raise RuntimeError(
        "Could not import tools.star_detection. Run this script from the "
        "root of the the_thing repository and make sure tools/star_detection.py exists."
    ) from error


BASE_DIR = Path(__file__).resolve().parent
LINKS_FILE = BASE_DIR / "all_cutscene_links.txt"
OUTPUT_DIR = BASE_DIR / "cutscene_snapshots"
REPORT_FILE = OUTPUT_DIR / "star_scan_results.jsonl"
NO_STAR_FILE = OUTPUT_DIR / "auras_without_star.txt"

SNAPSHOT_TIME_SECONDS = 5.0
DEFAULT_MIN_SCORE = 0.48
DETECTION_MAX_SIDE = 960

# These cutscenes reveal late, so scan them beyond the usual 5-second snapshot.
EXTENDED_SCAN_AURAS = {
    "overturehistory",
    "matrixoverdrive",
    "prologue",
    "unknown",
}
EXTENDED_SCAN_START_SECONDS = 1.0
EXTENDED_SCAN_END_SECONDS = 35.0
EXTENDED_SCAN_INTERVAL_SECONDS = 1.0

# User-verified cutscenes that do not contain a star reveal.
KNOWN_NO_STAR_AURAS = {
    "oblivion",
    "ascendant",
    "matrixreality",
}

# Unknown uses an eye-shaped reveal at 25 seconds rather than a star contour.
SPECIAL_REVEAL_TIMES = {"unknown": 25.0}


def normalize_aura_key(name: str) -> str:
    """Normalize aura labels for the small set of cutscene-specific rules."""
    return re.sub(r"[^a-z0-9]+", "", str(name or "").casefold())


def scan_timestamps_for_aura(aura_name: str, duration: float) -> list[float]:
    """Return the timestamps to inspect, using extended scans only where needed."""
    key = normalize_aura_key(aura_name)
    if key in KNOWN_NO_STAR_AURAS or duration <= SNAPSHOT_TIME_SECONDS:
        return []
    if key not in EXTENDED_SCAN_AURAS:
        return [SNAPSHOT_TIME_SECONDS]

    end = min(EXTENDED_SCAN_END_SECONDS, max(0.0, duration - 0.10))
    timestamps = []
    current = EXTENDED_SCAN_START_SECONDS
    while current <= end + 1e-6:
        timestamps.append(round(current, 2))
        current += EXTENDED_SCAN_INTERVAL_SECONDS
    return timestamps


def _sample_star_color(sample: dict) -> tuple[float, float, float] | None:
    """Read a detector-confirmed star's center HSV values."""
    detection = sample.get("detection") if isinstance(sample, dict) else None
    hsv = detection.get("center_hsv") if isinstance(detection, dict) else None
    if not isinstance(hsv, (list, tuple)) or len(hsv) < 3:
        return None
    try:
        hue, saturation, value = (float(component) for component in hsv[:3])
    except (TypeError, ValueError):
        return None
    if saturation < 50.0 or value < 65.0:
        return None
    return hue, saturation, value


def _sample_star_center_percent(sample: dict) -> tuple[float, float] | None:
    """Convert a detector box center to percentages of its source frame."""
    detection = sample.get("detection") if isinstance(sample, dict) else None
    box = detection.get("bbox") if isinstance(detection, dict) else None
    dimensions = sample.get("dimensions") if isinstance(sample, dict) else None
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    if not isinstance(dimensions, (list, tuple)) or len(dimensions) < 2:
        return None
    try:
        width, height = float(dimensions[0]), float(dimensions[1])
        x, y, box_width, box_height = (float(value) for value in box[:4])
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None

    scale = min(1.0, DETECTION_MAX_SIDE / max(width, height))
    detector_width = max(1.0, round(width * scale))
    detector_height = max(1.0, round(height * scale))
    return (
        (x + box_width / 2.0) / detector_width * 100.0,
        (y + box_height / 2.0) / detector_height * 100.0,
    )


def detect_overture_history_transition(samples: list[dict]) -> dict:
    """Confirm Overture : History's detector-verified blue-to-green star."""
    result = {
        "detected": False,
        "reason": "no blue-to-green star-color sequence found",
        "blue_samples": 0,
        "green_samples": 0,
        "color_trace": [],
        "selected_sample": None,
    }
    observations = []
    for sample in samples if isinstance(samples, (list, tuple)) else []:
        color = _sample_star_color(sample)
        center = _sample_star_center_percent(sample)
        if color is None or center is None:
            continue
        hue, saturation, value = color
        label = (
            "blue" if 96.0 <= hue <= 145.0 else
            "green" if 35.0 <= hue <= 86.0 else
            None
        )
        if label is None:
            continue
        try:
            timestamp = float(sample.get("timestamp"))
        except (TypeError, ValueError):
            continue
        observations.append({
            "sample": sample,
            "timestamp": timestamp,
            "hue": hue,
            "saturation": saturation,
            "value": value,
            "label": label,
            "center": center,
        })

    blue = [item for item in observations if item["label"] == "blue"]
    green = [item for item in observations if item["label"] == "green"]
    result["blue_samples"] = len(blue)
    result["green_samples"] = len(green)
    result["color_trace"] = [
        {
            "timestamp_seconds": round(item["timestamp"], 2),
            "color": item["label"],
            "hue": round(item["hue"], 1),
            "saturation": round(item["saturation"], 1),
        }
        for item in observations
    ][:40]

    if not blue or not green:
        result["reason"] = "blue opening phase or green finishing phase was not found"
        return result

    first = observations[0]
    last = observations[-1]
    blue_center = np.median(
        np.asarray([item["center"] for item in blue], dtype=np.float32),
        axis=0,
    )
    green_center = np.median(
        np.asarray([item["center"] for item in green], dtype=np.float32),
        axis=0,
    )
    center_drift = float(np.linalg.norm(blue_center - green_center))
    ordered = (
        first["label"] == "blue"
        and last["label"] == "green"
        and green[0]["timestamp"] > blue[0]["timestamp"]
    )
    same_star = center_drift <= 12.0
    confirmed = ordered and same_star
    result.update({
        "detected": bool(confirmed),
        "reason": (
            "detector-confirmed star changed from blue to green"
            if confirmed else
            "blue/green colors did not form an ordered transition on the same centered star"
        ),
        "center_drift_percent": round(center_drift, 2),
        "selected_sample": green[-1]["sample"] if confirmed else None,
    })
    return result


def detect_matrix_overdrive_transition(
    frames_rgb: list[np.ndarray],
    samples: list[dict],
) -> dict:
    """Reuse Jane's Matrix detector and require a red star on the tracked center."""
    result = {
        "detected": False,
        "reason": "Matrix baseline or delayed red star sample unavailable",
        "color_trace": [],
        "selected_sample": None,
        "red_star_samples": 0,
    }
    valid = []
    for sample in samples if isinstance(samples, (list, tuple)) else []:
        color = _sample_star_color(sample)
        center = _sample_star_center_percent(sample)
        if color is None or center is None:
            continue
        try:
            timestamp = float(sample.get("timestamp"))
        except (TypeError, ValueError):
            continue
        valid.append({
            "sample": sample,
            "timestamp": timestamp,
            "color": color,
            "center": center,
        })
    if not valid:
        return result

    baseline = valid[0]
    baseline_hsv = baseline["sample"]["detection"].get("center_hsv")
    try:
        from tools.session_detection import detect_matrix_overdrive
        matrix_result = detect_matrix_overdrive(
            frames_rgb,
            baseline_hsv,
            baseline["center"],
        )
    except Exception as error:
        result["reason"] = f"Matrix color detector failed: {error}"
        return result

    red = [
        item for item in valid
        if item["color"][0] <= 10.0 or item["color"][0] >= 170.0
    ]
    baseline_center = np.asarray(baseline["center"], dtype=np.float32)
    red_same_star = [
        item for item in red
        if float(np.linalg.norm(
            np.asarray(item["center"], dtype=np.float32) - baseline_center
        )) <= 12.0
        and item["timestamp"] > baseline["timestamp"]
    ]
    result.update({
        "red_star_samples": len(red_same_star),
        "color_trace": matrix_result.get("rgb_trace", []),
        "matrix_detector": {
            key: value for key, value in matrix_result.items()
            if key not in {"detected", "rgb_trace"}
        },
    })
    confirmed = bool(matrix_result.get("detected")) and bool(red_same_star)
    result.update({
        "detected": confirmed,
        "reason": (
            "Matrix-like opening star followed by a sustained red phase"
            if confirmed else
            matrix_result.get("reason", result["reason"])
        ),
        "selected_sample": red_same_star[-1]["sample"] if confirmed else None,
    })
    return result


def filename_from_url(url: str) -> str:
    """Extract a safe video filename from a Fandom CDN URL."""
    parts = [unquote(part) for part in urlsplit(url).path.split("/") if part]
    video_parts = [part for part in parts if part.lower().endswith((".mp4", ".webm", ".mov"))]
    filename = video_parts[-1] if video_parts else "cutscene.mp4"
    filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", filename)
    filename = filename.strip(" .") or "cutscene.mp4"
    stem = filename.rsplit(".", 1)[0].upper()
    reserved = {"CON", "PRN", "AUX", "NUL"} | {
        f"COM{i}" for i in range(1, 10)
    } | {f"LPT{i}" for i in range(1, 10)}
    if stem in reserved:
        filename = f"_{filename}"
    return filename


def clean_aura_name(label: str, url: str) -> str:
    """Turn the # label into a readable aura name."""
    value = (label or filename_from_url(url)).strip()
    for extension in (".mp4", ".webm", ".mov"):
        if value.lower().endswith(extension):
            value = value[:-len(extension)]
            break
    value = value.replace("_", " ").replace("-", " ")
    value = re.sub(r"\s+", " ", value).strip(" .")
    return value or Path(filename_from_url(url)).stem


def read_entries(file_path: Path) -> list[tuple[str, str]]:
    """Read comment-label/URL pairs, ignoring labels as non-download lines."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Link file not found: {file_path}")

    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    pending_label = ""

    with file_path.open("r", encoding="utf-8-sig") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                pending_label = line[1:].strip()
                continue
            if not line.lower().startswith(("http://", "https://")):
                print(f"[WARN] Ignoring non-URL line {line_number}: {line}")
                continue
            if line in seen:
                pending_label = ""
                continue

            seen.add(line)
            entries.append((pending_label or filename_from_url(line), line))
            pending_label = ""

    return entries



def read_report_entries(report_path: Path) -> tuple[list[tuple[str, str]], dict[str, str], dict]:
    """Read direct cutscene video URLs from selected[].url in the JSON report.

    Deliberately do not fall back to article_url: the 'url' property is the
    direct cutscene video source this scanner needs.
    """
    if not report_path.is_file():
        raise FileNotFoundError(f"Cutscene report not found: {report_path}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{report_path.name} is not valid JSON "
            f"(line {error.lineno}, column {error.colno})."
        ) from error

    if not isinstance(report, dict) or not isinstance(report.get("selected"), list):
        raise ValueError("The report must contain a 'selected' list.")

    entries: list[tuple[str, str]] = []
    tiers_by_url: dict[str, str] = {}
    seen_urls: set[str] = set()
    ignored = []
    for row in report["selected"]:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        url = str(row.get("url") or "").strip()
        if not name or not url:
            ignored.append(name or "(unnamed row)")
            continue
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or re.search(r"\\.(?:mp4|webm|mov)(?:/|$)", parsed.path.lower()) is None
        ):
            ignored.append(name)
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        entries.append((name, url))
        tiers_by_url[url] = str(row.get("tier") or "Unknown")

    if not entries:
        raise ValueError(
            "No direct cutscene video URLs were found in selected[].url. "
            "The scanner does not use article_url or suggestion candidates."
        )

    metadata = {
        "generated_at": str(report.get("generated_at") or ""),
        "wiki_auras": (
            report.get("counts", {}).get("wiki_auras")
            if isinstance(report.get("counts"), dict) else None
        ),
        "ignored_rows": ignored,
    }
    return entries, tiers_by_url, metadata


def build_destinations(entries: list[tuple[str, str]]) -> list[tuple[str, str, Path]]:
    """Create a unique PNG filename per URL and keep its aura label."""
    filenames = [filename_from_url(url) for _label, url in entries]
    counts = Counter(name.casefold() for name in filenames)
    results: list[tuple[str, str, Path]] = []

    for (label, url), filename in zip(entries, filenames):
        stem = Path(filename).stem
        if counts[filename.casefold()] > 1:
            suffix = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
            stem = f"{stem}_{suffix}"
        results.append((clean_aura_name(label, url), url, OUTPUT_DIR / f"{stem}.png"))
    return results


def find_librewolf_binary() -> Path | None:
    """Find a standard Windows LibreWolf installation."""
    found = shutil.which("librewolf") or shutil.which("librewolf.exe")
    if found:
        return Path(found)

    candidates = [
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Programs" / "LibreWolf" / "librewolf.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "LibreWolf" / "librewolf.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def create_browser(browser_name: str):
    """Start a visible controlled browser session, preferring LibreWolf."""
    try:
        from selenium import webdriver
    except ImportError as error:
        raise RuntimeError(
            "Selenium is not installed. Run: py -m pip install -r requirements-download.txt"
        ) from error

    choices = (
        ["librewolf", "firefox", "chrome", "edge"]
        if browser_name == "auto"
        else [browser_name]
    )
    errors: list[str] = []

    for choice in choices:
        try:
            if choice in ("librewolf", "firefox"):
                options = webdriver.FirefoxOptions()
                if choice == "librewolf":
                    binary = find_librewolf_binary()
                    if binary is None:
                        raise FileNotFoundError(
                            "LibreWolf was not found in a standard Windows install location."
                        )
                    options.binary_location = str(binary)

                options.set_preference("media.autoplay.default", 0)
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

            driver.set_page_load_timeout(90)
            return driver, choice

        except Exception as error:
            errors.append(f"{choice}: {error}")

    details = "\n".join(f"  - {item}" for item in errors)
    raise RuntimeError(
        "Could not start a supported browser. Install LibreWolf, Firefox, Chrome, or Edge.\n"
        f"{details}"
    )


def open_video(driver, url: str, timeout: int) -> tuple[object, float]:
    """Open the direct video URL and wait for its video element and duration."""
    try:
        driver.get(url)
    except Exception as error:
        try:
            current_url = driver.current_url
        except Exception:
            raise RuntimeError(f"Browser could not open the video URL: {error}") from error
        if urlsplit(current_url).netloc.lower() != urlsplit(url).netloc.lower():
            raise RuntimeError(
                f"Browser navigated to {current_url}, not the requested video URL."
            ) from error

    check_script = r"""
        const title = (document.title || "").toLowerCase();
        const body = (document.body?.innerText || "").toLowerCase().slice(0, 4000);
        const challengePhrases = [
            "just a moment",
            "checking your browser",
            "verify you are human",
            "performing security verification",
            "please wait while we verify"
        ];
        const challenge = challengePhrases.some((phrase) =>
            title.includes(phrase) || body.includes(phrase)
        );
        const video = document.querySelector("video");
        return {
            challenge,
            hasVideo: Boolean(video),
            duration: video && Number.isFinite(video.duration) ? video.duration : 0,
            readyState: video ? video.readyState : 0,
            title: document.title || "(loading video)"
        };
    """

    deadline = time.monotonic() + timeout
    last_message = None
    while time.monotonic() < deadline:
        try:
            state = driver.execute_script(check_script)
        except Exception as error:
            state = {"challenge": True, "hasVideo": False, "title": str(error)}

        if (
            isinstance(state, dict)
            and state.get("hasVideo")
            and float(state.get("duration") or 0) > 0
            and int(state.get("readyState") or 0) >= 1
        ):
            video = driver.find_element("css selector", "video")
            return video, float(state["duration"])

        if isinstance(state, dict):
            if state.get("challenge"):
                message = "Cloudflare verification is still in progress; complete it in LibreWolf."
            elif not state.get("hasVideo"):
                message = f"Waiting for the video player ({state.get('title', 'loading')})."
            else:
                message = "Waiting for video metadata."
        else:
            message = "Waiting for video page..."
        if message != last_message:
            print(f"  {message}")
            last_message = message
        time.sleep(1)

    raise TimeoutError(
        f"Video did not become ready within {timeout} seconds. "
        "The browser will remain open so you can inspect it."
    )


def seek_to_timestamp(driver, video, target_seconds: float) -> float:
    """Seek to a requested timestamp and wait until that frame is decoded."""
    script = r"""
        const video = arguments[0];
        const target = Number(arguments[1]);
        const finish = arguments[arguments.length - 1];

        const waitFor = (eventName, milliseconds) => new Promise((resolve, reject) => {
            let done = false;
            const cleanup = () => {
                clearTimeout(timer);
                video.removeEventListener(eventName, onEvent);
            };
            const onEvent = () => {
                if (done) return;
                done = true;
                cleanup();
                resolve();
            };
            const timer = setTimeout(() => {
                if (done) return;
                done = true;
                cleanup();
                reject(new Error("Timed out waiting for " + eventName));
            }, milliseconds);
            video.addEventListener(eventName, onEvent, {once: true});
        });

        (async () => {
            try {
                video.pause();
                if (!Number.isFinite(target) || target < 0 || video.duration <= target) {
                    throw new Error("Video does not reach " + target + " seconds.");
                }

                if (Math.abs(video.currentTime - target) > 0.01) {
                    const seeked = waitFor("seeked", 15000);
                    video.currentTime = target;
                    await seeked;
                }

                if (video.readyState < 2) {
                    await waitFor("loadeddata", 15000);
                }

                await new Promise(resolve => requestAnimationFrame(
                    () => requestAnimationFrame(resolve)
                ));
                video.pause();
                finish({ok: true, time: video.currentTime});
            } catch (error) {
                finish({ok: false, error: String(error)});
            }
        })();
    """

    driver.set_script_timeout(25)
    result = driver.execute_async_script(script, video, float(target_seconds))
    if not isinstance(result, dict) or not result.get("ok"):
        reason = result.get("error", "Could not seek to requested timestamp") if isinstance(result, dict) else str(result)
        raise RuntimeError(reason)

    actual_time = float(result.get("time", 0.0))
    if abs(actual_time - float(target_seconds)) > 0.10:
        raise RuntimeError(
            f"Browser landed at {actual_time:.3f}s instead of {target_seconds:.1f}s."
        )
    return actual_time


def scan_cutscene_reveal(
    driver,
    video,
    duration: float,
    aura_name: str,
    minimum_score: float,
) -> dict:
    """Find the strongest star frame, or preserve the known eye-shaped reveal."""
    key = normalize_aura_key(aura_name)
    if key in KNOWN_NO_STAR_AURAS:
        return {
            "status": "KNOWN_NO_STAR",
            "timestamp": None,
            "png_data": None,
            "detection": None,
            "dimensions": (0, 0),
            "sampled_timestamps": [],
            "reason": "User-verified cutscene has no star reveal.",
        }

    if duration <= SNAPSHOT_TIME_SECONDS:
        return {
            "status": "NO_STAR",
            "timestamp": None,
            "png_data": None,
            "detection": None,
            "dimensions": (0, 0),
            "sampled_timestamps": [],
            "reason": "Video is shorter than the default 5-second snapshot time.",
        }

    timestamps = scan_timestamps_for_aura(aura_name, duration)
    best = None
    special_sample = None
    star_samples = []
    matrix_frames_rgb = []

    for target in timestamps:
        actual_time = seek_to_timestamp(driver, video, target)
        png_data, detection, dimensions = take_snapshot_and_detect(
            video,
            minimum_score,
        )

        if key == "matrixoverdrive":
            encoded = np.frombuffer(png_data, dtype=np.uint8)
            frame_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if frame_bgr is not None and frame_bgr.size:
                height, width = frame_bgr.shape[:2]
                max_side = max(width, height)
                if max_side > 480:
                    scale = 480.0 / float(max_side)
                    frame_bgr = cv2.resize(
                        frame_bgr,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                matrix_frames_rgb.append(
                    cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                )

        if key in SPECIAL_REVEAL_TIMES and abs(
            target - SPECIAL_REVEAL_TIMES[key]
        ) < 0.01:
            special_sample = {
                "timestamp": actual_time,
                "png_data": png_data,
                "dimensions": dimensions,
            }

        if detection is not None:
            candidate = {
                "status": "STAR_FOUND",
                "timestamp": actual_time,
                "png_data": png_data,
                "detection": detection,
                "dimensions": dimensions,
                "sampled_timestamps": timestamps,
                "reason": None,
            }
            star_sample = {
                "timestamp": actual_time,
                "png_data": png_data,
                "dimensions": dimensions,
                "detection": detection,
            }
            star_samples.append(star_sample)
            if (
                best is None
                or float(detection.get("score") or 0.0)
                > float(best["detection"].get("score") or 0.0)
            ):
                best = candidate

    if key == "overturehistory":
        transition = detect_overture_history_transition(star_samples)
        if transition["detected"]:
            selected = transition["selected_sample"]
            return {
                "status": "COLOR_TRANSITION_FOUND",
                "timestamp": selected["timestamp"],
                "png_data": selected["png_data"],
                "detection": selected["detection"],
                "dimensions": selected["dimensions"],
                "sampled_timestamps": timestamps,
                "color_transition": {
                    item: value for item, value in transition.items()
                    if item != "selected_sample"
                },
                "reason": transition["reason"],
            }

    if key == "matrixoverdrive":
        transition = detect_matrix_overdrive_transition(
            matrix_frames_rgb,
            star_samples,
        )
        if transition["detected"]:
            selected = transition["selected_sample"]
            return {
                "status": "COLOR_TRANSITION_FOUND",
                "timestamp": selected["timestamp"],
                "png_data": selected["png_data"],
                "detection": selected["detection"],
                "dimensions": selected["dimensions"],
                "sampled_timestamps": timestamps,
                "color_transition": {
                    item: value for item, value in transition.items()
                    if item != "selected_sample"
                },
                "reason": transition["reason"],
            }

    # The user identified Unknown's real reveal at 25s as an eye, so this
    # exact frame takes priority over unrelated star-like shapes elsewhere.
    if special_sample is not None:
        return {
            "status": "SPECIAL_REVEAL",
            **special_sample,
            "detection": None,
            "sampled_timestamps": timestamps,
            "reason": (
                "Saved the user-identified eye-shaped reveal at 25 seconds; "
                "it is not required to pass the star-contour detector."
            ),
        }

    if best is not None:
        return best

    return {
        "status": "NO_STAR",
        "timestamp": None,
        "png_data": None,
        "detection": None,
        "dimensions": (0, 0),
        "sampled_timestamps": timestamps,
        "reason": (
            "No star-shaped contour passed the detector threshold in the "
            "timestamps sampled."
        ),
    }

def take_snapshot_and_detect(video, minimum_score: float) -> tuple[bytes, dict | None, tuple[int, int]]:
    """Take the full-resolution screenshot and run Jane's detector on a resized copy."""
    png_data = video.screenshot_as_png
    frame = cv2.imdecode(np.frombuffer(png_data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise RuntimeError("Could not decode the browser video screenshot.")

    height, width = frame.shape[:2]
    max_side = max(width, height)
    if max_side > DETECTION_MAX_SIDE:
        scale = DETECTION_MAX_SIDE / float(max_side)
        detector_frame = cv2.resize(
            frame,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        detector_frame = frame

    detection = detect_star(detector_frame)
    if detection is not None and float(detection.get("score") or 0.0) < minimum_score:
        detection = None

    return png_data, detection, (width, height)


def write_no_star_list(names: list[str]) -> None:
    """Rewrite the aura no-star list after each processed video."""
    unique_names = list(dict.fromkeys(names))
    content = "\n".join(unique_names)
    NO_STAR_FILE.write_text(content + ("\n" if content else ""), encoding="utf-8")


def append_report(item: dict) -> None:
    """Append one result immediately so progress survives interruption."""
    with REPORT_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")
        file.flush()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan the usual 5-second frame plus selected delayed reveals and save detected cutscenes."
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=BASE_DIR / "current_cutscene_link_report.json",
        help="JSON report; reads direct video URLs from each selected row's url field.",
    )
    parser.add_argument(
        "--links",
        type=Path,
        default=None,
        help="Optional legacy comment/URL TXT list instead of the JSON report.",
    )
    parser.add_argument(
        "--browser",
        choices=("auto", "librewolf", "firefox", "chrome", "edge"),
        default="auto",
        help="Browser to open (default: try LibreWolf first).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help="Minimum star detector score from 0 to 1 (default: 0.48).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Maximum seconds to wait for each video/verification (default: 300).",
    )
    parser.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the browser open after processing until Enter is pressed.",
    )
    args = parser.parse_args()

    if not 0.0 <= args.min_score <= 1.0:
        parser.error("--min-score must be between 0 and 1.")
    if args.timeout < 30 or args.timeout > 3600:
        parser.error("--timeout must be between 30 and 3600 seconds.")

    entries: list[tuple[str, str]]
    tiers_by_url: dict[str, str] = {}
    report_metadata = {}
    if args.links is not None:
        links_file = args.links.expanduser()
        if not links_file.is_absolute():
            links_file = BASE_DIR / links_file
        try:
            entries = read_entries(links_file)
        except (OSError, UnicodeError) as error:
            print(f"[ERROR] {error}")
            return 1
        source_label = f"TXT link list: {links_file}"
    else:
        report_path = args.report.expanduser()
        if not report_path.is_absolute():
            report_path = BASE_DIR / report_path
        try:
            entries, tiers_by_url, report_metadata = read_report_entries(report_path)
        except (OSError, UnicodeError, ValueError) as error:
            print(f"[ERROR] {error}")
            return 1
        source_label = f"Cutscene report: {report_path}"

    if not entries:
        print("[ERROR] No direct cutscene video URLs were found.")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = build_destinations(entries)

    # This is a fresh scan pass, so old reports/lists are replaced.
    REPORT_FILE.write_text("", encoding="utf-8")
    NO_STAR_FILE.write_text("", encoding="utf-8")

    print(source_label)
    if report_metadata:
        print(f"Report generated: {report_metadata.get('generated_at') or 'unknown'}")
        ignored_count = len(report_metadata.get("ignored_rows") or [])
        if ignored_count:
            print(f"[INFO] Skipped {ignored_count} selected row(s) without a valid direct video URL.")
    print(f"Found {len(jobs)} unique direct cutscene video links.")
    print(
        f"Checking {SNAPSHOT_TIME_SECONDS:.1f}s by default; "
        f"extended cutscenes scan up to {EXTENDED_SCAN_END_SECONDS:.1f}s."
    )
    print(
        "Known no-star cutscenes: "
        + ", ".join(sorted(KNOWN_NO_STAR_AURAS))
    )
    print(f"Star threshold: {args.min_score:.2f}")
    print(f"PNG snapshots: {OUTPUT_DIR}")
    print(f"Auras without a star: {NO_STAR_FILE}")

    driver = None
    captured = 0
    no_star = 0
    special_reveals = 0
    color_transitions = 0
    failed = 0
    no_star_names: list[str] = []
    keep_browser_open = False

    try:
        print("\nOpening browser...")
        driver, selected_browser = create_browser(args.browser)
        print(f"Browser opened: {selected_browser}\n")

        for index, (aura_name, url, destination) in enumerate(jobs, start=1):
            print(f"[{index}/{len(jobs)}] {aura_name}")
            try:
                video, duration = open_video(driver, url, args.timeout)
                result = scan_cutscene_reveal(
                    driver,
                    video,
                    duration,
                    aura_name,
                    args.min_score,
                )
                status = result["status"]
                detection = result.get("detection")
                actual_time = result.get("timestamp")
                png_data = result.get("png_data")
                dimensions = result.get("dimensions") or (0, 0)

                if status in {"STAR_FOUND", "SPECIAL_REVEAL", "COLOR_TRANSITION_FOUND"}:
                    destination.write_bytes(png_data)
                    captured += 1
                    if status == "STAR_FOUND":
                        print(
                            f"  STAR FOUND at {actual_time:.2f}s "
                            f"(score {float(detection['score']):.3f}; "
                            f"{dimensions[0]}x{dimensions[1]})"
                        )
                    elif status == "COLOR_TRANSITION_FOUND":
                        color_transitions += 1
                        print(
                            f"  COLOR TRANSITION FOUND at {actual_time:.2f}s "
                            f"(score {float(detection['score']):.3f}; "
                            f"{dimensions[0]}x{dimensions[1]})"
                        )
                    else:
                        special_reveals += 1
                        print(
                            f"  SPECIAL REVEAL saved at {actual_time:.2f}s "
                            f"(user-identified eye-shaped reveal; "
                            f"{dimensions[0]}x{dimensions[1]})"
                        )
                else:
                    # A stale star snapshot must not survive a no-star result.
                    destination.unlink(missing_ok=True)
                    no_star_names.append(aura_name)
                    write_no_star_list(no_star_names)
                    no_star += 1
                    if status == "KNOWN_NO_STAR":
                        print("  KNOWN NO-STAR CUTSCENE — skipped star detection")
                    else:
                        print(
                            "  NO STAR FOUND in sampled frames "
                            f"({len(result.get('sampled_timestamps', []))} timestamps)"
                        )

                append_report({
                    "aura": aura_name,
                    "file": destination.name if png_data is not None else None,
                    "url": url,
                    "tier": tiers_by_url.get(url),
                    "status": status,
                    "timestamp_seconds": (
                        round(actual_time, 3) if actual_time is not None else None
                    ),
                    "video_duration_seconds": round(duration, 3),
                    "score": (
                        round(float(detection["score"]), 4)
                        if detection is not None else None
                    ),
                    "dimensions": list(dimensions),
                    "sampled_timestamps_seconds": result.get("sampled_timestamps", []),
                    "color_transition": result.get("color_transition"),
                    "reason": result.get("reason"),
                })

            except Exception as error:
                failed += 1
                keep_browser_open = True
                append_report({
                    "aura": aura_name,
                    "file": destination.name,
                    "url": url,
                    "tier": tiers_by_url.get(url),
                    "status": "ERROR",
                    "reason": str(error),
                })
                print(f"  ERROR: {error}")

    except Exception as error:
        keep_browser_open = True
        print(f"[ERROR] {error}")
        return 1

    finally:
        if driver is not None:
            if args.keep_open or keep_browser_open:
                print("\nBrowser left open for inspection. Press Enter here to close it...")
                try:
                    input()
                except EOFError:
                    print("No interactive terminal detected; closing browser.")
            else:
                print("\nAll videos processed. Closing browser in 5 seconds...")
                time.sleep(5)

            try:
                driver.quit()
            except Exception:
                pass

    print("\nFinished.")
    print(
        f"Snapshots saved: {captured} | No-star cutscenes: {no_star} | "
        f"Special reveals: {special_reveals} | Color transitions: {color_transitions} | "
        f"Errors: {failed}"
    )
    print(f"Aura list written to: {NO_STAR_FILE}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
