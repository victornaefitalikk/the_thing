"""Low-overhead recognition of the persistent Sol's RNG biome label.

The detector reads only the lower-left portion of a captured Roblox frame.
OCR is lazy-loaded and called by Jane's background worker, not the Qt UI thread.
"""
from __future__ import annotations

import re
import sys
import threading
from difflib import SequenceMatcher

import cv2
import numpy as np


BIOME_NAMES = (
    "NORMAL",
    "WINDY",
    "SNOWY",
    "RAINY",
    "SANDSTORM",
    "HELL",
    "STARFALL",
    "HEAVEN",
    "LOST FOREST",
    "CORRUPTION",
    "NULL",
    "GLITCHED",
    "DREAMSPACE",
    "CYBERSPACE",
    "SINGULARITY",
    "THE RADIANT FOREST",
    "PUMPKIN MOON",
    "GRAVEYARD",
    "BLAZING SUN",
    "BLOOD RAIN",
    "AURORA",
    "EGGLAND",
    "INCINERATOR",
)

RARE_BIOMES = frozenset({
    "GLITCHED",
    "DREAMSPACE",
    "CYBERSPACE",
    "SINGULARITY",
    "THE RADIANT FOREST",
})

EVENT_BIOMES = frozenset({
    "PUMPKIN MOON",
    "GRAVEYARD",
    "BLAZING SUN",
    "BLOOD RAIN",
    "AURORA",
    "EGGLAND",
    "INCINERATOR",
})

BIOME_STATS = {
    "WINDY": {
        "spawn": "1 in 500 per second (0.2%/s)",
        "duration": "2 minutes",
        "breakthrough_multiplier": "3x",
    },
    "SNOWY": {
        "spawn": "1 in 600 per second (about 0.166%/s)",
        "duration": "2 minutes",
        "breakthrough_multiplier": "3x",
    },
    "RAINY": {
        "spawn": "1 in 750 per second (about 0.133%/s)",
        "duration": "2 minutes",
        "breakthrough_multiplier": "4x",
    },
    "SANDSTORM": {
        "spawn": "1 in 3,000 per second (about 0.033%/s)",
        "duration": "10 minutes 50 seconds",
        "breakthrough_multiplier": "4x",
    },
    "HELL": {
        "spawn": "1 in 6,666 per second (about 0.015%/s)",
        "duration": "11 minutes 6 seconds",
        "breakthrough_multiplier": "6x",
    },
    "STARFALL": {
        "spawn": "1 in 7,500 per second (about 0.013%/s)",
        "duration": "10 minutes 50 seconds",
        "breakthrough_multiplier": "5x",
    },
    "HEAVEN": {
        "spawn": "1 in 7,777 per second (about 0.0128584%/s)",
        "duration": "4 minutes",
        "breakthrough_multiplier": "5x",
    },
    "LOST FOREST": {
        "spawn": "1 in 8,128 per second (about 0.012303149%/s)",
        "duration": "7 minutes 30 seconds",
        "breakthrough_multiplier": "2x",
    },
    "CORRUPTION": {
        "spawn": "1 in 9,000 per second (about 0.0111%/s)",
        "duration": "10 minutes 50 seconds",
        "breakthrough_multiplier": "5x",
    },
    "NULL": {
        "spawn": "1 in 10,100 per second (about 0.0075%/s)",
        "duration": "1 minute 39 seconds",
        "breakthrough_multiplier": "1000x",
    },
    "SINGULARITY": {
        "spawn": "1 in 100 chance (1%) to replace STARFALL",
    },
    "THE RADIANT FOREST": {
        "spawn": "Use Condensed Memory during LOST FOREST at night",
        "duration": "15 minutes",
    },
    "CYBERSPACE": {
        "spawn": "1 in 5,000 (0.02%) when using a Strange Controller or Biome Randomizer",
        "duration": "12 minutes",
        "breakthrough_multiplier": "2x",
    },
    "DREAMSPACE": {
        "spawn": "1 in 3,500,000 per second during NORMAL (about 0.00002857%/s)",
        "duration": "3 minutes 12 seconds",
    },
    "GLITCHED": {
        "spawn": "1 in 30,000 chance at each biome change",
    },
}


def format_biome_description(name: str, description: str | None = None) -> str:
    """Format a biome summary with only the verified stats available locally."""
    biome_name = str(name or "").strip().upper()
    summary = str(
        description
        or BIOME_DESCRIPTIONS.get(
            biome_name,
            "A Sol's RNG biome has appeared.",
        )
    ).strip()
    facts = BIOME_STATS.get(biome_name, {})
    lines = []
    if facts.get("spawn"):
        lines.append(f"**Spawn:** {facts['spawn']}")
    if facts.get("duration"):
        lines.append(f"**Duration:** {facts['duration']}")
    if facts.get("breakthrough_multiplier"):
        lines.append(
            f"**Breakthrough multiplier:** {facts['breakthrough_multiplier']}"
        )
    if lines:
        summary += "\n\n" + "\n".join(lines)
    return summary


BIOME_DESCRIPTIONS = {
    "NORMAL": "The standard Sol's RNG biome. No special biome effects are active.",
    "WINDY": "Wind moves the leaves across the island. The wind flow travels east.",
    "SNOWY": "The ground turns white and a thin mist covers the island.",
    "RAINY": "Rain falls across the island beneath a gray, cloudy atmosphere.",
    "SANDSTORM": "A sandy desert-like atmosphere covers the island.",
    "HELL": "A hell-themed atmosphere transforms the island's foliage and water.",
    "STARFALL": "A dark blue, star-filled atmosphere covers the island.",
    "HEAVEN": "A yellow atmosphere and mist transform the island.",
    "LOST FOREST": "A deep green forest atmosphere surrounds the island.",
    "CORRUPTION": "Purple fog and particles cover the island.",
    "NULL": "A dark, unusual atmosphere takes over the island.",
    "GLITCHED": "The island's environment and interface become corrupted.",
    "DREAMSPACE": "A pink, dreamlike atmosphere surrounds the island.",
    "CYBERSPACE": "A digital-themed biome with its own atmosphere.",
    "SINGULARITY": "A rare biome associated with the Singularity Catalyst.",
    "THE RADIANT FOREST": "A rare forest biome associated with the Lost Forest.",
    "PUMPKIN MOON": "A Halloween-themed event biome.",
    "GRAVEYARD": "A Halloween-themed event biome.",
    "BLAZING SUN": "A summer event biome with a blazing sun theme.",
    "BLOOD RAIN": "An event biome with a blood-red rain effect.",
    "AURORA": "An event biome featuring aurora effects.",
    "EGGLAND": "An event biome with an egg-themed environment.",
    "INCINERATOR": "An event biome with an intense fire-themed environment.",
}

_ALIASES = {
    "LOST FLOREST": "LOST FOREST",
    "RADIANT FOREST": "THE RADIANT FOREST",
    "THE RADIANT FLOREST": "THE RADIANT FOREST",
    "CYBER SPACE": "CYBERSPACE",
    "PUMPKINMOON": "PUMPKIN MOON",
    "BLAZINGSUN": "BLAZING SUN",
    "BLOODRAIN": "BLOOD RAIN",
}

_OCR_ENGINE = None
_OCR_ENGINE_ERROR: str | None = None
_OCR_ENGINE_INITIALIZATION_ATTEMPTED = False
_OCR_ENGINE_LOCK = threading.Lock()

# Sol's RNG displays the persistent biome label in the lower-left HUD.
# At 1920x1080 this is approximately 853x117 px, shifted upward.
# The preview outline is generated from these exact same bounds.
_BIOME_ROI_LEFT = 0.0
_BIOME_ROI_RIGHT = 853.0 / 1920.0
_BIOME_ROI_TOP = 0.78
_BIOME_ROI_BOTTOM = 0.8883333333


def is_biome_ocr_engine_error(reason: str | None) -> bool:
    """Identify fatal OCR failures that must not be retried in a loop."""
    message = str(reason or "").casefold()
    return any(
        marker in message
        for marker in (
            "ocr is not installed",
            "could not load rapidocr",
            "initialization failed",
            "inference failed",
            "unsupported det.lang_type",
        )
    )


def _compact(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def match_biome_text(text: str) -> str | None:
    """Resolve the bracketed biome label from OCR text, allowing minor OCR noise."""
    raw = str(text or "").upper()
    if not raw.strip():
        return None

    # GLITCHED replaces/corrupts the normal biome label. The distinctive
    # SERVER INFO alert shown by the user is a secondary signal for this biome.
    if "SERVER INFO" in raw:
        return "GLITCHED"

    compact_text = _compact(raw)
    canonical = sorted(BIOME_NAMES, key=len, reverse=True)
    aliases = sorted(_ALIASES, key=len, reverse=True)

    for alias in aliases:
        if _compact(alias) in compact_text:
            return _ALIASES[alias]

    for name in canonical:
        if _compact(name) in compact_text:
            return name

    # OCR occasionally drops the brackets or inserts one space into a
    # stylized word. Compare compact tokens, but demand a conservative score.
    candidates = re.findall(r"[A-Z0-9]{3,}", raw)
    candidates.extend(
        re.findall(r"\[[^\]]{3,32}\]", raw)
    )
    best_name = None
    best_score = 0.0
    second_score = 0.0
    for candidate in candidates:
        candidate_compact = _compact(candidate)
        if not candidate_compact:
            continue
        for name in canonical:
            target = _compact(name)
            score = SequenceMatcher(None, candidate_compact, target).ratio()
            if score > best_score:
                second_score = best_score
                best_score = score
                best_name = name
            elif score > second_score:
                second_score = score

    if best_name and best_score >= 0.84 and best_score - second_score >= 0.06:
        return best_name
    return None


def extract_biome_roi(frame_rgb: np.ndarray) -> np.ndarray | None:
    """Crop and enlarge the lower-left biome label for reliable small-text OCR."""
    if (
        not isinstance(frame_rgb, np.ndarray)
        or frame_rgb.size == 0
        or frame_rgb.ndim != 3
        or frame_rgb.shape[2] < 3
    ):
        return None

    height, width = frame_rgb.shape[:2]
    if width < 64 or height < 64:
        return None

    # The biome label is a single bracketed line in the bottom-left HUD.
    # Keep a generous horizontal margin for long labels such as
    # [THE RADIANT FOREST], but discard most of the unrelated game screen.
    left = int(round(width * _BIOME_ROI_LEFT))
    right = int(round(width * _BIOME_ROI_RIGHT))
    top = int(round(height * _BIOME_ROI_TOP))
    bottom = int(round(height * _BIOME_ROI_BOTTOM))
    crop = np.ascontiguousarray(frame_rgb[top:bottom, left:right, :3])
    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(6, 6),
    ).apply(gray)

    # Enlarge the label area before RapidOCR's detector sees it. The OCR
    # detector itself normalizes the short side to its configured minimum,
    # so targeting 360 px here gives small 720p/1080p HUD text useful scale
    # without creating a needlessly huge image.
    target_short_side = 360.0
    scale = min(3.0, max(1.0, target_short_side / max(1, min(gray.shape[:2]))))
    if scale > 1.01:
        gray = cv2.resize(
            gray,
            (
                max(1, int(round(gray.shape[1] * scale))),
                max(1, int(round(gray.shape[0] * scale))),
            ),
            interpolation=cv2.INTER_CUBIC,
        )

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _ocr_engine_params(engine_type, model_type, ocr_version) -> dict:
    """Return a lightweight English OCR config using RapidOCR's enum values."""
    return {
        "Det.engine_type": engine_type.ONNXRUNTIME,
        "Det.lang_type": "en",
        "Det.model_type": model_type.SMALL,
        "Det.ocr_version": ocr_version.PPOCRV6,
        "Det.thresh": 0.25,
        "Det.box_thresh": 0.35,
        "Det.unclip_ratio": 1.8,
        "Det.use_dilation": True,
        "Rec.engine_type": engine_type.ONNXRUNTIME,
        "Rec.lang_type": "en",
        "Rec.model_type": model_type.SMALL,
        "Rec.ocr_version": ocr_version.PPOCRV6,
        "Global.max_side_len": 2400,
        "Global.text_score": 0.35,
        "Global.log_level": "error",
        "EngineConfig.onnxruntime.intra_op_num_threads": 1,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }


def _get_ocr_engine():
    global _OCR_ENGINE, _OCR_ENGINE_ERROR
    global _OCR_ENGINE_INITIALIZATION_ATTEMPTED

    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    if _OCR_ENGINE_ERROR is not None:
        raise RuntimeError(_OCR_ENGINE_ERROR)

    with _OCR_ENGINE_LOCK:
        if _OCR_ENGINE is not None:
            return _OCR_ENGINE
        if _OCR_ENGINE_ERROR is not None:
            raise RuntimeError(_OCR_ENGINE_ERROR)
        if _OCR_ENGINE_INITIALIZATION_ATTEMPTED:
            raise RuntimeError(
                "RapidOCR initialization already failed in this app process; "
                "restart Jane after fixing the OCR installation."
            )

        # Never repeatedly construct a partially initialized native inference
        # engine. If setup fails, cache the failure for the life of this process.
        _OCR_ENGINE_INITIALIZATION_ATTEMPTED = True
        try:
            from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR
            _OCR_ENGINE = RapidOCR(
                params=_ocr_engine_params(EngineType, ModelType, OCRVersion)
            )
        except ImportError as exc:
            missing_module = getattr(exc, "name", None)
            missing_detail = (
                f"Missing module: {missing_module}. "
                if missing_module else ""
            )
            interpreter = sys.executable
            # A GUI launch may use pythonw.exe; use its matching console
            # interpreter in the copyable pip command.
            if interpreter.casefold().endswith("pythonw.exe"):
                interpreter = interpreter[:-len("pythonw.exe")] + "python.exe"
            _OCR_ENGINE_ERROR = (
                "Could not load RapidOCR in Jane's Python environment. "
                f"Python: {sys.version.split()[0]}. "
                f"Executable: {sys.executable}. "
                f"{missing_detail}"
                f"ImportError: {exc}. "
                "Install requirements for this exact interpreter with: "
                f'"{interpreter}" -m pip install -r requirements.txt'
            )
            raise RuntimeError(_OCR_ENGINE_ERROR) from exc
        except Exception as exc:
            _OCR_ENGINE_ERROR = (
                "RapidOCR initialization failed once and has been disabled "
                f"for this process: {type(exc).__name__}: {exc}"
            )
            raise RuntimeError(_OCR_ENGINE_ERROR) from exc

    return _OCR_ENGINE


def detect_biome_from_frame(
    frame_rgb: np.ndarray,
    *,
    engine=None,
    include_preview: bool = False,
) -> dict:
    """Read the bracketed biome label from an enlarged lower-left RGB crop."""
    result = {
        "biome": None,
        "raw_text": "",
        "confidence": 0.0,
        "reason": "No biome text found in the lower-left status area.",
        "frame_size": None,
        "roi_size": None,
        "frame_preview": None,
        "ocr_preview": None,
        "binary_preview": None,
    }
    if isinstance(frame_rgb, np.ndarray) and frame_rgb.ndim >= 2:
        result["frame_size"] = [
            int(frame_rgb.shape[1]), int(frame_rgb.shape[0])
        ]
    roi = extract_biome_roi(frame_rgb)
    if roi is None:
        result["reason"] = "No usable Roblox frame or crop for biome detection."
        return result
    result["roi_size"] = [int(roi.shape[1]), int(roi.shape[0])]
    if include_preview:
        # The OCR input itself can also be used for the preview; avoid a
        # second full crop copy when the live preview is closed.
        result["ocr_preview"] = roi

    if include_preview and isinstance(frame_rgb, np.ndarray) and frame_rgb.ndim == 3:
        height, width = frame_rgb.shape[:2]
        left = int(round(width * _BIOME_ROI_LEFT))
        right = int(round(width * _BIOME_ROI_RIGHT))
        top = int(round(height * _BIOME_ROI_TOP))
        bottom = int(round(height * _BIOME_ROI_BOTTOM))
        frame_preview = np.ascontiguousarray(frame_rgb[:, :, :3]).copy()
        cv2.rectangle(
            frame_preview,
            (left, top),
            (max(left, right - 1), max(top, bottom - 1)),
            (40, 255, 70),
            max(2, int(round(width / 700))),
        )
        result["frame_preview"] = frame_preview

    try:
        ocr_engine = engine if engine is not None else _get_ocr_engine()

        # First try the contrast-enhanced grayscale crop. If that does not
        # identify a known label, retry a polarity-normalized binary image.
        # This helps when the HUD text is thin/bright on a dark background.
        ocr_inputs = [roi]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _threshold, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
        )
        binary_ocr_image = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        if include_preview:
            result["binary_preview"] = binary_ocr_image.copy()
        ocr_inputs.append(binary_ocr_image)
    except Exception as exc:
        result["reason"] = f"OCR initialization failed: {exc}"[:220]
        return result

    best_raw_text = ""
    best_confidence = 0.0
    for ocr_image in ocr_inputs:
        try:
            output = ocr_engine(
                ocr_image,
                use_det=True,
                use_cls=False,
                use_rec=True,
            )
        except Exception as exc:
            # A model/runtime exception is not an alternate-image miss.
            # Retrying the same broken engine on a second image can repeatedly
            # allocate native inference state without producing new evidence.
            result["reason"] = f"OCR inference failed: {exc}"[:220]
            break

        texts = getattr(output, "txts", None)
        scores = getattr(output, "scores", None)
        if texts is None and isinstance(output, dict):
            texts = output.get("txts") or output.get("texts")
            scores = output.get("scores")
        if not texts:
            continue

        raw_text = " ".join(str(item) for item in texts if item)
        confidence_values = []
        if scores:
            for value in scores:
                try:
                    confidence_values.append(float(value))
                except (TypeError, ValueError):
                    continue
        confidence = (
            float(sum(confidence_values) / len(confidence_values))
            if confidence_values else 0.0
        )

        biome = match_biome_text(raw_text)
        if biome:
            result.update({
                "biome": biome,
                "raw_text": raw_text[:240],
                "confidence": confidence,
                "reason": (
                    f"Detected [{biome}] from the enlarged lower-left biome label."
                ),
            })
            return result

        if raw_text and (not best_raw_text or confidence > best_confidence):
            best_raw_text = raw_text
            best_confidence = confidence

    if best_raw_text:
        result["raw_text"] = best_raw_text[:240]
        result["confidence"] = best_confidence
        result["reason"] = (
            "OCR read the biome area but did not match a known biome label."
        )
    elif result["reason"] == "No biome text found in the lower-left status area.":
        result["reason"] = (
            "OCR ran successfully but found no text in the biome area."
        )
    return result


class BiomeStabilizer:
    """Require consecutive matching OCR results before changing the active biome."""

    def __init__(self, confirmations: int = 2):
        self.confirmations = max(1, int(confirmations))
        self.current_biome: str | None = None
        self.pending_biome: str | None = None
        self.pending_count = 0

    def reset_pending(self) -> None:
        self.pending_biome = None
        self.pending_count = 0

    def observe(self, candidate: str | None) -> dict | None:
        """Return a transition only after confirmation; first reading never alerts."""
        if candidate not in BIOME_NAMES:
            self.reset_pending()
            return None

        # A fresh reading that matches the confirmed biome is not a new
        # transition. Clear any provisional state so roll-time snapshots can
        # safely use the already-confirmed current biome.
        if candidate == self.current_biome:
            self.reset_pending()
            return None

        if candidate == self.pending_biome:
            self.pending_count += 1
        else:
            self.pending_biome = candidate
            self.pending_count = 1

        if self.pending_count < self.confirmations:
            return None

        previous = self.current_biome
        self.current_biome = candidate
        self.reset_pending()
        return {
            "biome": candidate,
            "previous_biome": previous,
            "changed": previous is not None,
            "first_observation": previous is None,
        }


def classify_breakthrough(
    native_biome: str | None,
    biome_exclusive: bool | None,
    current_biome: str | None,
) -> bool | None:
    """Classify only known biome-exclusive auras against their native biome.

    A biome-exclusive aura is a breakthrough when it is obtained outside its
    native biome. None means the local reference/current biome is incomplete.
    """
    native = str(native_biome or "").strip().upper()
    current = str(current_biome or "").strip().upper()
    if native not in BIOME_NAMES:
        return None
    if biome_exclusive is None:
        return None
    if biome_exclusive is False:
        # The aura can drop outside its native biome normally, so it can
        # never be classified as a Breakthrough, even without a biome reading.
        return False
    if current not in BIOME_NAMES:
        return None
    return current != native
