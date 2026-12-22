"""Low-overhead recognition of the persistent Sol's RNG biome label.

The detector reads only the lower-left portion of a captured Roblox frame.
OCR is lazy-loaded and called by Jane's background worker, not the Qt UI thread.
"""
from __future__ import annotations

import re
import sys
import threading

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
        "breakthrough_multiplier": "5x",
    },
    "THE RADIANT FOREST": {
        "spawn": "Use Condensed Memory during LOST FOREST at night",
        "duration": "15 minutes",
        "breakthrough_multiplier": "2x",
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
    """Format the custom biome description with its breakthrough multiplier."""
    biome_name = str(name or "").strip().upper()
    summary = str(
        description
        or BIOME_DESCRIPTIONS.get(
            biome_name,
            "A Sol's RNG biome has appeared.",
        )
    ).strip()
    multiplier = BIOME_STATS.get(biome_name, {}).get("breakthrough_multiplier")
    if multiplier:
        summary += f"\n\n**Breakthrough multiplier:** {multiplier}"
    return summary


BIOME_DESCRIPTIONS = {
    "NORMAL": "The standard Sol's RNG biome. No special biome effects are active.",
    "WINDY": "A refreshing and cool wind passes through the world..",
    "SNOWY": "White snow and cold begin to cover the surroundings..",
    "RAINY": "Strong winds and showers sweep through the world..",
    "SANDSTORM": "A harsh Sand Storm blocks your path...",
    "HELL": "A strong and violent energy of chaos overtakes the world..",
    "STARFALL": "Beautiful and dreamy starlight pours into the world..",
    "HEAVEN": "A hand of angel leads you into divine place...",
    "LOST FOREST": "Leaves and bark unearth around you..",
    "CORRUPTION": "Poisonous pollution spreads throughout the world..",
    "NULL": "It's too dark here..",
    "GLITCHED": "Unexpected error occurred. [Code 404]",
    "DREAMSPACE": "You begin to feel sleepy...",
    "CYBERSPACE": "Signal_Received | From: Island_SOL",
    "SINGULARITY": (
        "The Singularity pulls in everything, including you... "
        "It seems like you have committed an act you shouldn't have."
    ),
    "THE RADIANT FOREST": "Yet again, THEIR Memories Begin to Let Go...",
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


def normalize_native_biomes(value, *, strict: bool = False) -> list[str]:
    """Normalize legacy single-biome values and new multi-biome lists."""
    if value is None:
        values = []
    elif isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set, frozenset)):
        values = sorted(value) if isinstance(value, (set, frozenset)) else list(value)
    else:
        if strict:
            raise ValueError("Native biomes must be a biome name or a list of names.")
        return []

    normalized = []
    invalid = []
    aliases = {key.casefold(): item for key, item in _ALIASES.items()}
    known = {name.casefold(): name for name in BIOME_NAMES}
    for raw in values:
        if not isinstance(raw, str):
            invalid.append(str(raw))
            continue
        if not raw.strip():
            continue
        candidate = raw.strip().upper()
        canonical = known.get(candidate.casefold())
        if canonical is None:
            canonical = aliases.get(candidate.casefold())
        if canonical is None:
            invalid.append(candidate)
            continue
        if canonical not in normalized:
            normalized.append(canonical)

    if strict and invalid:
        raise ValueError(
            "Choose valid native biomes from Jane's biome list: "
            + ", ".join(invalid[:5])
        )
    return normalized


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
    """Resolve a biome only from text enclosed in square brackets."""
    raw = str(text or "").upper()
    if not raw.strip():
        return None

    # Only bracketed text identifies the biome. The separate Day/Night HUD
    # label is extracted by match_time_period_text().
    bracketed_labels = re.findall(r"\[\s*([^\[\]]{1,48}?)\s*\]", raw)
    for label in bracketed_labels:
        candidate = _compact(label)

        for alias, canonical in _ALIASES.items():
            if candidate == _compact(alias):
                return canonical

        for name in BIOME_NAMES:
            if candidate == _compact(name):
                return name

    return None

def match_time_period_text(text: str) -> str | None:
    """Extract the game's Day/Night label independently of the bracketed biome."""
    raw = re.sub(r"[^A-Z0-9]+", " ", str(text or "").upper())
    has_day = bool(re.search(r"\bDAY(?:\s*TIME)?\b", raw))
    has_night = bool(re.search(r"\bNIGHT(?:\s*TIME)?\b", raw))
    if has_day == has_night:
        return None
    return "DAY" if has_day else "NIGHT"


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
    """Read the bracketed biome and separate Day/Night label from the lower-left HUD."""
    result = {
        "biome": None,
        "time_period": None,
        "raw_text": "",
        "confidence": 0.0,
        "reason": "No biome or in-game time text found in the lower-left status area.",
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
        # identify both labels, retry a polarity-normalized binary image.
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
    best_biome = None
    best_biome_raw = ""
    best_biome_confidence = 0.0
    best_period = None
    best_period_raw = ""
    best_period_confidence = 0.0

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
            # Retrying a broken engine can repeatedly allocate native state.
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
        period = match_time_period_text(raw_text)
        if biome and (best_biome is None or confidence > best_biome_confidence):
            best_biome = biome
            best_biome_raw = raw_text
            best_biome_confidence = confidence
        if period and (best_period is None or confidence > best_period_confidence):
            best_period = period
            best_period_raw = raw_text
            best_period_confidence = confidence
        if raw_text and (not best_raw_text or confidence > best_confidence):
            best_raw_text = raw_text
            best_confidence = confidence

        if best_biome and best_period:
            break

    if best_biome:
        result.update({
            "biome": best_biome,
            "time_period": best_period,
            "raw_text": best_biome_raw[:240],
            "confidence": best_biome_confidence,
            "reason": (
                f"Detected [{best_biome}] and the in-game "
                f"{best_period} label from the lower-left HUD."
                if best_period
                else f"Detected [{best_biome}] from the lower-left biome label."
            ),
        })
        return result

    if best_period:
        result.update({
            "time_period": best_period,
            "raw_text": best_period_raw[:240],
            "confidence": best_period_confidence,
            "reason": (
                f"Detected the in-game {best_period} label, "
                "but no bracketed biome label was recognized."
            ),
        })
        return result

    if best_raw_text:
        result["raw_text"] = best_raw_text[:240]
        result["confidence"] = best_confidence
        result["reason"] = (
            "OCR read the biome area but did not match a known biome or time label."
        )
    elif result["reason"] == (
        "No biome or in-game time text found in the lower-left status area."
    ):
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



class TimePeriodStabilizer:
    """Require consecutive OCR reads before changing the active in-game period."""

    def __init__(self, confirmations: int = 2):
        self.confirmations = max(1, int(confirmations))
        self.current_period: str | None = None
        self.pending_period: str | None = None
        self.pending_count = 0

    def reset_pending(self) -> None:
        self.pending_period = None
        self.pending_count = 0

    def observe(self, candidate: str | None) -> dict | None:
        normalized = normalize_time_periods(candidate)
        candidate_period = normalized[0] if len(normalized) == 1 else None
        if candidate_period is None:
            self.reset_pending()
            return None
        if candidate_period == self.current_period:
            self.reset_pending()
            return None
        if candidate_period == self.pending_period:
            self.pending_count += 1
        else:
            self.pending_period = candidate_period
            self.pending_count = 1
        if self.pending_count < self.confirmations:
            return None
        previous = self.current_period
        self.current_period = candidate_period
        self.reset_pending()
        return {
            "period": candidate_period,
            "previous_period": previous,
            "changed": previous is not None,
            "first_observation": previous is None,
        }


def normalize_time_periods(value, *, strict: bool = False) -> list[str]:
    """Normalize optional in-game Day/Night availability metadata."""
    if value is None:
        values = []
    elif isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set, frozenset)):
        values = sorted(value) if isinstance(value, (set, frozenset)) else list(value)
    else:
        if strict:
            raise ValueError("Native time periods must be Day or Night.")
        return []

    normalized = []
    invalid = []
    aliases = {
        "DAY": "DAY",
        "DAYTIME": "DAY",
        "NIGHT": "NIGHT",
        "NIGHTTIME": "NIGHT",
    }
    for raw in values:
        if not isinstance(raw, str):
            invalid.append(str(raw))
            continue
        candidate = raw.strip().upper()
        if not candidate:
            continue
        canonical = aliases.get(candidate)
        if canonical is None:
            invalid.append(candidate)
            continue
        if canonical not in normalized:
            normalized.append(canonical)

    if strict and invalid:
        raise ValueError(
            "Choose Day and/or Night. Invalid values: " + ", ".join(invalid[:5])
        )
    return normalized


def classify_breakthrough(
    native_biome: str | list[str] | tuple[str, ...] | None,
    biome_exclusive: bool | None,
    current_biome: str | None,
    native_periods: str | list[str] | tuple[str, ...] | None = None,
    current_period: str | None = None,
) -> bool | None:
    """Classify exclusive aura rolls against biome and optional time conditions.

    When a current in-game period is unavailable, Day-only/Night-only native
    conditions remain unclassified instead of being guessed. Older records
    without period metadata remain time-unrestricted.
    """
    native_biomes = normalize_native_biomes(native_biome)
    current = str(current_biome or "").strip().upper()
    allowed_periods = normalize_time_periods(native_periods)
    if not native_biomes:
        return None
    if biome_exclusive is None:
        return None
    if biome_exclusive is False:
        return False
    if current not in BIOME_NAMES:
        return None
    if current not in native_biomes:
        return True
    if not allowed_periods or len(allowed_periods) == 2:
        return False
    observed_periods = normalize_time_periods(current_period)
    if not observed_periods:
        return None
    return observed_periods[0] not in allowed_periods
