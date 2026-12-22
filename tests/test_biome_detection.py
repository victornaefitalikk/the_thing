"""Tests for Sol's RNG biome label recognition and breakthrough metadata."""
import sys
import types
import unittest
from enum import Enum
from unittest.mock import patch

import numpy as np

import tools.biome_detection as biome_module

from tools.biome_detection import (
    BIOME_NAMES,
    BiomeStabilizer,
    TimePeriodStabilizer,
    classify_breakthrough,
    normalize_native_biomes,
    normalize_time_periods,
    detect_biome_from_frame,
    format_biome_description,
    match_biome_text,
    match_time_period_text,
    extract_biome_roi,
    _ocr_engine_params,
    is_biome_ocr_engine_error,
)


class FakeOCROutput:
    def __init__(self, texts, scores=None):
        self.txts = tuple(texts)
        self.scores = tuple(scores or [0.95] * len(self.txts))


class FakeOCREngine:
    def __init__(self, texts):
        self.texts = texts
        self.last_image_shape = None
        self.last_options = None

    def __call__(self, image, **kwargs):
        self.last_image_shape = image.shape
        self.last_options = kwargs
        return FakeOCROutput(self.texts)


class BrokenOCREngine:
    def __call__(self, image, **kwargs):
        raise RuntimeError("synthetic model initialization failure")


class BiomeDetectionTests(unittest.TestCase):
    def test_matches_all_known_biome_names(self):
        for biome in BIOME_NAMES:
            with self.subTest(biome=biome):
                self.assertEqual(match_biome_text(f"[{biome}]"), biome)

    def test_accepts_ocr_spacing_and_known_label_aliases(self):
        self.assertEqual(match_biome_text("[WINDY]"), "WINDY")
        self.assertEqual(match_biome_text("[LOST FLOREST]"), "LOST FOREST")
        self.assertEqual(match_biome_text("[RADIANT FOREST]"), "THE RADIANT FOREST")
        self.assertEqual(match_biome_text("[CYBER SPACE]"), "CYBERSPACE")
        self.assertEqual(match_biome_text("[PUMPKINMOON]"), "PUMPKIN MOON")

    def test_only_bracketed_biome_label_is_used(self):
        self.assertEqual(
            match_biome_text("DAYTIME 12:30 GAME TIME 08:15 [NORMAL]"),
            "NORMAL",
        )
        self.assertEqual(
            match_biome_text("[RAINY] DAYTIME 18:00 GAME TIME 03:45"),
            "RAINY",
        )
        self.assertEqual(match_biome_text("[NORMAL] [RAINY]"), "NORMAL")
        self.assertIsNone(
            match_biome_text("NORMAL DAYTIME 12:30 GAME TIME 08:15 RAINY")
        )

    def test_unbracketed_server_info_does_not_override_biome_label(self):
        self.assertIsNone(
            match_biome_text("<< SERVER INFO >> [CODE 404]")
        )

    def test_unrecognized_text_does_not_become_a_biome(self):
        self.assertIsNone(match_biome_text("ROLL SPEED 1.2x"))
        self.assertIsNone(match_biome_text(""))

    def test_matches_day_and_night_as_separate_hud_labels(self):
        self.assertEqual(
            match_time_period_text("DAYTIME 12:30 GAME TIME 08:15 [NORMAL]"),
            "DAY",
        )
        self.assertEqual(
            match_time_period_text("[RAINY] NIGHTTIME 18:00"),
            "NIGHT",
        )
        self.assertEqual(match_time_period_text("NIGHT TIME"), "NIGHT")
        self.assertIsNone(match_time_period_text("GAME TIME 08:15"))
        self.assertIsNone(match_time_period_text("DAYTIME NIGHTTIME"))

    def test_ocr_engine_failures_are_latched_but_empty_reads_are_not(self):
        self.assertTrue(is_biome_ocr_engine_error(
            "OCR initialization failed: Biome OCR is not installed"
        ))
        self.assertTrue(is_biome_ocr_engine_error(
            "OCR inference failed: Unsupported det.lang_type='multi'"
        ))
        self.assertTrue(is_biome_ocr_engine_error(
            "Could not load RapidOCR in Jane's Python environment. "
            "Missing module: onnxruntime."
        ))
        self.assertFalse(is_biome_ocr_engine_error(
            "OCR ran successfully but found no text in the biome area."
        ))

    def test_ocr_is_configured_with_rapidocr_enum_values(self):
        class EngineType(Enum):
            ONNXRUNTIME = "onnxruntime"

        class ModelType(Enum):
            SMALL = "small"

        class OCRVersion(Enum):
            PPOCRV6 = "PP-OCRv6"

        params = _ocr_engine_params(EngineType, ModelType, OCRVersion)
        self.assertIs(params["Det.engine_type"], EngineType.ONNXRUNTIME)
        self.assertIs(params["Rec.engine_type"], EngineType.ONNXRUNTIME)
        self.assertIs(params["Det.model_type"], ModelType.SMALL)
        self.assertIs(params["Rec.model_type"], ModelType.SMALL)
        self.assertIs(params["Det.ocr_version"], OCRVersion.PPOCRV6)
        self.assertIs(params["Rec.ocr_version"], OCRVersion.PPOCRV6)
        self.assertEqual(params["Rec.lang_type"], "en")
        self.assertEqual(params["Det.lang_type"], "en")
        self.assertLessEqual(params["EngineConfig.onnxruntime.intra_op_num_threads"], 1)

    def test_crop_is_a_compact_bottom_left_label_region(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        roi = extract_biome_roi(frame)
        self.assertIsNotNone(roi)
        # A narrow bottom-left crop replaces the previous oversized quarter-screen region.
        self.assertLess(roi.shape[0] * roi.shape[1], frame.shape[0] * frame.shape[1] * 0.50)
        self.assertGreaterEqual(roi.shape[0], 300)
        self.assertLessEqual(roi.shape[0], 400)
        self.assertGreater(roi.shape[1], 2000)

    def test_detect_biome_runs_ocr_on_a_compact_lower_left_crop(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        engine = FakeOCREngine(["[SNOWY]"])
        result = detect_biome_from_frame(
            frame, engine=engine, include_preview=True
        )

        self.assertEqual(result["biome"], "SNOWY")
        self.assertEqual(result["raw_text"], "[SNOWY]")
        self.assertTrue(result["confidence"] > 0.9)
        self.assertIsInstance(result["frame_preview"], np.ndarray)
        self.assertIsInstance(result["ocr_preview"], np.ndarray)
        self.assertIsInstance(result["binary_preview"], np.ndarray)
        self.assertEqual(result["frame_preview"].shape, frame.shape)
        # The green preview outline must be at the lower-left edge.
        self.assertEqual(
            tuple(result["frame_preview"][int(round(frame.shape[0] * 0.78)), 0]),
            (40, 255, 70),
        )
        self.assertNotEqual(
            tuple(result["frame_preview"][int(round(frame.shape[0] * 0.78)) - 4, 0]),
            (40, 255, 70),
        )
        self.assertNotEqual(
            tuple(result["frame_preview"][int(round(frame.shape[0] * 0.78)), -1]),
            (40, 255, 70),
        )
        bottom_y = int(round(frame.shape[0] * 0.8883333333))
        self.assertEqual(
            tuple(result["frame_preview"][bottom_y - 1, 0]),
            (40, 255, 70),
        )
        self.assertNotEqual(
            tuple(result["frame_preview"][bottom_y + 3, 0]),
            (40, 255, 70),
        )
        right_x = int(round(frame.shape[1] * (853.0 / 1920.0)))
        self.assertEqual(
            tuple(result["frame_preview"][bottom_y - 1, right_x - 1]),
            (40, 255, 70),
        )
        self.assertGreaterEqual(engine.last_image_shape[0], 300)
        self.assertGreaterEqual(engine.last_image_shape[1], 1500)
        self.assertLess(engine.last_image_shape[0] * engine.last_image_shape[1],
                        frame.shape[0] * frame.shape[1])
        self.assertFalse(engine.last_options["use_cls"])

    def test_detect_biome_also_extracts_day_night_from_same_ocr_text(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = detect_biome_from_frame(
            frame, engine=FakeOCREngine(["DAYTIME 12:30 [SNOWY]"])
        )
        self.assertEqual(result["biome"], "SNOWY")
        self.assertEqual(result["time_period"], "DAY")

        night_result = detect_biome_from_frame(
            frame, engine=FakeOCREngine(["[HELL] NIGHTTIME 20:00"])
        )
        self.assertEqual(night_result["biome"], "HELL")
        self.assertEqual(night_result["time_period"], "NIGHT")

    def test_time_period_can_be_detected_even_when_biome_label_is_not_read(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = detect_biome_from_frame(
            frame, engine=FakeOCREngine(["NIGHTTIME 20:00"])
        )
        self.assertIsNone(result["biome"])
        self.assertEqual(result["time_period"], "NIGHT")

    def test_normal_detection_does_not_allocate_preview_images(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = detect_biome_from_frame(
            frame, engine=FakeOCREngine(["[SNOWY]"])
        )
        self.assertEqual(result["biome"], "SNOWY")
        self.assertIsNone(result["time_period"])
        self.assertIsNone(result["frame_preview"])
        self.assertIsNone(result["ocr_preview"])
        self.assertIsNone(result["binary_preview"])

    def test_inference_exception_does_not_retry_same_engine_twice(self):
        class CountingBrokenEngine:
            def __init__(self):
                self.calls = 0

            def __call__(self, image, **kwargs):
                self.calls += 1
                raise RuntimeError("broken inference engine")

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        engine = CountingBrokenEngine()
        result = detect_biome_from_frame(frame, engine=engine)
        self.assertIn("OCR inference failed", result["reason"])
        self.assertEqual(engine.calls, 1)

    def test_ocr_engine_initialization_failure_is_cached_once_per_process(self):
        class EngineType(Enum):
            ONNXRUNTIME = "onnxruntime"

        class ModelType(Enum):
            SMALL = "small"

        class OCRVersion(Enum):
            PPOCRV6 = "PP-OCRv6"

        class FailingRapidOCR:
            calls = 0

            def __init__(self, params):
                type(self).calls += 1
                raise RuntimeError("synthetic ONNX initialization failure")

        fake_module = types.ModuleType("rapidocr")
        fake_module.EngineType = EngineType
        fake_module.ModelType = ModelType
        fake_module.OCRVersion = OCRVersion
        fake_module.RapidOCR = FailingRapidOCR

        old_engine = biome_module._OCR_ENGINE
        old_error = biome_module._OCR_ENGINE_ERROR
        old_attempted = biome_module._OCR_ENGINE_INITIALIZATION_ATTEMPTED
        try:
            biome_module._OCR_ENGINE = None
            biome_module._OCR_ENGINE_ERROR = None
            biome_module._OCR_ENGINE_INITIALIZATION_ATTEMPTED = False
            with patch.dict(sys.modules, {"rapidocr": fake_module}):
                for _ in range(2):
                    with self.assertRaisesRegex(
                        RuntimeError, "initialization failed once"
                    ):
                        biome_module._get_ocr_engine()
            self.assertEqual(FailingRapidOCR.calls, 1)
        finally:
            biome_module._OCR_ENGINE = old_engine
            biome_module._OCR_ENGINE_ERROR = old_error
            biome_module._OCR_ENGINE_INITIALIZATION_ATTEMPTED = old_attempted

    def test_ocr_errors_are_returned_for_ui_diagnostics(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = detect_biome_from_frame(frame, engine=BrokenOCREngine())
        self.assertIsNone(result["biome"])
        self.assertIn("synthetic model initialization failure", result["reason"])
        self.assertEqual(result["frame_size"], [1920, 1080])
        self.assertIsNotNone(result["roi_size"])

    def test_stabilizer_ignores_first_read_and_requires_repeat(self):
        tracker = BiomeStabilizer(confirmations=2)
        self.assertIsNone(tracker.observe("NORMAL"))
        first = tracker.observe("NORMAL")
        self.assertEqual(first["biome"], "NORMAL")
        self.assertFalse(first["changed"])
        self.assertTrue(first["first_observation"])

        self.assertIsNone(tracker.observe("SNOWY"))
        change = tracker.observe("SNOWY")
        self.assertEqual(change["previous_biome"], "NORMAL")
        self.assertEqual(change["biome"], "SNOWY")
        self.assertTrue(change["changed"])
        self.assertIsNone(tracker.observe("SNOWY"))

    def test_stabilizer_drops_unrecognized_intermediate_observation(self):
        tracker = BiomeStabilizer(confirmations=2)
        tracker.observe("NORMAL")
        tracker.observe("NORMAL")
        self.assertIsNone(tracker.observe("SNOWY"))
        self.assertIsNone(tracker.observe(None))
        self.assertIsNone(tracker.observe("SNOWY"))

    def test_biome_description_uses_custom_copy_and_only_breakthrough_multiplier(self):
        windy = format_biome_description("WINDY")
        self.assertTrue(windy.startswith(
            "A refreshing and cool wind passes through the world.."
        ))
        self.assertIn("Breakthrough multiplier:** 3x", windy)
        self.assertNotIn("Spawn:", windy)
        self.assertNotIn("Duration:", windy)

        singularity = format_biome_description("SINGULARITY")
        self.assertIn("Breakthrough multiplier:** 5x", singularity)

        radiant_forest = format_biome_description("THE RADIANT FOREST")
        self.assertIn("Breakthrough multiplier:** 2x", radiant_forest)

        dreamspace = format_biome_description("DREAMSPACE")
        self.assertIn("You begin to feel sleepy...", dreamspace)
        self.assertNotIn("Breakthrough multiplier", dreamspace)

        glitched = format_biome_description("GLITCHED")
        self.assertEqual(glitched, "Unexpected error occurred. [Code 404]")

        event = format_biome_description("AURORA")
        self.assertIn("aurora", event.casefold())
        self.assertNotIn("Spawn:", event)
        self.assertNotIn("Duration:", event)


    def test_matching_confirmed_biome_clears_pending_state(self):
        tracker = BiomeStabilizer(confirmations=2)
        self.assertIsNone(tracker.observe("NORMAL"))
        self.assertIsNotNone(tracker.observe("NORMAL"))
        self.assertEqual(tracker.current_biome, "NORMAL")
        self.assertIsNone(tracker.observe("NORMAL"))
        self.assertIsNone(tracker.pending_biome)
        self.assertEqual(tracker.pending_count, 0)

        self.assertIsNone(tracker.observe("SNOWY"))
        self.assertEqual(tracker.pending_biome, "SNOWY")
        self.assertIsNone(tracker.observe("NORMAL"))
        self.assertIsNone(tracker.pending_biome)
        self.assertEqual(tracker.pending_count, 0)

    def test_day_night_stabilizer_requires_two_matching_reads(self):
        tracker = TimePeriodStabilizer(confirmations=2)
        self.assertIsNone(tracker.observe("DAY"))
        first = tracker.observe("DAY")
        self.assertEqual(first["period"], "DAY")
        self.assertFalse(first["changed"])
        self.assertIsNone(tracker.observe("DAY"))

        self.assertIsNone(tracker.observe("NIGHT"))
        self.assertEqual(tracker.current_period, "DAY")
        self.assertIsNone(tracker.observe(None))
        self.assertIsNone(tracker.pending_period)
        self.assertIsNone(tracker.observe("NIGHT"))
        change = tracker.observe("NIGHT")
        self.assertEqual(change["previous_period"], "DAY")
        self.assertEqual(change["period"], "NIGHT")
        self.assertTrue(change["changed"])

    def test_breakthrough_requires_native_exclusive_aura_and_other_biome(self):
        self.assertTrue(
            classify_breakthrough("HELL", True, "RAINY")
        )
        self.assertFalse(
            classify_breakthrough("HELL", True, "HELL")
        )
        self.assertFalse(
            classify_breakthrough("HELL", False, "RAINY")
        )
        self.assertFalse(
            classify_breakthrough("HELL", False, None)
        )
        self.assertIsNone(
            classify_breakthrough("HELL", None, "RAINY")
        )
        self.assertIsNone(
            classify_breakthrough(None, True, "RAINY")
        )
        self.assertIsNone(
            classify_breakthrough("HELL", True, None)
        )

    def test_multi_biome_aura_is_regular_in_any_native_biome(self):
        native = ["HELL", "RAINY", "SNOWY"]
        self.assertFalse(classify_breakthrough(native, True, "HELL"))
        self.assertFalse(classify_breakthrough(native, True, "RAINY"))
        self.assertFalse(classify_breakthrough(native, True, "SNOWY"))
        self.assertTrue(classify_breakthrough(native, True, "WINDY"))

    def test_breakthrough_accepts_legacy_scalar_and_normalizes_lists(self):
        self.assertFalse(classify_breakthrough("HELL", True, "HELL"))
        self.assertEqual(
            normalize_native_biomes(["hell", "RAINY", "hell", "SNOWY"]),
            ["HELL", "RAINY", "SNOWY"],
        )
        self.assertEqual(normalize_native_biomes("RAINY"), ["RAINY"])
        self.assertEqual(normalize_native_biomes(""), [])

    def test_invalid_native_biomes_can_be_rejected_for_new_data(self):
        with self.assertRaises(ValueError):
            normalize_native_biomes(["HELL", "NOT A BIOME"], strict=True)

    def test_time_restricted_aura_needs_a_known_game_period(self):
        native = ["HELL", "RAINY", "SNOWY"]
        self.assertIsNone(
            classify_breakthrough(
                native, True, "HELL", native_periods=["DAY"], current_period=None
            )
        )
        self.assertFalse(
            classify_breakthrough(
                native, True, "HELL", native_periods=["DAY"], current_period="DAY"
            )
        )
        self.assertTrue(
            classify_breakthrough(
                native, True, "HELL", native_periods=["DAY"], current_period="NIGHT"
            )
        )
        self.assertFalse(
            classify_breakthrough(
                native, True, "RAINY", native_periods=["DAY", "NIGHT"], current_period=None
            )
        )

    def test_normalize_day_and_night_availability(self):
        self.assertEqual(
            normalize_time_periods(["daytime", "NIGHT", "day"]),
            ["DAY", "NIGHT"],
        )
        with self.assertRaises(ValueError):
            normalize_time_periods(["DUSK"], strict=True)


if __name__ == "__main__":
    unittest.main()
