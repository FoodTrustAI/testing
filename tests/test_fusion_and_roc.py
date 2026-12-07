"""Focused tests for Red Chilli image-sensor fusion, dataset pairing, and ROC generation."""

from __future__ import annotations

import csv
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from evaluation.generate_roc import (
    EXPLORATORY_WARNING_LABEL,
    RocGenerationError,
    compute_roc_curves,
    generate_roc_outputs,
    load_sample_level_predictions,
    save_roc_data_csv,
)
from evaluation.run_fusion_evaluation import (
    DatasetPairingError,
    PairedPhysicalSample,
    evaluate_paired_samples,
    load_and_pair_dataset,
    map_adulteration_to_ground_truth,
    parse_adulteration_percent,
    write_predictions_csv,
)
from foodtrust.errors import InferenceError, ValidationError
from foodtrust.fusion_service import (
    RED_CHILLI_ADULTERATED,
    RED_CHILLI_AUTHENTIC,
    RED_CHILLI_CLASSES,
    RedChilliFusionService,
    extract_red_chilli_binary_image_probabilities,
    fuse_binary_probabilities,
    predict_sensor_sample,
    validate_and_normalize_binary_probs,
)
from foodtrust.image_service import ImageAnalysisService
from foodtrust.sensor_service import SensorAnalysisService
from tests.helpers import FakeImageService, image_bytes


class _SequenceEstimator:
    """Mock sklearn estimator returning predetermined probabilities per reading call."""

    def __init__(self, classes, probs_sequence):
        self.n_features_in_ = 4
        self.n_estimators = 100
        self.classes_ = np.array(classes)
        self._probs_sequence = list(probs_sequence)
        self._index = 0

    def predict_proba(self, rows):
        probs = self._probs_sequence[self._index]
        self._index += 1
        return np.asarray([probs], dtype=float)


def _make_sensor_service(classes, probs_sequence) -> SensorAnalysisService:
    service = SensorAnalysisService("unused.joblib")
    estimator = _SequenceEstimator(classes, probs_sequence)
    service._estimator = estimator
    service._classes = [str(c) for c in estimator.classes_]
    service.loaded = True
    return service


class _FixedLogitNet(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, x):
        return self.logits.unsqueeze(0).expand(x.size(0), -1)


def _make_image_service(logits=(0.0, 2.0, 0.0, 0.0)) -> ImageAnalysisService:
    service = ImageAnalysisService(
        "unused.pth",
        "unused_classes.json",
        model_factory=lambda _n: _FixedLogitNet(logits),
    )
    service._model = _FixedLogitNet(logits)
    service._model.eval()
    service._classes = [
        "Red_Chilli_Adulterated",
        "Red_Chilli_Authentic",
        "Turmeric_Adulterated",
        "Turmeric_Authentic",
    ]
    service.loaded = True
    return service


def _write_paired_fixture(
    root: Path,
    sample_specs: list[tuple[str, int]],
    *,
    create_images: bool = True,
) -> tuple[Path, Path]:
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    csv_path = root / "sensor_data.csv"

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_id",
                "",
                "adulteration_percent",
                "readings",
                "temp_avg",
                "humidity_avg",
                "gas_adc_avg",
                "light_lux_avg",
            ]
        )
        for sample_id, reading_count in sample_specs:
            if create_images:
                (images_dir / f"{sample_id}.jpeg").write_bytes(image_bytes())
            for r_idx in range(reading_count):
                writer.writerow(
                    [
                        sample_id,
                        "",
                        "",
                        "5",
                        f"{28.0 + r_idx * 0.1:.1f}",
                        f"{60.0 + r_idx:.1f}",
                        f"{400.0 + r_idx * 10:.1f}",
                        "20.0",
                    ]
                )
    return images_dir, csv_path


class FusionAndRocTests(unittest.TestCase):
    # 1. Correct image-sensor sample pairing
    def test_sample_pairing_matches_images_and_sensor_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            specs = [(f"{pct}%_Adulterated", 5) for pct in range(0, 101, 10)]
            images_dir, csv_path = _write_paired_fixture(Path(tmp), specs)
            samples, summary = load_and_pair_dataset(images_dir, csv_path, expected_samples=11)
            self.assertEqual(summary["physical_samples"], 11)
            self.assertEqual(summary["total_sensor_readings"], 55)
            self.assertEqual(summary["paired_samples"], 11)
            self.assertEqual(samples[0].sample_id, "0%_Adulterated")
            self.assertEqual(samples[-1].sample_id, "100%_Adulterated")

    # 2. Correct ground-truth mapping (0% -> Authentic, 10%-100% -> Adulterated; ignore suffix)
    def test_ground_truth_mapping_ignores_adulterated_suffix_for_zero_percent(self):
        pct_zero = parse_adulteration_percent("0%_Adulterated", "")
        self.assertEqual(pct_zero, 0.0)
        self.assertEqual(map_adulteration_to_ground_truth(pct_zero), RED_CHILLI_AUTHENTIC)

        for pct in range(10, 101, 10):
            parsed = parse_adulteration_percent(f"{pct}%_Adulterated", "")
            self.assertEqual(parsed, float(pct))
            self.assertEqual(map_adulteration_to_ground_truth(parsed), RED_CHILLI_ADULTERATED)

    # 3. Exactly five sensor readings per sample
    def test_requires_exact_five_sensor_readings_per_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            images_dir, csv_path = _write_paired_fixture(
                Path(tmp),
                [("0%_Adulterated", 5), ("10%_Adulterated", 4)],
            )
            with self.assertRaises(DatasetPairingError):
                load_and_pair_dataset(images_dir, csv_path, expected_samples=2)

        sensor_service = _make_sensor_service(
            ["Red_Chilli_Adulterated", "Red_Chilli_Authentic"],
            [[0.5, 0.5]] * 4,
        )
        with self.assertRaises(ValidationError):
            predict_sensor_sample(
                sensor_service,
                [{"temperature": 28, "humidity": 60, "gas": 400, "light": 20}] * 4,
                expected_readings=5,
            )

    # 4. Correct averaging of sensor probabilities
    def test_sensor_probability_averaging_over_five_readings(self):
        readings = [
            {"temperature": 28.0 + i, "humidity": 60.0, "gas": 400.0, "light": 20.0}
            for i in range(5)
        ]
        probs_seq = [
            [0.10, 0.90],
            [0.20, 0.80],
            [0.30, 0.70],
            [0.40, 0.60],
            [0.50, 0.50],
        ]
        service = _make_sensor_service(
            ["Red_Chilli_Adulterated", "Red_Chilli_Authentic"],
            probs_seq,
        )
        result = predict_sensor_sample(service, readings, expected_readings=5)
        self.assertEqual(result["class_order"], list(RED_CHILLI_CLASSES))
        self.assertEqual(result["readings_processed"], 5)
        self.assertAlmostEqual(result["probabilities"][RED_CHILLI_AUTHENTIC], 0.70, places=6)
        self.assertAlmostEqual(result["probabilities"][RED_CHILLI_ADULTERATED], 0.30, places=6)
        self.assertEqual(result["predicted_class"], RED_CHILLI_AUTHENTIC)

    # 5. Correct class ordering using classifier.classes_
    def test_sensor_class_mapping_respects_classifier_classes_order(self):
        readings = [{"temperature": 28.0, "humidity": 60.0, "gas": 400.0, "light": 20.0}] * 5
        # Order A: [Adulterated, Authentic]
        service_a = _make_sensor_service(
            ["Red_Chilli_Adulterated", "Red_Chilli_Authentic"],
            [[0.85, 0.15]] * 5,
        )
        res_a = predict_sensor_sample(service_a, readings)
        self.assertAlmostEqual(res_a["probabilities"][RED_CHILLI_AUTHENTIC], 0.15, places=6)
        self.assertAlmostEqual(res_a["probabilities"][RED_CHILLI_ADULTERATED], 0.85, places=6)

        # Order B: [Authentic, Adulterated] (swapped)
        service_b = _make_sensor_service(
            ["Red_Chilli_Authentic", "Red_Chilli_Adulterated"],
            [[0.15, 0.85]] * 5,
        )
        res_b = predict_sensor_sample(service_b, readings)
        self.assertAlmostEqual(res_b["probabilities"][RED_CHILLI_AUTHENTIC], 0.15, places=6)
        self.assertAlmostEqual(res_b["probabilities"][RED_CHILLI_ADULTERATED], 0.85, places=6)

    # 6. Correct binary image probability extraction (excluding turmeric)
    def test_binary_image_probability_extraction_excludes_turmeric(self):
        extracted = extract_red_chilli_binary_image_probabilities(
            {
                "Red_Chilli_Authentic": 0.30,
                "Red_Chilli_Adulterated": 0.10,
                "Turmeric_Authentic": 0.40,
                "Turmeric_Adulterated": 0.20,
            }
        )
        self.assertEqual(extracted["class_order"], list(RED_CHILLI_CLASSES))
        self.assertAlmostEqual(extracted["probabilities"][RED_CHILLI_AUTHENTIC], 0.75, places=6)
        self.assertAlmostEqual(extracted["probabilities"][RED_CHILLI_ADULTERATED], 0.25, places=6)
        self.assertEqual(extracted["predicted_class"], RED_CHILLI_AUTHENTIC)
        self.assertNotIn("Turmeric_Authentic", extracted["probabilities"])
        self.assertNotIn("Turmeric_Adulterated", extracted["probabilities"])

    # 7. Handling zero Red Chilli probability mass
    def test_zero_red_chilli_probability_mass_raises_inference_error(self):
        with self.assertRaises(InferenceError):
            extract_red_chilli_binary_image_probabilities(
                {
                    "Red_Chilli_Authentic": 0.0,
                    "Red_Chilli_Adulterated": 0.0,
                    "Turmeric_Authentic": 0.60,
                    "Turmeric_Adulterated": 0.40,
                }
            )

    # 8. Correct 50:50 fusion calculation
    def test_equal_weight_fusion_calculation(self):
        fused = fuse_binary_probabilities(
            {RED_CHILLI_AUTHENTIC: 0.80, RED_CHILLI_ADULTERATED: 0.20},
            {RED_CHILLI_AUTHENTIC: 0.30, RED_CHILLI_ADULTERATED: 0.70},
            image_weight=0.5,
            sensor_weight=0.5,
        )
        self.assertEqual(fused["class_order"], list(RED_CHILLI_CLASSES))
        self.assertAlmostEqual(fused["probabilities"][RED_CHILLI_AUTHENTIC], 0.55, places=6)
        self.assertAlmostEqual(fused["probabilities"][RED_CHILLI_ADULTERATED], 0.45, places=6)
        self.assertEqual(fused["predicted_class"], RED_CHILLI_AUTHENTIC)

    # 9. Probability normalization
    def test_probability_normalization_and_weight_normalization(self):
        normalized = validate_and_normalize_binary_probs(
            {RED_CHILLI_AUTHENTIC: 0.6002, RED_CHILLI_ADULTERATED: 0.4002},
            source="test",
        )
        self.assertAlmostEqual(
            normalized[RED_CHILLI_AUTHENTIC] + normalized[RED_CHILLI_ADULTERATED],
            1.0,
            places=12,
        )
        fused = fuse_binary_probabilities(
            {RED_CHILLI_AUTHENTIC: 0.80, RED_CHILLI_ADULTERATED: 0.20},
            {RED_CHILLI_AUTHENTIC: 0.20, RED_CHILLI_ADULTERATED: 0.80},
            image_weight=3.0,
            sensor_weight=1.0,
        )
        self.assertAlmostEqual(fused["weights"]["image"], 0.75, places=6)
        self.assertAlmostEqual(fused["weights"]["sensor"], 0.25, places=6)
        self.assertAlmostEqual(fused["probabilities"][RED_CHILLI_AUTHENTIC], 0.65, places=6)
        self.assertAlmostEqual(fused["probabilities"][RED_CHILLI_ADULTERATED], 0.35, places=6)

    # 10. Invalid probability values
    def test_invalid_probabilities_are_rejected(self):
        bad_vectors = [
            {RED_CHILLI_AUTHENTIC: float("nan"), RED_CHILLI_ADULTERATED: 0.5},
            {RED_CHILLI_AUTHENTIC: float("inf"), RED_CHILLI_ADULTERATED: 0.5},
            {RED_CHILLI_AUTHENTIC: -0.1, RED_CHILLI_ADULTERATED: 1.1},
            {RED_CHILLI_AUTHENTIC: 0.2, RED_CHILLI_ADULTERATED: 0.2},  # sum != 1
            {RED_CHILLI_AUTHENTIC: True, RED_CHILLI_ADULTERATED: 0.0},
        ]
        for bad in bad_vectors:
            with self.subTest(bad=bad):
                with self.assertRaises(ValidationError):
                    validate_and_normalize_binary_probs(bad, source="bad_test")

    # 11. Missing image files
    def test_missing_image_files_fail_pairing_and_mark_sample_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            images_dir, csv_path = _write_paired_fixture(
                Path(tmp),
                [("0%_Adulterated", 5)],
                create_images=False,
            )
            with self.assertRaises(DatasetPairingError):
                load_and_pair_dataset(images_dir, csv_path, expected_samples=1)

            missing_img = Path(tmp) / "does_not_exist.jpeg"
            sample = PairedPhysicalSample(
                sample_id="0%_Adulterated",
                adulteration_percent=0.0,
                ground_truth=RED_CHILLI_AUTHENTIC,
                image_path=missing_img,
                sensor_readings=tuple(
                    {"temperature": 30.0, "humidity": 60.0, "gas": 500.0, "light": 20.0}
                    for _ in range(5)
                ),
            )
            fusion_svc = RedChilliFusionService(
                FakeImageService(),
                _make_sensor_service(
                    ["Red_Chilli_Adulterated", "Red_Chilli_Authentic"],
                    [[0.2, 0.8]] * 5,
                ),
            )
            rows = evaluate_paired_samples([sample], fusion_svc)
            self.assertEqual(rows[0]["processing_status"], "failed")
            self.assertEqual(rows[0]["image_prediction"], "")
            self.assertEqual(rows[0]["fused_prediction"], "")
            self.assertIn("image_error", rows[0]["warning"])

    # 12. Missing sensor readings
    def test_missing_sensor_csv_or_missing_field_raises_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / "images"
            images_dir.mkdir()
            (images_dir / "0%_Adulterated.jpeg").write_bytes(image_bytes())
            with self.assertRaises(DatasetPairingError):
                load_and_pair_dataset(images_dir, root / "missing.csv", expected_samples=1)

            bad_csv = root / "bad.csv"
            bad_csv.write_text(
                "sample_id,temp_avg,humidity_avg,gas_adc_avg,light_lux_avg\n"
                "0%_Adulterated,30.0,,500.0,20.0\n"
                "0%_Adulterated,30.0,60.0,500.0,20.0\n"
                "0%_Adulterated,30.0,60.0,500.0,20.0\n"
                "0%_Adulterated,30.0,60.0,500.0,20.0\n"
                "0%_Adulterated,30.0,60.0,500.0,20.0\n",
                encoding="utf-8",
            )
            with self.assertRaises(DatasetPairingError):
                load_and_pair_dataset(images_dir, bad_csv, expected_samples=1)

    # 13. Invalid or corrupted image files
    def test_corrupted_image_file_marks_sample_failed_without_fabricating_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            corrupt_path = Path(tmp) / "10%_Adulterated.jpeg"
            corrupt_path.write_bytes(b"not-a-valid-jpeg-file")

            sample = PairedPhysicalSample(
                sample_id="10%_Adulterated",
                adulteration_percent=10.0,
                ground_truth=RED_CHILLI_ADULTERATED,
                image_path=corrupt_path,
                sensor_readings=tuple(
                    {"temperature": 30.0, "humidity": 60.0, "gas": 500.0, "light": 20.0}
                    for _ in range(5)
                ),
            )
            fusion_svc = RedChilliFusionService(
                _make_image_service(),
                _make_sensor_service(
                    ["Red_Chilli_Adulterated", "Red_Chilli_Authentic"],
                    [[0.8, 0.2]] * 5,
                ),
            )
            rows = evaluate_paired_samples([sample], fusion_svc)
            self.assertEqual(rows[0]["processing_status"], "failed")
            self.assertEqual(rows[0]["image_prediction"], "")
            self.assertEqual(rows[0]["fused_prediction"], "")
            self.assertIn("image_error", rows[0]["warning"])

    # 14. ROC generation using physical sample-level observations
    def test_roc_generation_physical_sample_level_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pred_csv = root / "fusion_predictions.csv"
            rows = [
                {
                    "sample_id": "0%_Adulterated",
                    "adulteration_percent": 0,
                    "ground_truth": RED_CHILLI_AUTHENTIC,
                    "image_prediction": RED_CHILLI_AUTHENTIC,
                    "sensor_prediction": RED_CHILLI_AUTHENTIC,
                    "fused_prediction": RED_CHILLI_AUTHENTIC,
                    "image_authentic_probability": "0.800000",
                    "image_adulterated_probability": "0.200000",
                    "sensor_authentic_probability": "0.750000",
                    "sensor_adulterated_probability": "0.250000",
                    "fused_authentic_probability": "0.775000",
                    "fused_adulterated_probability": "0.225000",
                    "processing_status": "ok",
                    "warning": "",
                },
            ]
            for pct in range(10, 101, 10):
                score = min(0.95, 0.50 + pct / 250.0)
                rows.append(
                    {
                        "sample_id": f"{pct}%_Adulterated",
                        "adulteration_percent": pct,
                        "ground_truth": RED_CHILLI_ADULTERATED,
                        "image_prediction": RED_CHILLI_ADULTERATED,
                        "sensor_prediction": RED_CHILLI_ADULTERATED,
                        "fused_prediction": RED_CHILLI_ADULTERATED,
                        "image_authentic_probability": f"{1.0 - score:.6f}",
                        "image_adulterated_probability": f"{score:.6f}",
                        "sensor_authentic_probability": f"{1.0 - score:.6f}",
                        "sensor_adulterated_probability": f"{score:.6f}",
                        "fused_authentic_probability": f"{1.0 - score:.6f}",
                        "fused_adulterated_probability": f"{score:.6f}",
                        "processing_status": "ok",
                        "warning": "",
                    }
                )
            write_predictions_csv(rows, pred_csv)
            loaded = load_sample_level_predictions(pred_csv)
            self.assertEqual(len(loaded), 11)

            roc_result = compute_roc_curves(loaded)
            self.assertEqual(roc_result["total_samples"], 11)
            self.assertEqual(roc_result["authentic_samples"], 1)
            self.assertEqual(roc_result["adulterated_samples"], 10)
            self.assertEqual(roc_result["exploratory_note"], EXPLORATORY_WARNING_LABEL)
            self.assertEqual(set(roc_result["curves"].keys()), {"image", "sensor", "fused"})
            for curve in roc_result["curves"].values():
                self.assertEqual(curve["fpr"][0], 0.0)
                self.assertEqual(curve["fpr"][-1], 1.0)
                self.assertEqual(curve["tpr"][-1], 1.0)
                self.assertNotIn("auc", curve)

            roc_csv = root / "roc_data.csv"
            save_roc_data_csv(roc_result, roc_csv)
            self.assertTrue(roc_csv.is_file())
            roc_header = roc_csv.read_text(encoding="utf-8").splitlines()[0]
            self.assertNotIn("auc", roc_header.lower())

            if importlib.util.find_spec("matplotlib") is not None:
                roc_png = root / "roc_curve.png"
                generate_roc_outputs(
                    predictions_csv=pred_csv,
                    output_png=roc_png,
                    output_csv=roc_csv,
                )
                self.assertTrue(roc_png.is_file())
                self.assertGreater(roc_png.stat().st_size, 0)

            # Duplicate sample_id (simulating 5 sensor rows leaked into ROC input) must fail
            dup_csv = root / "dup.csv"
            write_predictions_csv([rows[0], rows[0], rows[1]], dup_csv)
            with self.assertRaises(RocGenerationError):
                load_sample_level_predictions(dup_csv)

    # 15. ROC generation when only one ground-truth class is present
    def test_roc_generation_rejects_single_ground_truth_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            pred_csv = Path(tmp) / "single_class.csv"
            rows = [
                {
                    "sample_id": "10%_Adulterated",
                    "adulteration_percent": 10,
                    "ground_truth": RED_CHILLI_ADULTERATED,
                    "image_prediction": RED_CHILLI_ADULTERATED,
                    "sensor_prediction": RED_CHILLI_ADULTERATED,
                    "fused_prediction": RED_CHILLI_ADULTERATED,
                    "image_authentic_probability": "0.100000",
                    "image_adulterated_probability": "0.900000",
                    "sensor_authentic_probability": "0.200000",
                    "sensor_adulterated_probability": "0.800000",
                    "fused_authentic_probability": "0.150000",
                    "fused_adulterated_probability": "0.850000",
                    "processing_status": "ok",
                    "warning": "",
                }
            ]
            write_predictions_csv(rows, pred_csv)
            with self.assertRaises(RocGenerationError):
                load_sample_level_predictions(pred_csv)

            with self.assertRaises(RocGenerationError):
                compute_roc_curves(
                    [
                        {
                            "sample_id": "10%_Adulterated",
                            "y_true": 1,
                            "image": 0.9,
                            "sensor": 0.8,
                            "fused": 0.85,
                        }
                    ]
                )


if __name__ == "__main__":
    unittest.main()
