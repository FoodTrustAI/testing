"""Unit and artifact-compatibility tests for the sensor model service."""

from __future__ import annotations

import os
import tempfile
import unittest

from foodtrust.errors import InferenceError, ModelUnavailableError, ValidationError
from foodtrust.sensor_service import (
    SENSOR_FEATURE_ORDER,
    SensorAnalysisService,
    inspect_sensor_payload,
    normalize_sensor_payload,
)
from tests.helpers import FailingEstimator, RecordingEstimator

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SENSOR_PATH = os.path.join(REPO_ROOT, "model", "sensor_model.joblib")


class SensorValidationTests(unittest.TestCase):
    def test_complete_payload_keeps_exact_feature_order(self):
        values = normalize_sensor_payload(
            {"temp": 28.4, "hum": 59.2, "gas": 412, "light": 315.0}
        )
        self.assertEqual(
            [values[field] for field in SENSOR_FEATURE_ORDER],
            [28.4, 59.2, 412.0, 315.0],
        )

    def test_dataset_aliases_are_supported(self):
        values = normalize_sensor_payload(
            {
                "temp_avg": "28.4",
                "humidity_avg": "59.2",
                "gas_adc_avg": "412",
                "light_lux_avg": "315",
            }
        )
        self.assertEqual(values["temperature"], 28.4)
        self.assertEqual(values["humidity"], 59.2)
        self.assertEqual(values["gas"], 412.0)
        self.assertEqual(values["light"], 315.0)

    def test_nested_sensor_object_is_supported(self):
        values = normalize_sensor_payload(
            {"sensor": {"temperature": 28.4, "humidity": 59.2, "gas": 412, "light": 315}}
        )
        self.assertEqual(values["gas"], 412.0)

    def test_missing_fields_are_reported(self):
        with self.assertRaises(ValidationError) as context:
            normalize_sensor_payload({"temperature": 28.4})
        self.assertEqual(context.exception.code, "validation_error")
        self.assertIn("humidity", context.exception.details["missing_fields"])

    def test_empty_payload_is_rejected(self):
        with self.assertRaises(ValidationError):
            normalize_sensor_payload({})
        with self.assertRaises(ValidationError):
            normalize_sensor_payload(None)

    def test_nan_and_infinite_values_are_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf"), "nan", "inf", "-inf"):
            with self.subTest(value=bad):
                with self.assertRaises(ValidationError):
                    normalize_sensor_payload(
                        {"temperature": bad, "humidity": 50, "gas": 400, "light": 300}
                    )

    def test_boolean_and_non_numeric_values_are_rejected(self):
        for bad in (True, False, "hot", [], {}):
            with self.subTest(value=bad):
                with self.assertRaises(ValidationError):
                    normalize_sensor_payload(
                        {"temperature": bad, "humidity": 50, "gas": 400, "light": 300}
                    )

    def test_conflicting_aliases_are_rejected(self):
        with self.assertRaises(ValidationError):
            normalize_sensor_payload(
                {
                    "temperature": 28.4,
                    "temp": 30.0,
                    "humidity": 50,
                    "gas": 400,
                    "light": 300,
                }
            )

    def test_aliases_used_are_reported(self):
        inspection = inspect_sensor_payload(
            {"temp_avg": 28.4, "hum": 59.2, "gas_adc_mq135": 412, "light_lux_bh1750": 315}
        )
        self.assertEqual(inspection["aliases_used"]["temperature"], "temp_avg")
        self.assertEqual(inspection["aliases_used"]["gas"], "gas_adc_mq135")

    def test_units_are_reported_without_conversion(self):
        inspection = inspect_sensor_payload(
            {"temperature": 28.4, "humidity": 59.2, "gas": 412, "light": 315}
        )
        self.assertEqual(inspection["units"]["temperature"], "celsius")
        self.assertEqual(inspection["units"]["gas"], "mq135_adc_raw")
        self.assertEqual(inspection["units"]["light"], "lux")


class SensorServiceTests(unittest.TestCase):
    def test_missing_model_file_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            service = SensorAnalysisService(os.path.join(directory, "missing.joblib"))
            with self.assertRaises(ModelUnavailableError):
                service.load()
            self.assertFalse(service.loaded)
            self.assertEqual(service.status()["load_error"], "model_missing")

    def test_feature_count_mismatch_is_rejected(self):
        estimator = RecordingEstimator()
        estimator.n_features_in_ = 3
        with self.assertRaises(ModelUnavailableError):
            SensorAnalysisService.validate_estimator(estimator)

    def test_missing_predict_proba_is_rejected(self):
        class NoProba:
            n_features_in_ = 4
            classes_ = ["a", "b"]

        with self.assertRaises(ModelUnavailableError):
            SensorAnalysisService.validate_estimator(NoProba())

    def test_service_passes_vector_in_exact_order(self):
        estimator = RecordingEstimator()
        service = SensorAnalysisService("unused.joblib")
        service._estimator = estimator
        service._classes = list(estimator.classes_)
        service.loaded = True

        result = service.analyze(
            {"light": 315, "gas": 412, "humidity": 59.2, "temperature": 28.4}
        )

        self.assertEqual(estimator.last_input, [[28.4, 59.2, 412.0, 315.0]])
        self.assertEqual(result["predicted_class"], "Red_Chilli_Authentic")
        self.assertEqual(result["feature_vector"], [28.4, 59.2, 412.0, 315.0])
        self.assertFalse(result["unit_conversion_applied"])
        self.assertEqual(result["probabilities"]["Red_Chilli_Authentic"], 0.8)

    def test_inference_failure_is_wrapped(self):
        service = SensorAnalysisService("unused.joblib")
        service._estimator = FailingEstimator()
        service._classes = list(service._estimator.classes_)
        service.loaded = True

        with self.assertRaises(InferenceError):
            service.analyze({"temperature": 28, "humidity": 50, "gas": 400, "light": 300})

    def test_unloaded_service_refuses_inference(self):
        service = SensorAnalysisService("unused.joblib")
        with self.assertRaises(ModelUnavailableError):
            service.analyze({"temperature": 28, "humidity": 50, "gas": 400, "light": 300})

    @unittest.skipUnless(os.path.isfile(SENSOR_PATH), "real sensor artifact is not present")
    def test_real_artifact_contract(self):
        service = SensorAnalysisService(SENSOR_PATH)
        service.load()
        self.assertTrue(service.loaded)
        self.assertEqual(service.status()["n_features_in"], 4)
        self.assertEqual(service.status()["n_estimators"], 100)
        self.assertEqual(
            service.classes,
            ["Red_Chilli_Adulterated", "Red_Chilli_Authentic"],
        )
        result = service.analyze(
            {"temperature": 28.4, "humidity": 59.2, "gas": 412, "light": 315.0}
        )
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
        self.assertIn(result["predicted_class"], service.classes)


if __name__ == "__main__":
    unittest.main()
