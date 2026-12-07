"""Backward-compatibility tests for the existing Flask application.

Importing app.py loads the ImageNet gatekeeper and the real checkpoints, so this module is
skipped unless explicitly enabled:
    FOODTRUST_RUN_APP_TESTS=1 python -m unittest tests.test_legacy_app -v
"""

from __future__ import annotations

import io
import os
import unittest

from tests.helpers import complete_sensor_payload, image_bytes

RUN_LEGACY_APP = os.environ.get("FOODTRUST_RUN_APP_TESTS") == "1"


@unittest.skipUnless(RUN_LEGACY_APP, "set FOODTRUST_RUN_APP_TESTS=1 to run the legacy Flask app tests")
class LegacyAppCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app as app_module

        cls.app_module = app_module
        cls.client = app_module.app.test_client()

    def test_index_page_still_served(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"FoodTrust", response.data)

    def test_sensor_live_endpoint_still_works(self):
        response = self.client.get("/sensor/live")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        for key in ("temp", "hum", "gas", "light", "source", "is_hardware_connected"):
            self.assertIn(key, body)

    def test_sensor_dataset_endpoint_still_works(self):
        response = self.client.get("/sensor/dataset")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertIn("count", body)

    def test_predict_requires_image(self):
        response = self.client.post("/predict")
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_predict_rejects_partial_sensor_fields(self):
        response = self.client.post(
            "/predict",
            data={
                "image": (io.BytesIO(image_bytes()), "sample.jpg"),
                "temp": "28.4",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_predict_legacy_response_shape(self):
        response = self.client.post(
            "/predict",
            data={"image": (io.BytesIO(image_bytes()), "sample.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        for key in (
            "case_id",
            "class",
            "confidence",
            "is_safe",
            "authenticity_label",
            "process_time_ms",
            "blockchain_hash",
            "model_evidence",
            "agent",
        ):
            self.assertIn(key, body)
        self.app_module.PENDING_CASES.pop(body["case_id"], None)
        self.app_module._save_pending_cases(self.app_module.PENDING_CASES)

    def test_predict_accepts_complete_sensor_fields(self):
        response = self.client.post(
            "/predict",
            data={
                "image": (io.BytesIO(image_bytes()), "sample.jpg"),
                "temp": "28.4",
                "hum": "59.2",
                "gas": "412",
                "light": "315",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertIn(body["class"], self.app_module.CANONICAL_CLASSES)
        self.app_module.PENDING_CASES.pop(body["case_id"], None)
        self.app_module._save_pending_cases(self.app_module.PENDING_CASES)

    def test_new_api_is_registered_alongside_legacy_routes(self):
        response = self.client.get("/api/v1/models/status")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["data"]["image"]["available"])
        self.assertTrue(body["data"]["sensor"]["available"])

    def test_new_combined_api_with_real_models(self):
        response = self.client.post(
            "/api/v1/analyze",
            data={
                "image": (io.BytesIO(image_bytes()), "sample.jpg"),
                **{key: str(value) for key, value in complete_sensor_payload().items()},
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["service"], "combined")


if __name__ == "__main__":
    unittest.main()
