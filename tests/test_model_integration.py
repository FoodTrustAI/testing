"""Integration tests against the real model artifacts.

These are skipped by default so the unit suite can run without large artifacts.
Run with: FOODTRUST_RUN_MODEL_TESTS=1 python -m unittest tests.test_model_integration -v
"""

from __future__ import annotations

import io
import os
import unittest

from flask import Flask

from foodtrust.api import register_api
from foodtrust.knowledge import KnowledgeRetriever
from foodtrust.registry import ModelRegistry
from tests.helpers import complete_sensor_payload, image_bytes

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN_REAL_MODELS = os.environ.get("FOODTRUST_RUN_MODEL_TESTS") == "1"


@unittest.skipUnless(RUN_REAL_MODELS, "set FOODTRUST_RUN_MODEL_TESTS=1 to run real model tests")
class RealModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = ModelRegistry(REPO_ROOT)
        cls.registry.load_all_or_raise()
        cls.knowledge = KnowledgeRetriever(
            os.path.join(REPO_ROOT, "knowledge", "food_knowledge.json"),
            os.path.join(REPO_ROOT, "agent_memory", "learned_knowledge.json"),
        )

    def test_registry_reports_both_models_available(self):
        status = self.registry.status()
        self.assertTrue(status["image"]["available"])
        self.assertTrue(status["sensor"]["available"])
        self.assertEqual(status["image"]["classes"][0], "Red_Chilli_Adulterated")
        self.assertEqual(status["sensor"]["n_features_in"], 4)
        self.assertEqual(status["sensor"]["n_estimators"], 100)
        self.assertFalse(status["paths_exposed"])

    def test_real_image_inference(self):
        result = self.registry.image_service.predict_bytes(image_bytes())
        self.assertIn(result["predicted_class"], self.registry.image_service.classes)
        self.assertEqual(len(result["probabilities"]), 4)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)

    def test_real_sensor_inference_preserves_feature_order(self):
        result = self.registry.sensor_service.analyze(complete_sensor_payload())
        self.assertEqual(result["feature_vector"], [28.4, 59.2, 412.0, 315.0])
        self.assertIn(result["predicted_class"], self.registry.sensor_service.classes)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
        self.assertFalse(result["unit_conversion_applied"])

    def test_real_knowledge_retrieval(self):
        result = self.knowledge.query("What sensor units are expected?")
        self.assertEqual(result["status"], "matched")
        self.assertIn("lux", result["answer"])

    def test_real_combined_api_runs_both_models(self):
        app = Flask(__name__)
        app.config.update(TESTING=True)
        register_api(
            app,
            image_service=self.registry.image_service,
            sensor_service=self.registry.sensor_service,
            knowledge_service=self.knowledge,
            registry=self.registry,
        )
        response = app.test_client().post(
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
        self.assertIsNotNone(body["data"]["image"])
        self.assertIsNotNone(body["data"]["sensor"])
        self.assertIn(body["data"]["agreement"], {"agree", "disagree", "not_comparable"})


if __name__ == "__main__":
    unittest.main()
