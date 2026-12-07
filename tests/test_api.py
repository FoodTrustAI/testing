"""API-level tests using Flask's test client and injected fake services."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest

import torch
import torch.nn as nn
from flask import Flask

from foodtrust.api import register_api
from foodtrust.errors import ModelUnavailableError
from foodtrust.image_service import ImageAnalysisService
from foodtrust.sensor_service import SensorAnalysisService
from tests.helpers import (
    FakeImageService,
    FakeKnowledgeService,
    FakeRegistry,
    FakeSensorService,
    RecordingEstimator,
    complete_sensor_payload,
    image_bytes,
)


class FixedLogitModel(nn.Module):
    def __init__(self, logits=(0.0, 2.0, 1.0, 0.0)):
        super().__init__()
        self.register_buffer("logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, inputs):
        return self.logits.unsqueeze(0).expand(inputs.size(0), -1)


def make_app(image_service=None, sensor_service=None, knowledge_service=None):
    app = Flask(__name__)
    app.config.update(TESTING=True, PROPAGATE_EXCEPTIONS=False)
    image_service = image_service or FakeImageService()
    sensor_service = sensor_service or FakeSensorService()
    knowledge_service = knowledge_service or FakeKnowledgeService()
    register_api(
        app,
        image_service=image_service,
        sensor_service=sensor_service,
        knowledge_service=knowledge_service,
        registry=FakeRegistry(image_service, sensor_service),
    )
    return app, image_service, sensor_service, knowledge_service


def real_sensor_service(estimator=None):
    service = SensorAnalysisService("unused.joblib")
    estimator = estimator or RecordingEstimator()
    service._estimator = estimator
    service._classes = list(estimator.classes_)
    service.loaded = True
    return service


class ApiRoutingTests(unittest.TestCase):
    def test_health(self):
        app, *_ = make_app()
        response = app.test_client().get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["ok"])
        self.assertFalse(body["data"]["llm_used"])

    def test_models_status(self):
        app, *_ = make_app()
        response = app.test_client().get("/api/v1/models/status")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["service"], "status")
        self.assertIn("image", body["data"])
        self.assertIn("sensor", body["data"])
        self.assertIn("knowledge", body["data"])
        self.assertFalse(body["data"]["paths_exposed"])

    def test_image_only_request(self):
        app, image_service, sensor_service, _ = make_app()
        response = app.test_client().post(
            "/api/v1/analyze",
            data={"image": (io.BytesIO(image_bytes()), "sample.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["service"], "image")
        self.assertEqual(body["data"]["routing"]["service"], "image")
        self.assertIsNotNone(body["data"]["image"])
        self.assertEqual(len(image_service.calls), 1)
        self.assertEqual(sensor_service.calls, [])
        self.assertTrue(response.headers["X-Request-ID"])

    def test_raw_image_content_type(self):
        app, image_service, _, _ = make_app()
        response = app.test_client().post(
            "/api/v1/analyze",
            data=image_bytes(),
            content_type="image/jpeg",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["service"], "image")
        self.assertEqual(len(image_service.calls), 1)

    def test_sensor_only_request(self):
        app, image_service, sensor_service, _ = make_app()
        response = app.test_client().post("/api/v1/analyze", json=complete_sensor_payload())
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["service"], "sensor")
        self.assertEqual(body["data"]["routing"]["service"], "sensor")
        self.assertEqual(image_service.calls, [])
        self.assertEqual(len(sensor_service.calls), 1)

    def test_combined_request_runs_both_independently(self):
        app, image_service, sensor_service, _ = make_app()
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
        self.assertEqual(body["data"]["status"], "completed")
        self.assertIsNotNone(body["data"]["image"])
        self.assertIsNotNone(body["data"]["sensor"])
        self.assertEqual(body["data"]["agreement"], "disagree")
        self.assertIn("no fused score", body["data"]["combined_note"])
        self.assertEqual(len(image_service.calls), 1)
        self.assertEqual(len(sensor_service.calls), 1)

    def test_combined_partial_failure_is_not_reported_as_success(self):
        sensor = FakeSensorService(
            error=ModelUnavailableError(
                "internal path C:\\secret\\sensor.joblib missing",
                public_message="Sensor model is unavailable.",
            )
        )
        app, _, _, _ = make_app(sensor_service=sensor)
        response = app.test_client().post(
            "/api/v1/analyze",
            data={
                "image": (io.BytesIO(image_bytes()), "sample.jpg"),
                **{key: str(value) for key, value in complete_sensor_payload().items()},
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 207)
        body = response.get_json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["status"], "partial")
        self.assertIsNotNone(body["data"]["image"])
        self.assertIsNone(body["data"]["sensor"])
        self.assertEqual(body["data"]["failed_service"], "sensor")
        self.assertEqual(body["error"]["code"], "model_unavailable")
        self.assertNotIn("secret", json.dumps(body))

    def test_combined_total_failure_returns_503(self):
        image = FakeImageService(
            error=ModelUnavailableError(public_message="Image model is unavailable.")
        )
        sensor = FakeSensorService(
            error=ModelUnavailableError(public_message="Sensor model is unavailable.")
        )
        app, _, _, _ = make_app(image_service=image, sensor_service=sensor)
        response = app.test_client().post(
            "/api/v1/analyze",
            data={
                "image": (io.BytesIO(image_bytes()), "sample.jpg"),
                **{key: str(value) for key, value in complete_sensor_payload().items()},
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 503)
        body = response.get_json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "combined_failed")
        self.assertEqual(body["data"], None)

    def test_knowledge_question(self):
        app, _, _, knowledge = make_app()
        response = app.test_client().post(
            "/api/v1/analyze", json={"query": "What classes can the image model predict?"}
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["service"], "knowledge")
        self.assertEqual(body["data"]["routing"]["service"], "knowledge")
        self.assertEqual(len(knowledge.calls), 1)

    def test_ambiguous_request_returns_clarification(self):
        app, image_service, sensor_service, knowledge = make_app()
        response = app.test_client().post("/api/v1/analyze", json={"query": "hello there"})
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["service"], "router")
        self.assertEqual(body["data"]["status"], "clarification")
        self.assertEqual(body["data"]["routing"]["service"], "clarification")
        self.assertIn("accepted_inputs", body["data"])
        self.assertEqual(image_service.calls, [])
        self.assertEqual(sensor_service.calls, [])
        self.assertEqual(knowledge.calls, [])

    def test_partial_sensor_fields_return_clarification(self):
        app, _, sensor_service, _ = make_app()
        response = app.test_client().post(
            "/api/v1/analyze", json={"temperature": 28.4, "gas": 400}
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["service"], "router")
        self.assertEqual(body["data"]["status"], "clarification")
        self.assertIn("humidity", body["data"]["missing_sensor_fields"])
        self.assertEqual(sensor_service.calls, [])

    def test_base64_image_is_rejected(self):
        app, *_ = make_app()
        response = app.test_client().post(
            "/api/v1/analyze", json={"image": "data:image/jpeg;base64,AAAA"}
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"]["code"], "validation_error")

    def test_unsupported_content_type_is_rejected(self):
        app, *_ = make_app()
        response = app.test_client().post(
            "/api/v1/analyze", data="<xml/>", content_type="application/xml"
        )
        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.get_json()["error"]["code"], "unsupported_media_type")


class ApiValidationTests(unittest.TestCase):
    def test_image_endpoint_requires_image(self):
        app, *_ = make_app()
        response = app.test_client().post(
            "/api/v1/image/analyze",
            data={"temperature": 28},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("image", response.get_json()["error"]["message"].lower())

    def test_sensor_endpoint_reports_missing_fields(self):
        app, image_service, _, knowledge = make_app(sensor_service=real_sensor_service())
        response = app.test_client().post(
            "/api/v1/sensor/analyze", json={"temperature": 28.4, "gas": 400}
        )
        self.assertEqual(response.status_code, 400)
        body = response.get_json()
        self.assertEqual(body["error"]["code"], "validation_error")
        self.assertIn("humidity", body["error"]["details"]["missing_fields"])
        self.assertIn("light", body["error"]["details"]["missing_fields"])
        self.assertEqual(image_service.calls, [])
        self.assertEqual(knowledge.calls, [])

    def test_sensor_endpoint_rejects_non_finite_value(self):
        app, *_ = make_app(sensor_service=real_sensor_service())
        response = app.test_client().post(
            "/api/v1/sensor/analyze",
            json={
                "temperature": "nan",
                "humidity": 59.2,
                "gas": 412,
                "light": 315,
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"]["code"], "validation_error")

    def test_sensor_endpoint_accepts_aliases(self):
        estimator = RecordingEstimator()
        app, _, _, _ = make_app(sensor_service=real_sensor_service(estimator))
        response = app.test_client().post(
            "/api/v1/sensor/analyze",
            json={
                "temp_avg": 28.4,
                "humidity_avg": 59.2,
                "gas_adc_avg": 412,
                "light_lux_avg": 315,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["service"], "sensor")
        self.assertEqual(estimator.last_input, [[28.4, 59.2, 412.0, 315.0]])

    def test_image_endpoint_rejects_invalid_image_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = os.path.join(directory, "model.pth")
            classes = os.path.join(directory, "classes.json")
            torch.save(FixedLogitModel().state_dict(), checkpoint)
            with open(classes, "w", encoding="utf-8") as handle:
                json.dump(["A", "B", "C", "D"], handle)
            service = ImageAnalysisService(
                checkpoint,
                classes,
                model_factory=lambda count: FixedLogitModel(),
                transform=lambda image: torch.zeros(3, 224, 224),
            )
            service.load()
            app, *_ = make_app(image_service=service)
            response = app.test_client().post(
                "/api/v1/image/analyze",
                data={"image": (io.BytesIO(b"not an image"), "sample.jpg")},
                content_type="multipart/form-data",
            )
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.get_json()["error"]["code"], "validation_error")

    def test_knowledge_endpoint_requires_query(self):
        app, *_ = make_app()
        response = app.test_client().post("/api/v1/knowledge/query", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"]["code"], "validation_error")

    def test_unexpected_error_is_not_leaked(self):
        class ExplodingImageService(FakeImageService):
            def predict_bytes(self, data):
                raise RuntimeError("C:\\secret\\path exploded")

        app, *_ = make_app(image_service=ExplodingImageService())
        response = app.test_client().post(
            "/api/v1/image/analyze",
            data={"image": (io.BytesIO(image_bytes()), "sample.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 500)
        body = response.get_json()
        self.assertFalse(body["ok"])
        self.assertNotIn("secret", json.dumps(body))
        self.assertIn("unexpected", body["error"]["message"].lower())


if __name__ == "__main__":
    unittest.main()
