"""Tests for RAG-powered intelligent orchestration, API endpoint, and UI contract."""

from __future__ import annotations

import io
import os
import unittest

from flask import Flask

from foodtrust.api import register_api
from foodtrust.errors import InferenceError, ModelUnavailableError
from foodtrust.knowledge import KnowledgeRetriever
from foodtrust.orchestrator import IntelligentAnalysisOrchestrator
from tests.helpers import (
    FakeImageService,
    FakeKnowledgeService,
    FakeRegistry,
    FakeSensorService,
    complete_sensor_payload,
    image_bytes,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KNOWLEDGE_PATH = os.path.join(REPO_ROOT, "knowledge", "food_knowledge.json")
LEARNED_PATH = os.path.join(REPO_ROOT, "agent_memory", "learned_knowledge.json")
INDEX_HTML_PATH = os.path.join(REPO_ROOT, "templates", "index.html")


class _FailingKnowledgeService:
    def query(self, _text: str):
        raise RuntimeError("simulated RAG store failure")

    def status(self):
        return {"service": "knowledge", "available": False}


class _LoadErrorKnowledgeService:
    def query(self, text: str):
        return {
            "query": text,
            "status": "no_match",
            "answer": "Knowledge unavailable.",
            "matches": [],
            "suggestions": [],
            "load_error": "knowledge_file_missing",
        }

    def status(self):
        return {"service": "knowledge", "available": False}


class _FailingFusionService:
    def fuse_binary_results(self, _img, _sen):
        raise InferenceError(
            "Simulated fusion failure",
            public_message="Fusion step failed.",
        )


def _make_app(
    *,
    image_service=None,
    sensor_service=None,
    knowledge_service=None,
    orchestrator=None,
):
    app = Flask(__name__)
    app.config.update(TESTING=True, PROPAGATE_EXCEPTIONS=False)
    img_svc = image_service or FakeImageService()
    sen_svc = sensor_service or FakeSensorService()
    kn_svc = knowledge_service or KnowledgeRetriever(KNOWLEDGE_PATH, LEARNED_PATH)
    register_api(
        app,
        image_service=img_svc,
        sensor_service=sen_svc,
        knowledge_service=kn_svc,
        registry=FakeRegistry(img_svc, sen_svc),
        orchestrator=orchestrator,
    )
    return app, img_svc, sen_svc, kn_svc


class IntelligentOrchestratorTests(unittest.TestCase):
    def test_combined_image_and_sensor_runs_both_and_fusion(self):
        app, img_svc, sen_svc, _ = _make_app()
        client = app.test_client()
        response = client.post(
            "/api/v1/analyze/intelligent",
            data={
                "session_id": "FT-20261208-001",
                "image": (io.BytesIO(image_bytes()), "chilli.jpg"),
                **{k: str(v) for k, v in complete_sensor_payload().items()},
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["service"], "intelligent")
        data = body["data"]
        self.assertEqual(data["session_id"], "FT-20261208-001")
        self.assertEqual(data["plan"]["strategy"], "combined_fusion")
        self.assertEqual(data["plan"]["selected_services"], ["image", "sensor", "fusion"])
        self.assertTrue(data["plan"]["allowlisted"])
        self.assertEqual(len(img_svc.calls), 1)
        self.assertEqual(len(sen_svc.calls), 1)
        self.assertIsNotNone(data["image"])
        self.assertIsNotNone(data["sensor"])
        self.assertIsNotNone(data["fusion"])
        self.assertEqual(data["final_result"]["source_model"], "decision_level_fusion")
        # FakeImageService gives Red_Chilli_Authentic=0.91, Red_Chilli_Adulterated=0.04
        # Normalized binary: 0.91/0.95 = 0.957895, 0.04/0.95 = 0.042105
        # FakeSensorService gives Authentic=0.06, Adulterated=0.94
        # 50:50 fusion: Authentic=0.508947, Adulterated=0.491053 -> Authentic
        self.assertEqual(data["final_result"]["predicted_class"], "Red_Chilli_Authentic")
        self.assertFalse(data["llm_used"])
        self.assertTrue(data["rag"]["references"])
        self.assertIn("FT-20261208-001", data["explanation"])

    def test_image_only_analysis_when_sensor_missing(self):
        app, img_svc, sen_svc, _ = _make_app()
        response = app.test_client().post(
            "/api/v1/analyze/intelligent",
            data={
                "session_id": "FT-20261208-002",
                "image": (io.BytesIO(image_bytes()), "chilli.jpg"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        data = body["data"]
        self.assertEqual(data["plan"]["strategy"], "image_only")
        self.assertEqual(data["plan"]["selected_services"], ["image"])
        self.assertEqual(len(img_svc.calls), 1)
        self.assertEqual(len(sen_svc.calls), 0)
        self.assertIsNotNone(data["image"])
        self.assertIsNone(data["sensor"])
        self.assertIsNone(data["fusion"])
        self.assertEqual(data["final_result"]["source_model"], "image")
        self.assertEqual(data["final_result"]["predicted_class"], "Red_Chilli_Authentic")

    def test_image_with_partial_sensor_falls_back_to_image_only_with_warning(self):
        app, img_svc, sen_svc, _ = _make_app()
        response = app.test_client().post(
            "/api/v1/analyze/intelligent",
            data={
                "session_id": "FT-20261208-003",
                "image": (io.BytesIO(image_bytes()), "chilli.jpg"),
                "temperature": "28.4",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["data"]["plan"]["strategy"], "image_only")
        self.assertEqual(len(img_svc.calls), 1)
        self.assertEqual(len(sen_svc.calls), 0)
        self.assertTrue(any("incomplete" in w.lower() for w in body["warnings"]))

    def test_sensor_only_analysis_when_image_missing(self):
        app, img_svc, sen_svc, _ = _make_app()
        response = app.test_client().post(
            "/api/v1/analyze/intelligent",
            json={
                "session_id": "FT-20261208-004",
                **complete_sensor_payload(),
            },
        )
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        data = body["data"]
        self.assertEqual(data["plan"]["strategy"], "sensor_only")
        self.assertEqual(data["plan"]["selected_services"], ["sensor"])
        self.assertEqual(len(img_svc.calls), 0)
        self.assertEqual(len(sen_svc.calls), 1)
        self.assertIsNone(data["image"])
        self.assertIsNotNone(data["sensor"])
        self.assertIsNone(data["fusion"])
        self.assertEqual(data["final_result"]["source_model"], "sensor")
        self.assertEqual(data["final_result"]["predicted_class"], "Red_Chilli_Adulterated")

    def test_missing_both_inputs_rejected(self):
        app, img_svc, sen_svc, _ = _make_app()
        response = app.test_client().post(
            "/api/v1/analyze/intelligent",
            json={"session_id": "FT-20261208-005"},
        )
        self.assertEqual(response.status_code, 400)
        body = response.get_json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "validation_error")
        self.assertEqual(img_svc.calls, [])
        self.assertEqual(sen_svc.calls, [])

    def test_missing_image_and_partial_sensor_rejected(self):
        app, *_ = _make_app()
        response = app.test_client().post(
            "/api/v1/analyze/intelligent",
            json={"session_id": "FT-20261208-006", "temperature": 28.4},
        )
        self.assertEqual(response.status_code, 400)
        body = response.get_json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "validation_error")

    def test_invalid_or_missing_session_id_rejected(self):
        app, img_svc, sen_svc, _ = _make_app()
        for bad_session in ("", "   ", "../bad", "bad session with spaces", "bad/id"):
            with self.subTest(session_id=bad_session):
                response = app.test_client().post(
                    "/api/v1/analyze/intelligent",
                    json={"session_id": bad_session, **complete_sensor_payload()},
                )
                self.assertEqual(response.status_code, 400)
                body = response.get_json()
                self.assertFalse(body["ok"])
                self.assertEqual(body["error"]["code"], "validation_error")
        self.assertEqual(img_svc.calls, [])
        self.assertEqual(sen_svc.calls, [])

    def test_rag_retrieval_exception_returns_503(self):
        app, img_svc, sen_svc, _ = _make_app(knowledge_service=_FailingKnowledgeService())
        response = app.test_client().post(
            "/api/v1/analyze/intelligent",
            json={"session_id": "FT-20261208-007", **complete_sensor_payload()},
        )
        self.assertEqual(response.status_code, 503)
        body = response.get_json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "rag_unavailable")
        self.assertEqual(img_svc.calls, [])
        self.assertEqual(sen_svc.calls, [])

    def test_rag_load_error_returns_503(self):
        app, *_ = _make_app(knowledge_service=_LoadErrorKnowledgeService())
        response = app.test_client().post(
            "/api/v1/analyze/intelligent",
            json={"session_id": "FT-20261208-008", **complete_sensor_payload()},
        )
        self.assertEqual(response.status_code, 503)
        body = response.get_json()
        self.assertEqual(body["error"]["code"], "rag_unavailable")

    def test_invalid_orchestration_decision_rejected_by_allowlist(self):
        bad_plans = [
            {"strategy": "combined_fusion", "selected_services": ["image", "shell_exec"]},
            {"strategy": "arbitrary_strategy", "selected_services": ["image"]},
            {"strategy": "image_only", "selected_services": []},
            {"strategy": "combined_fusion", "selected_services": ["image", "fusion"]},
            "not-a-dict",
        ]
        for bad_plan in bad_plans:
            with self.subTest(bad_plan=bad_plan):
                img_svc = FakeImageService()
                sen_svc = FakeSensorService()
                orch = IntelligentAnalysisOrchestrator(
                    image_service=img_svc,
                    sensor_service=sen_svc,
                    knowledge_service=FakeKnowledgeService(),
                    planner=lambda **_kwargs: bad_plan,
                )
                app, *_ = _make_app(
                    image_service=img_svc,
                    sensor_service=sen_svc,
                    orchestrator=orch,
                )
                response = app.test_client().post(
                    "/api/v1/analyze/intelligent",
                    data={
                        "session_id": "FT-20261208-009",
                        "image": (io.BytesIO(image_bytes()), "chilli.jpg"),
                        **{k: str(v) for k, v in complete_sensor_payload().items()},
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(response.status_code, 500)
                body = response.get_json()
                self.assertFalse(body["ok"])
                self.assertEqual(body["error"]["code"], "invalid_orchestration_decision")
                self.assertEqual(img_svc.calls, [])
                self.assertEqual(sen_svc.calls, [])

    def test_ml_service_failure_surfaces_error(self):
        failing_img = FakeImageService(
            error=ModelUnavailableError("missing ckpt", public_message="Image model unavailable.")
        )
        app, *_ = _make_app(image_service=failing_img)
        response = app.test_client().post(
            "/api/v1/analyze/intelligent",
            data={
                "session_id": "FT-20261208-010",
                "image": (io.BytesIO(image_bytes()), "chilli.jpg"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 503)
        body = response.get_json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "model_unavailable")

        failing_sen = FakeSensorService(
            error=InferenceError("sensor crash", public_message="Sensor inference failed.")
        )
        app2, *_ = _make_app(sensor_service=failing_sen)
        response2 = app2.test_client().post(
            "/api/v1/analyze/intelligent",
            json={"session_id": "FT-20261208-011", **complete_sensor_payload()},
        )
        self.assertEqual(response2.status_code, 500)
        body2 = response2.get_json()
        self.assertFalse(body2["ok"])
        self.assertEqual(body2["error"]["code"], "inference_error")

    def test_fusion_service_failure_surfaces_error_without_fabrication(self):
        # Case A: explicit fusion service failure
        img_svc = FakeImageService()
        sen_svc = FakeSensorService()
        orch = IntelligentAnalysisOrchestrator(
            image_service=img_svc,
            sensor_service=sen_svc,
            knowledge_service=FakeKnowledgeService(),
            fusion_service=_FailingFusionService(),
        )
        app, *_ = _make_app(image_service=img_svc, sensor_service=sen_svc, orchestrator=orch)
        response = app.test_client().post(
            "/api/v1/analyze/intelligent",
            data={
                "session_id": "FT-20261208-012",
                "image": (io.BytesIO(image_bytes()), "chilli.jpg"),
                **{k: str(v) for k, v in complete_sensor_payload().items()},
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 500)
        body = response.get_json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "inference_error")

        # Case B: zero Red Chilli probability mass prevents fusion
        zero_chilli_img = FakeImageService(
            result={
                "model": "image",
                "predicted_class": "Turmeric_Authentic",
                "confidence": 1.0,
                "probabilities": {
                    "Red_Chilli_Adulterated": 0.0,
                    "Red_Chilli_Authentic": 0.0,
                    "Turmeric_Adulterated": 0.0,
                    "Turmeric_Authentic": 1.0,
                },
                "limitations": [],
            }
        )
        app2, *_ = _make_app(image_service=zero_chilli_img)
        response2 = app2.test_client().post(
            "/api/v1/analyze/intelligent",
            data={
                "session_id": "FT-20261208-013",
                "image": (io.BytesIO(image_bytes()), "turmeric.jpg"),
                **{k: str(v) for k, v in complete_sensor_payload().items()},
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response2.status_code, 200)
        body2 = response2.get_json()
        self.assertTrue(body2["ok"])
        self.assertEqual(body2["data"]["final_result"]["predicted_class"], "Not Red Chilli")
        self.assertEqual(body2["data"]["final_result"]["source_model"], "image_identity_gate")
        self.assertEqual(body2["data"]["final_result"]["detected_class"], "Turmeric_Authentic")

    def test_frontend_html_has_rag_powered_panel_and_no_manual_tabs(self):
        with open(INDEX_HTML_PATH, "r", encoding="utf-8") as handle:
            html = handle.read()

        self.assertIn("Model Analysis &ndash; RAG Powered", html)
        self.assertIn(
            "Knowledge-guided intelligent food adulteration analysis using available image and sensor evidence.",
            html,
        )
        self.assertIn("Run Intelligent Analysis", html)
        self.assertIn("/api/v1/analyze/intelligent", html)
        self.assertIn("intel-image-status", html)
        self.assertIn("intel-sensor-status", html)
        self.assertIn("intel-rag-status", html)
        self.assertIn("intel-strategy", html)
        self.assertIn("intel-knowledge-summary", html)
        self.assertIn("intel-services", html)
        self.assertIn("intel-final-result", html)

        # Manual tabs and buttons must be removed
        for removed_id in ("btn-api-image", "btn-api-sensor", "btn-api-combined", "btn-api-knowledge"):
            self.assertNotIn(removed_id, html)

        # Existing hardware / timed-average dataset builder must remain intact
        self.assertIn("ESP32 Timed Average Dataset Builder", html)
        self.assertIn("btn-sd-webserial", html)
        self.assertIn("btn-read-esp32", html)
        self.assertIn("chk-sd-manual", html)


if __name__ == "__main__":
    unittest.main()
