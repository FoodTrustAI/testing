"""Shared test helpers."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def image_bytes(color=(180, 20, 20), size=(320, 320), fmt="JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def complete_sensor_payload() -> dict:
    return {"temperature": 28.4, "humidity": 59.2, "gas": 412, "light": 315.0}


class RecordingEstimator:
    """Small stand-in for the joblib RandomForest during unit tests."""

    def __init__(self, probabilities=None):
        self.n_features_in_ = 4
        self.n_estimators = 100
        self.classes_ = np.array(["Red_Chilli_Adulterated", "Red_Chilli_Authentic"])
        self.probabilities = probabilities if probabilities is not None else [0.2, 0.8]
        self.last_input = None

    def predict_proba(self, rows):
        self.last_input = rows
        return np.asarray([self.probabilities], dtype=float)


class FailingEstimator(RecordingEstimator):
    def predict_proba(self, rows):
        raise RuntimeError("synthetic inference failure")


class FakeImageService:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def predict_bytes(self, data):
        self.calls.append(data)
        if self.error is not None:
            raise self.error
        return self.result or {
            "model": "image",
            "predicted_class": "Red_Chilli_Authentic",
            "confidence": 0.91,
            "probabilities": {
                "Red_Chilli_Adulterated": 0.04,
                "Red_Chilli_Authentic": 0.91,
                "Turmeric_Adulterated": 0.02,
                "Turmeric_Authentic": 0.03,
            },
            "limitations": ["test"],
        }

    def status(self):
        return {"service": "image", "available": True, "load_error": None}


class FakeSensorService:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def analyze(self, payload):
        self.calls.append(payload)
        if self.error is not None:
            raise self.error
        return self.result or {
            "model": "sensor",
            "predicted_class": "Red_Chilli_Adulterated",
            "confidence": 0.94,
            "probabilities": {
                "Red_Chilli_Adulterated": 0.94,
                "Red_Chilli_Authentic": 0.06,
            },
            "features": complete_sensor_payload(),
            "limitations": ["test"],
        }

    def status(self):
        return {"service": "sensor", "available": True, "load_error": None}


class FakeKnowledgeService:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def query(self, text):
        self.calls.append(text)
        if self.error is not None:
            raise self.error
        return self.result or {
            "query": text,
            "status": "matched",
            "answer": "Test answer",
            "matches": [],
            "suggestions": [],
        }

    def status(self):
        return {
            "service": "knowledge",
            "available": True,
            "entries": 1,
            "retrieval": "deterministic_lexical_no_llm",
        }


class FakeRegistry:
    def __init__(self, image_service, sensor_service):
        self.image_service = image_service
        self.sensor_service = sensor_service

    def status(self):
        return {
            "loaded_once": True,
            "image": self.image_service.status(),
            "sensor": self.sensor_service.status(),
            "paths_exposed": False,
        }
