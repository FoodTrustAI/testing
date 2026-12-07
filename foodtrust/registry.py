"""Startup model registry.

Exactly one image service and one sensor service are created for the Flask process.
The registry never raises during normal startup; failures are logged and surfaced through
GET /api/v1/models/status and per-request 503 responses.
"""

from __future__ import annotations

import logging
import os

from .errors import ModelUnavailableError
from .image_service import ImageAnalysisService
from .sensor_service import SensorAnalysisService

LOGGER = logging.getLogger(__name__)


def _relative(path: str, base_dir: str) -> str:
    try:
        return os.path.relpath(path, base_dir)
    except ValueError:
        return os.path.basename(path)


class ModelRegistry:
    def __init__(self, base_dir: str, *, device: str = "cpu") -> None:
        self.base_dir = os.path.abspath(base_dir)
        model_dir = os.path.join(self.base_dir, "model")

        checkpoint_path = os.path.join(model_dir, "FoodTrust-model.pth")
        if not os.path.isfile(checkpoint_path):
            # Preserve the legacy fallback used by app.py, but never expose the absolute path.
            legacy_path = os.path.abspath(
                os.path.join(self.base_dir, "..", "FoodTrust-model", "FoodTrust-model.pth")
            )
            if os.path.isfile(legacy_path):
                checkpoint_path = legacy_path

        self.image_service = ImageAnalysisService(
            checkpoint_path=checkpoint_path,
            classes_path=os.path.join(model_dir, "FoodTrust-model_classes.json"),
            device=device,
        )
        self.sensor_service = SensorAnalysisService(
            model_path=os.path.join(model_dir, "sensor_model.joblib"),
        )
        self._loaded_once = False

    def load_all(self) -> None:
        """Load each artifact once; log clear, path-safe startup messages."""
        self._loaded_once = True

        try:
            self.image_service.load()
            LOGGER.info(
                "Image model ready (%d classes, artifact=%s)",
                len(self.image_service.classes),
                os.path.basename(self.image_service.checkpoint_path),
            )
        except ModelUnavailableError as exc:
            LOGGER.error("Image model unavailable: %s", exc.internal_message)
        except Exception:  # noqa: BLE001 - startup must not crash the whole app
            LOGGER.exception("Unexpected image model loading failure")

        try:
            self.sensor_service.load()
            LOGGER.info(
                "Sensor model ready (%s, %d features, artifact=%s)",
                type(self.sensor_service.estimator).__name__,
                int(getattr(self.sensor_service.estimator, "n_features_in_", 0)),
                os.path.basename(self.sensor_service.model_path),
            )
        except ModelUnavailableError as exc:
            LOGGER.error("Sensor model unavailable: %s", exc.internal_message)
        except Exception:  # noqa: BLE001
            LOGGER.exception("Unexpected sensor model loading failure")

    def load_all_or_raise(self) -> None:
        """Strict variant used by integration tests and operational checks."""
        self.image_service.load()
        self.sensor_service.load()
        self._loaded_once = True

    def status(self) -> dict:
        return {
            "loaded_once": self._loaded_once,
            "image": self.image_service.status(),
            "sensor": self.sensor_service.status(),
            "paths_exposed": False,
        }

    def safe_artifact_label(self, path: str) -> str:
        return _relative(path, self.base_dir)
