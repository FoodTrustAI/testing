"""Unit and checkpoint-compatibility tests for the image model service."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest

import torch
import torch.nn as nn
from PIL import Image

from foodtrust.errors import ModelUnavailableError, PayloadTooLargeError, ValidationError
from foodtrust.image_service import MAX_IMAGE_BYTES, ImageAnalysisService
from tests.helpers import image_bytes

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHECKPOINT_PATH = os.path.join(REPO_ROOT, "model", "FoodTrust-model.pth")
CLASSES_PATH = os.path.join(REPO_ROOT, "model", "FoodTrust-model_classes.json")


class FixedLogitModel(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, inputs):
        return self.logits.unsqueeze(0).expand(inputs.size(0), -1)


def write_fixture(directory: str, logits=(0.0, 2.0, 1.0, 0.0), classes=None):
    classes = classes or ["A", "B", "C", "D"]
    checkpoint = os.path.join(directory, "model.pth")
    class_file = os.path.join(directory, "classes.json")
    model = FixedLogitModel(logits)
    torch.save(model.state_dict(), checkpoint)
    with open(class_file, "w", encoding="utf-8") as handle:
        json.dump(classes, handle)
    return checkpoint, class_file, logits


class ImageServiceTests(unittest.TestCase):
    def test_missing_checkpoint_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            service = ImageAnalysisService(
                os.path.join(directory, "missing.pth"),
                os.path.join(directory, "classes.json"),
            )
            with self.assertRaises(ModelUnavailableError):
                service.load()
            self.assertFalse(service.loaded)

    def test_invalid_class_mapping_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, class_file, _ = write_fixture(directory)
            with open(class_file, "w", encoding="utf-8") as handle:
                json.dump({"A": 0}, handle)
            service = ImageAnalysisService(checkpoint, class_file)
            with self.assertRaises(ModelUnavailableError):
                service.load()

    def test_duplicate_classes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, class_file, _ = write_fixture(directory)
            with open(class_file, "w", encoding="utf-8") as handle:
                json.dump(["A", "A", "C", "D"], handle)
            service = ImageAnalysisService(checkpoint, class_file)
            with self.assertRaises(ModelUnavailableError):
                service.load()

    def test_checkpoint_shape_mismatch_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, class_file, _ = write_fixture(directory, logits=(0.0, 1.0, 2.0))
            service = ImageAnalysisService(
                checkpoint,
                class_file,
                model_factory=lambda count: FixedLogitModel((0.0, 1.0, 2.0, 3.0)),
            )
            with self.assertRaises(ModelUnavailableError):
                service.load()

    def test_inference_returns_real_softmax_probabilities(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, class_file, logits = write_fixture(
                directory, logits=(0.0, 4.0, 1.0, 0.0)
            )
            service = ImageAnalysisService(
                checkpoint,
                class_file,
                model_factory=lambda count: FixedLogitModel(logits),
                transform=lambda image: torch.zeros(3, 224, 224),
            )
            service.load()
            result = service.predict_bytes(image_bytes())
            self.assertEqual(result["predicted_class"], "B")
            self.assertGreater(result["confidence"], 0.7)
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
            self.assertEqual(result["class_order"], ["A", "B", "C", "D"])

    def test_non_image_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, class_file, logits = write_fixture(directory)
            service = ImageAnalysisService(
                checkpoint,
                class_file,
                model_factory=lambda count: FixedLogitModel(logits),
                transform=lambda image: torch.zeros(3, 224, 224),
            )
            service.load()
            with self.assertRaises(ValidationError):
                service.predict_bytes(b"this is not an image")

    def test_unsupported_image_format_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, class_file, logits = write_fixture(directory)
            service = ImageAnalysisService(
                checkpoint,
                class_file,
                model_factory=lambda count: FixedLogitModel(logits),
                transform=lambda image: torch.zeros(3, 224, 224),
            )
            service.load()
            buffer = io.BytesIO()
            Image.new("RGB", (64, 64), (0, 255, 0)).save(buffer, format="GIF")
            with self.assertRaises(ValidationError):
                service.predict_bytes(buffer.getvalue())

    def test_tiny_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, class_file, logits = write_fixture(directory)
            service = ImageAnalysisService(
                checkpoint,
                class_file,
                model_factory=lambda count: FixedLogitModel(logits),
                transform=lambda image: torch.zeros(3, 224, 224),
            )
            service.load()
            with self.assertRaises(ValidationError):
                service.predict_bytes(image_bytes(size=(16, 16)))

    def test_oversized_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, class_file, logits = write_fixture(directory)
            service = ImageAnalysisService(
                checkpoint,
                class_file,
                model_factory=lambda count: FixedLogitModel(logits),
                transform=lambda image: torch.zeros(3, 224, 224),
            )
            service.load()
            with self.assertRaises(PayloadTooLargeError):
                service.predict_bytes(b"x" * (MAX_IMAGE_BYTES + 1))

    def test_unloaded_service_refuses_inference(self):
        service = ImageAnalysisService("unused.pth", "unused.json")
        with self.assertRaises(ModelUnavailableError):
            service.predict_bytes(image_bytes())

    @unittest.skipUnless(
        os.path.isfile(CHECKPOINT_PATH) and os.path.isfile(CLASSES_PATH),
        "real image checkpoint is not present",
    )
    def test_real_checkpoint_loads_strictly_and_predicts(self):
        service = ImageAnalysisService(CHECKPOINT_PATH, CLASSES_PATH)
        service.load()
        self.assertTrue(service.loaded)
        self.assertEqual(len(service.classes), 4)
        result = service.predict_bytes(image_bytes())
        self.assertIn(result["predicted_class"], service.classes)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
        self.assertEqual(result["input"]["model_input"], "224x224 center crop")


if __name__ == "__main__":
    unittest.main()
