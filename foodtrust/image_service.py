"""Image model loading and inference for the FoodTrust MobileNetV2 checkpoint.

The service is intentionally single-instance: the registry loads it once at application
startup, and every request reuses the same model and transform objects.

Verified checkpoint structure (2026-12-07):
  - plain torch state_dict (OrderedDict)
  - torchvision.models.mobilenet_v2
  - classifier.1.weight shape (4, 1280)
  - class order from model/FoodTrust-model_classes.json
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import warnings
from typing import Any, Callable

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

from .errors import InferenceError, ModelUnavailableError, PayloadTooLargeError, ValidationError

LOGGER = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MIN_IMAGE_SIDE = 32
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMAGE_LIMITATIONS = [
    "The image model returns a statistical prediction, not a laboratory confirmation.",
    "The repository does not contain the original training script, so preprocessing is "
    "verified against the existing inference code only.",
    "Class order is defined by model/FoodTrust-model_classes.json.",
    "No real-world accuracy metric is claimed by this integration.",
]


def build_transform() -> transforms.Compose:
    """Preprocessing used by the existing FoodTrust inference code."""
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class ImageAnalysisService:
    """Load one MobileNetV2 checkpoint and expose validated image inference."""

    def __init__(
        self,
        checkpoint_path: str,
        classes_path: str,
        *,
        device: str = "cpu",
        model_factory: Callable[[int], nn.Module] | None = None,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.checkpoint_path = os.fspath(checkpoint_path)
        self.classes_path = os.fspath(classes_path)
        self.device = torch.device(device)
        self._model_factory = model_factory or self._build_mobilenet
        self._transform = transform or build_transform()
        self._model: nn.Module | None = None
        self._classes: list[str] | None = None
        self.load_error: str | None = None
        self.loaded = False

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _build_mobilenet(num_classes: int) -> nn.Module:
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
        return model

    def _load_classes(self) -> list[str]:
        if not os.path.isfile(self.classes_path):
            raise ModelUnavailableError(
                f"Class mapping file is missing: {self.classes_path}",
                public_message="Image model class mapping is missing.",
            )
        try:
            with open(self.classes_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelUnavailableError(
                f"Class mapping could not be read: {exc}",
                public_message="Image model class mapping could not be read.",
            ) from exc

        if not isinstance(payload, list) or not payload:
            raise ModelUnavailableError(
                "Class mapping must be a non-empty JSON list.",
                public_message="Image model class mapping is invalid.",
            )
        classes = [str(item) for item in payload]
        if any(not item.strip() for item in classes) or len(set(classes)) != len(classes):
            raise ModelUnavailableError(
                "Class mapping contains empty or duplicate entries.",
                public_message="Image model class mapping is invalid.",
            )
        return classes

    def load(self) -> None:
        """Load checkpoint exactly once. Raises ModelUnavailableError on failure."""
        self.loaded = False
        self.load_error = None
        self._model = None
        self._classes = None

        if not os.path.isfile(self.checkpoint_path):
            self.load_error = "checkpoint_missing"
            raise ModelUnavailableError(
                f"Image checkpoint is missing: {self.checkpoint_path}",
                public_message="Image model checkpoint is missing.",
            )

        classes = self._load_classes()
        try:
            payload: Any = torch.load(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=True,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced as a controlled load error
            self.load_error = "checkpoint_unreadable"
            raise ModelUnavailableError(
                f"Image checkpoint could not be read: {exc}",
                public_message="Image model checkpoint could not be read.",
            ) from exc

        if isinstance(payload, dict) and "state_dict" in payload:
            payload = payload["state_dict"]
        if not isinstance(payload, dict):
            self.load_error = "checkpoint_format"
            raise ModelUnavailableError(
                "Image checkpoint is not a state dictionary.",
                public_message="Image model checkpoint has an unsupported format.",
            )

        try:
            model = self._model_factory(len(classes))
            model.load_state_dict(payload, strict=True)
            model.to(self.device)
            model.eval()
        except Exception as exc:  # noqa: BLE001
            self.load_error = "checkpoint_incompatible"
            raise ModelUnavailableError(
                f"Image checkpoint is incompatible with the expected architecture: {exc}",
                public_message="Image model checkpoint is incompatible with the expected architecture.",
            ) from exc

        self._model = model
        self._classes = classes
        self.loaded = True
        LOGGER.info(
            "Image model loaded: %d classes, device=%s, artifact=%s",
            len(classes),
            self.device,
            os.path.basename(self.checkpoint_path),
        )

    # ------------------------------------------------------------------ inference
    @property
    def model(self) -> nn.Module | None:
        return self._model

    @property
    def classes(self) -> list[str]:
        return list(self._classes or [])

    @property
    def transform(self) -> Callable[[Image.Image], torch.Tensor]:
        return self._transform

    def _require_loaded(self) -> tuple[nn.Module, list[str]]:
        if not self.loaded or self._model is None or not self._classes:
            raise ModelUnavailableError(
                "Image model is not loaded.",
                public_message="Image model is unavailable.",
            )
        return self._model, self._classes

    @staticmethod
    def _decode_image(image_bytes: bytes) -> tuple[Image.Image, str]:
        if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
            raise ValidationError(
                "Image payload is empty.",
                public_message="No image data was provided.",
            )
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise PayloadTooLargeError(
                f"Image payload is {len(image_bytes)} bytes; limit is {MAX_IMAGE_BYTES}.",
                public_message="The uploaded image is too large.",
                details={"max_bytes": MAX_IMAGE_BYTES},
            )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                image = Image.open(io.BytesIO(image_bytes))
                image.load()
        except Image.DecompressionBombError as exc:
            raise PayloadTooLargeError(
                f"Image exceeds the pixel limit: {exc}",
                public_message="The uploaded image has too many pixels.",
            ) from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValidationError(
                f"Uploaded bytes are not a readable image: {exc}",
                public_message="The uploaded file is not a readable image.",
            ) from exc

        image_format = (image.format or "").upper()
        if image_format not in ALLOWED_IMAGE_FORMATS:
            raise ValidationError(
                f"Unsupported image format: {image_format or 'unknown'}",
                public_message="Unsupported image format. Use JPEG, PNG, or WEBP.",
                details={"allowed_formats": sorted(ALLOWED_IMAGE_FORMATS)},
            )

        width, height = image.size
        if width < MIN_IMAGE_SIDE or height < MIN_IMAGE_SIDE:
            raise ValidationError(
                f"Image is too small: {width}x{height}",
                public_message=f"Image dimensions must be at least {MIN_IMAGE_SIDE}x{MIN_IMAGE_SIDE} pixels.",
            )
        if width * height > MAX_IMAGE_PIXELS:
            raise PayloadTooLargeError(
                f"Image is {width}x{height}, above the pixel limit.",
                public_message="The uploaded image has too many pixels.",
                details={"max_pixels": MAX_IMAGE_PIXELS},
            )

        return image.convert("RGB"), image_format

    def predict_bytes(self, image_bytes: bytes) -> dict:
        """Validate an image and return actual class probabilities."""
        model, classes = self._require_loaded()
        image, image_format = self._decode_image(image_bytes)

        try:
            tensor = self._transform(image).unsqueeze(0).to(self.device)
            tensor = tensor.to(dtype=torch.float32)
            with torch.inference_mode():
                logits = model(tensor)
                if logits.ndim != 2 or logits.shape[1] != len(classes):
                    raise InferenceError(
                        f"Unexpected model output shape: {tuple(logits.shape)}",
                        public_message="Image model returned an unexpected output shape.",
                    )
                probabilities = torch.softmax(logits[0], dim=0).detach().cpu()
        except InferenceError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(
                f"Image inference failed: {exc}",
                public_message="Image model inference failed.",
            ) from exc

        prob_values = [float(value) for value in probabilities.tolist()]
        if not prob_values or any(not math.isfinite(value) for value in prob_values):
            raise InferenceError(
                "Image model returned non-finite probabilities.",
                public_message="Image model returned invalid probabilities.",
            )

        top_index = max(range(len(prob_values)), key=prob_values.__getitem__)
        return {
            "model": "image",
            "model_type": "MobileNetV2 (PyTorch)",
            "predicted_class": classes[top_index],
            "predicted_index": top_index,
            "confidence": round(prob_values[top_index], 6),
            "probabilities": {
                class_name: round(prob_values[index], 6)
                for index, class_name in enumerate(classes)
            },
            "class_order": list(classes),
            "input": {
                "format": image_format,
                "width": image.width,
                "height": image.height,
                "model_input": "224x224 center crop",
                "normalization": "ImageNet mean/std",
            },
            "limitations": list(IMAGE_LIMITATIONS),
        }

    def status(self) -> dict:
        return {
            "service": "image",
            "available": bool(self.loaded),
            "artifact": os.path.basename(self.checkpoint_path),
            "classes": self.classes,
            "device": str(self.device),
            "load_error": self.load_error,
            "preprocessing": {
                "resize": 256,
                "center_crop": 224,
                "normalization": "ImageNet",
            },
        }

