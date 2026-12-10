"""Red Chilli decision-level fusion between existing image and sensor services.

This module combines conditional binary Red Chilli probabilities from the 4-class
MobileNetV2 image service with averaged binary Red Chilli probabilities from the
RandomForest sensor service.

Important methodological notes:
- Supports ONLY the two Red Chilli classes in fixed canonical order:
    1. ``Red_Chilli_Authentic``
    2. ``Red_Chilli_Adulterated``
- Turmeric classes are excluded from binary extraction, fusion, and evaluation.
- Image binary probabilities are *conditional* on the model's two Red Chilli classes
  and do not establish that the image model independently recognized Red Chilli.
- The default 50:50 fusion weights are an experimental baseline, not optimized or
  scientifically validated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .errors import InferenceError, ValidationError

RED_CHILLI_AUTHENTIC = "Red_Chilli_Authentic"
RED_CHILLI_ADULTERATED = "Red_Chilli_Adulterated"
RED_CHILLI_CLASSES = (RED_CHILLI_AUTHENTIC, RED_CHILLI_ADULTERATED)

DEFAULT_IMAGE_WEIGHT = 0.5
DEFAULT_SENSOR_WEIGHT = 0.5
PROBABILITY_SUM_TOLERANCE = 1e-3

FUSION_LIMITATIONS = [
    "Image binary probabilities are conditional on the model's two Red Chilli classes; "
    "they do not establish independent spice-type recognition.",
    "The 50:50 fusion weights are an experimental baseline and have not been optimized "
    "or scientifically validated.",
    "Turmeric classes are excluded from binary Red Chilli fusion.",
]


def _validate_scalar_probability(name: str, raw_value: Any) -> float:
    if isinstance(raw_value, bool):
        raise ValidationError(
            f"Probability {name} must be numeric, not boolean.",
            public_message="Invalid probability value.",
        )
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"Probability {name} is not numeric: {raw_value!r}",
            public_message="Invalid probability value.",
        ) from exc
    if not math.isfinite(value):
        raise ValidationError(
            f"Probability {name} is not finite: {raw_value!r}",
            public_message="Non-finite probability value.",
        )
    if value < 0.0:
        raise ValidationError(
            f"Probability {name} cannot be negative: {value}",
            public_message="Negative probability value.",
        )
    return value


def validate_and_normalize_binary_probs(
    probabilities: Mapping[str, Any],
    *,
    source: str = "model",
    tolerance: float = PROBABILITY_SUM_TOLERANCE,
) -> dict[str, float]:
    """Validate a binary Red Chilli probability mapping and return normalized values."""
    if not isinstance(probabilities, Mapping):
        raise ValidationError(
            f"{source} probabilities must be a mapping.",
            public_message="Invalid probability structure.",
        )

    missing = [cls for cls in RED_CHILLI_CLASSES if cls not in probabilities]
    if missing:
        raise ValidationError(
            f"{source} probabilities missing required Red Chilli classes: {missing}",
            public_message="Missing required Red Chilli class probabilities.",
        )

    p_auth = _validate_scalar_probability(f"{source}.{RED_CHILLI_AUTHENTIC}", probabilities[RED_CHILLI_AUTHENTIC])
    p_adul = _validate_scalar_probability(f"{source}.{RED_CHILLI_ADULTERATED}", probabilities[RED_CHILLI_ADULTERATED])

    total = p_auth + p_adul
    if not math.isfinite(total) or total <= 0.0:
        raise ValidationError(
            f"{source} binary probability sum must be positive; got {total}.",
            public_message="Invalid probability sum.",
        )
    if abs(total - 1.0) > tolerance:
        raise ValidationError(
            f"{source} binary probabilities must sum to 1.0 (±{tolerance}); got {total:.6f}.",
            public_message="Invalid probability sum.",
        )

    return {
        RED_CHILLI_AUTHENTIC: p_auth / total,
        RED_CHILLI_ADULTERATED: p_adul / total,
    }


def extract_red_chilli_binary_image_probabilities(
    image_probabilities: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract and normalize conditional Red Chilli probabilities from 4-class image output.

    Ignores Turmeric probabilities and validates that Red Chilli probability mass > 0.
    """
    if not isinstance(image_probabilities, Mapping):
        raise ValidationError(
            "Image probabilities must be a mapping.",
            public_message="Invalid image probability payload.",
        )

    missing = [cls for cls in RED_CHILLI_CLASSES if cls not in image_probabilities]
    if missing:
        raise ValidationError(
            f"Image probabilities missing Red Chilli classes: {missing}",
            public_message="Image output does not contain Red Chilli classes.",
        )

    p_auth = _validate_scalar_probability(
        f"image.{RED_CHILLI_AUTHENTIC}", image_probabilities[RED_CHILLI_AUTHENTIC]
    )
    p_adul = _validate_scalar_probability(
        f"image.{RED_CHILLI_ADULTERATED}", image_probabilities[RED_CHILLI_ADULTERATED]
    )

    red_chilli_mass = p_auth + p_adul
    if not math.isfinite(red_chilli_mass) or red_chilli_mass <= 0.0:
        raise InferenceError(
            "Image Red Chilli probability mass is zero or invalid; cannot compute conditional binary prediction.",
            public_message="Image prediction has zero Red Chilli probability mass.",
        )

    norm_auth = p_auth / red_chilli_mass
    norm_adul = p_adul / red_chilli_mass
    normalized = {
        RED_CHILLI_AUTHENTIC: norm_auth,
        RED_CHILLI_ADULTERATED: norm_adul,
    }
    predicted_class = (
        RED_CHILLI_AUTHENTIC if norm_auth >= norm_adul else RED_CHILLI_ADULTERATED
    )
    return {
        "predicted_class": predicted_class,
        "probabilities": normalized,
        "red_chilli_mass": red_chilli_mass,
        "class_order": list(RED_CHILLI_CLASSES),
        "conditional_note": (
            "Conditional on the image model's two Red Chilli classes; "
            "does not prove independent Red Chilli recognition."
        ),
    }


def predict_sensor_sample(
    sensor_service: Any,
    readings: Sequence[Mapping[str, Any]],
    *,
    expected_readings: int = 5,
) -> dict[str, Any]:
    """Run all repeated sensor readings for one physical sample and average probabilities.

    Respects `sensor_service.classes` / `classifier.classes_` mapping via `sensor_service.analyze`
    and aggregates the resulting probabilities into the common Red Chilli class order.
    """
    if readings is None or len(readings) != expected_readings:
        count = 0 if readings is None else len(readings)
        raise ValidationError(
            f"Expected exactly {expected_readings} sensor readings per physical sample; got {count}.",
            public_message=f"Expected {expected_readings} sensor readings per sample.",
        )

    per_reading_probs: list[dict[str, float]] = []
    for idx, reading in enumerate(readings, start=1):
        result = sensor_service.analyze(reading)
        raw_probs = result.get("probabilities")
        try:
            validated = validate_and_normalize_binary_probs(
                raw_probs, source=f"sensor_reading_{idx}"
            )
        except ValidationError as exc:
            raise InferenceError(
                f"Sensor reading {idx} produced invalid probabilities: {exc.internal_message}",
                public_message="Sensor reading produced invalid probabilities.",
            ) from exc
        per_reading_probs.append(validated)

    avg_auth = sum(item[RED_CHILLI_AUTHENTIC] for item in per_reading_probs) / expected_readings
    avg_adul = sum(item[RED_CHILLI_ADULTERATED] for item in per_reading_probs) / expected_readings
    averaged = validate_and_normalize_binary_probs(
        {
            RED_CHILLI_AUTHENTIC: avg_auth,
            RED_CHILLI_ADULTERATED: avg_adul,
        },
        source="sensor_sample_average",
    )
    predicted_class = (
        RED_CHILLI_AUTHENTIC
        if averaged[RED_CHILLI_AUTHENTIC] >= averaged[RED_CHILLI_ADULTERATED]
        else RED_CHILLI_ADULTERATED
    )
    return {
        "predicted_class": predicted_class,
        "probabilities": averaged,
        "readings_processed": len(per_reading_probs),
        "class_order": list(RED_CHILLI_CLASSES),
        "per_reading_probabilities": per_reading_probs,
    }


@dataclass(frozen=True)
class FusionWeights:
    image: float = DEFAULT_IMAGE_WEIGHT
    sensor: float = DEFAULT_SENSOR_WEIGHT

    def normalized(self) -> tuple[float, float]:
        w_img = _validate_scalar_probability("weights.image", self.image)
        w_sen = _validate_scalar_probability("weights.sensor", self.sensor)
        total = w_img + w_sen
        if total <= 0.0:
            raise ValidationError(
                "Fusion weights must sum to a positive value.",
                public_message="Invalid fusion weights.",
            )
        return w_img / total, w_sen / total


def fuse_binary_probabilities(
    image_binary_probs: Mapping[str, Any],
    sensor_binary_probs: Mapping[str, Any],
    *,
    image_weight: float = DEFAULT_IMAGE_WEIGHT,
    sensor_weight: float = DEFAULT_SENSOR_WEIGHT,
) -> dict[str, Any]:
    """Combine binary Red Chilli image and sensor probabilities via weighted averaging."""
    img_probs = validate_and_normalize_binary_probs(image_binary_probs, source="image")
    sen_probs = validate_and_normalize_binary_probs(sensor_binary_probs, source="sensor")
    w_img, w_sen = FusionWeights(image=image_weight, sensor=sensor_weight).normalized()

    raw_auth = (w_img * img_probs[RED_CHILLI_AUTHENTIC]) + (w_sen * sen_probs[RED_CHILLI_AUTHENTIC])
    raw_adul = (w_img * img_probs[RED_CHILLI_ADULTERATED]) + (w_sen * sen_probs[RED_CHILLI_ADULTERATED])

    fused = validate_and_normalize_binary_probs(
        {
            RED_CHILLI_AUTHENTIC: raw_auth,
            RED_CHILLI_ADULTERATED: raw_adul,
        },
        source="fused",
    )
    predicted_class = (
        RED_CHILLI_AUTHENTIC
        if fused[RED_CHILLI_AUTHENTIC] >= fused[RED_CHILLI_ADULTERATED]
        else RED_CHILLI_ADULTERATED
    )
    return {
        "predicted_class": predicted_class,
        "probabilities": fused,
        "class_order": list(RED_CHILLI_CLASSES),
        "weights": {"image": w_img, "sensor": w_sen},
        "experimental_baseline_note": (
            "Experimental baseline fusion weights; not optimized or scientifically validated."
        ),
    }


class RedChilliFusionService:
    """Decision-level Red Chilli fusion orchestrator over existing image and sensor services."""

    def __init__(
        self,
        image_service: Any,
        sensor_service: Any,
        *,
        image_weight: float = DEFAULT_IMAGE_WEIGHT,
        sensor_weight: float = DEFAULT_SENSOR_WEIGHT,
    ) -> None:
        self.image_service = image_service
        self.sensor_service = sensor_service
        self.image_weight, self.sensor_weight = FusionWeights(
            image=image_weight, sensor=sensor_weight
        ).normalized()

    def predict_image_red_chilli(self, image_bytes: bytes) -> dict[str, Any]:
        raw_image = self.image_service.predict_bytes(image_bytes)
        return extract_red_chilli_binary_image_probabilities(raw_image.get("probabilities", {}))

    def predict_sensor_red_chilli(
        self,
        readings: Sequence[Mapping[str, Any]],
        *,
        expected_readings: int = 5,
    ) -> dict[str, Any]:
        return predict_sensor_sample(
            self.sensor_service,
            readings,
            expected_readings=expected_readings,
        )

    def analyze_sample(
        self,
        image_bytes: bytes,
        sensor_readings: Sequence[Mapping[str, Any]],
        *,
        expected_readings: int = 5,
    ) -> dict[str, Any]:
        """Evaluate one physical Red Chilli sample across image, sensor, and decision fusion."""
        image_binary = self.predict_image_red_chilli(image_bytes)
        sensor_binary = self.predict_sensor_red_chilli(
            sensor_readings,
            expected_readings=expected_readings,
        )
        return self.fuse_binary_results(image_binary, sensor_binary)

    def fuse_binary_results(
        self,
        image_binary: Mapping[str, Any],
        sensor_binary: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Fuse already-computed binary image and sensor results without re-running inference."""
        fused = fuse_binary_probabilities(
            image_binary.get("probabilities", {}),
            sensor_binary.get("probabilities", {}),
            image_weight=self.image_weight,
            sensor_weight=self.sensor_weight,
        )
        return {
            "class_order": list(RED_CHILLI_CLASSES),
            "image": dict(image_binary),
            "sensor": dict(sensor_binary),
            "fused": fused,
            "limitations": list(FUSION_LIMITATIONS),
        }
