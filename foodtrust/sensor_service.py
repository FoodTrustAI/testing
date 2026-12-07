"""Sensor model loading, validation, and inference.

The artifact is a scikit-learn RandomForestClassifier verified to expect four features.
The artifact does **not** declare feature names, so the service enforces the project's
documented order:

    temperature, humidity, gas, light

Units are reported but never converted. The existing ESP32 firmware, frontend, and CSV
headers are all treated as the source of truth for those units:

    temperature -> Celsius
    humidity    -> percent relative humidity
    gas         -> raw MQ-135 ADC
    light       -> lux (BH1750)
"""

from __future__ import annotations

import logging
import math
import numbers
import os
import warnings
from typing import Any

import joblib
import numpy as np

from .errors import InferenceError, ModelUnavailableError, ValidationError

LOGGER = logging.getLogger(__name__)

SENSOR_FEATURE_ORDER = ("temperature", "humidity", "gas", "light")
SENSOR_UNITS = {
    "temperature": "celsius",
    "humidity": "percent_relative_humidity",
    "gas": "mq135_adc_raw",
    "light": "lux",
}

SENSOR_ALIASES = {
    "temperature": (
        "temperature",
        "temp",
        "temperature_c",
        "temp_c",
        "temp_avg",
    ),
    "humidity": (
        "humidity",
        "hum",
        "humidity_pct",
        "humidity_avg",
        "humid",
    ),
    "gas": (
        "gas",
        "gas_adc",
        "gas_adc_mq135",
        "gas_adc_avg",
        "mq135",
        "mq_135",
    ),
    "light": (
        "light",
        "light_lux",
        "light_lux_bh1750",
        "light_lux_avg",
        "lux",
    ),
}

_ALIAS_TO_CANONICAL = {
    alias: canonical
    for canonical, aliases in SENSOR_ALIASES.items()
    for alias in aliases
}

SENSOR_LIMITATIONS = [
    "The sensor model was trained on a synthetic dataset; no real-world accuracy is claimed.",
    "The joblib artifact does not declare feature names; the enforced order is "
    "temperature, humidity, gas, light.",
    "Predictions require the same units used during training: Celsius, %RH, MQ-135 ADC, lux. "
    "No unit conversion is applied.",
    "Validate against independently labelled ESP32 readings before operational use.",
    "A sensor prediction is a screening signal, not a laboratory adulteration test.",
]


def _json_scalar_to_float(field: str, raw: Any) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"{field} must be a number, not a boolean")
    if isinstance(raw, numbers.Real):
        value = float(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if text == "":
            raise ValueError(f"{field} is empty")
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"{field} is not numeric") from exc
    else:
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def _flatten_payload(payload: Any) -> tuple[dict, list[str]]:
    """Merge one optional nested sensor/telemetry object into a flat mapping."""
    errors: list[str] = []
    if payload is None:
        return {}, errors
    if not isinstance(payload, dict):
        return {}, ["Sensor payload must be a JSON object."]

    flat = dict(payload)
    for nested_key in ("sensor", "telemetry"):
        if nested_key not in payload:
            continue
        nested = payload[nested_key]
        if not isinstance(nested, dict):
            errors.append(f"{nested_key} must be an object.")
            continue
        for key, value in nested.items():
            # Top-level values win if both forms are present; the conflict check catches
            # differing numeric values for the same canonical field.
            flat.setdefault(key, value)
    return flat, errors


def inspect_sensor_payload(payload: Any) -> dict:
    """Deterministically inspect aliases and numeric validity without loading a model."""
    flat, errors = _flatten_payload(payload)
    provided: dict[str, float] = {}
    aliases_used: dict[str, str] = {}

    for canonical, aliases in SENSOR_ALIASES.items():
        candidates: list[tuple[str, Any]] = []
        for alias in aliases:
            if alias in flat:
                value = flat[alias]
                if value is None:
                    continue
                if isinstance(value, str) and value.strip() == "":
                    continue
                candidates.append((alias, value))

        if not candidates:
            continue

        parsed_values: list[float] = []
        for alias, raw in candidates:
            try:
                parsed_values.append(_json_scalar_to_float(canonical, raw))
            except ValueError as exc:
                errors.append(str(exc))

        if len(set(parsed_values)) > 1:
            errors.append(f"Conflicting values provided for {canonical}.")
        if parsed_values:
            provided[canonical] = parsed_values[0]
            aliases_used[canonical] = candidates[0][0]

    missing = [field for field in SENSOR_FEATURE_ORDER if field not in provided]

    if errors:
        status = "invalid"
    elif not provided:
        status = "absent"
    elif missing:
        status = "partial"
    else:
        status = "complete"

    return {
        "status": status,
        "values": provided,
        "missing": missing,
        "errors": errors,
        "aliases_used": aliases_used,
        "provided_fields": list(provided.keys()),
        "feature_order": list(SENSOR_FEATURE_ORDER),
        "units": dict(SENSOR_UNITS),
    }


def normalize_sensor_payload(payload: Any) -> dict:
    """Return validated canonical values or raise a client-safe ValidationError."""
    inspection = inspect_sensor_payload(payload)
    if inspection["status"] == "complete":
        return inspection["values"]

    if inspection["status"] == "absent":
        raise ValidationError(
            "No sensor values were provided.",
            public_message="Provide temperature, humidity, gas and light sensor values.",
            details={"required_fields": list(SENSOR_FEATURE_ORDER)},
        )
    if inspection["status"] == "partial":
        raise ValidationError(
            f"Missing sensor fields: {', '.join(inspection['missing'])}",
            public_message="Some sensor fields are missing.",
            details={
                "missing_fields": inspection["missing"],
                "required_fields": list(SENSOR_FEATURE_ORDER),
            },
        )
    raise ValidationError(
        f"Invalid sensor values: {inspection['errors']}",
        public_message="One or more sensor values are invalid.",
        details={
            "field_errors": inspection["errors"],
            "required_fields": list(SENSOR_FEATURE_ORDER),
        },
    )


class SensorAnalysisService:
    """Load one joblib sensor estimator and run validated inference."""

    def __init__(self, model_path: str) -> None:
        self.model_path = os.fspath(model_path)
        self._estimator: Any = None
        self._classes: list[str] = []
        self.load_error: str | None = None
        self.version_warning: str | None = None
        self.loaded = False

    # ------------------------------------------------------------------ loading
    def _unwrap(self, payload: Any) -> tuple[Any, list[str] | None]:
        if isinstance(payload, dict) and "model" in payload:
            estimator = payload["model"]
            columns = payload.get("feature_columns") or payload.get("features")
            return estimator, list(columns) if columns else None
        return payload, None

    @staticmethod
    def validate_estimator(estimator: Any) -> None:
        if not hasattr(estimator, "predict_proba") or not callable(estimator.predict_proba):
            raise ModelUnavailableError(
                "Sensor artifact does not expose predict_proba().",
                public_message="Sensor model has an unsupported format.",
            )
        if not hasattr(estimator, "n_features_in_"):
            raise ModelUnavailableError(
                "Sensor artifact does not declare n_features_in_.",
                public_message="Sensor model does not declare its feature count.",
            )
        try:
            feature_count = int(estimator.n_features_in_)
        except (TypeError, ValueError) as exc:
            raise ModelUnavailableError(
                f"Sensor artifact has an invalid n_features_in_: {estimator.n_features_in_}",
                public_message="Sensor model has an invalid feature count.",
            ) from exc
        if feature_count != len(SENSOR_FEATURE_ORDER):
            raise ModelUnavailableError(
                f"Sensor artifact expects {feature_count} features; expected 4.",
                public_message="Sensor model feature count does not match the required four features.",
                details={"expected_features": len(SENSOR_FEATURE_ORDER)},
            )
        classes = getattr(estimator, "classes_", None)
        if classes is None or len(classes) == 0:
            raise ModelUnavailableError(
                "Sensor artifact does not declare classes_.",
                public_message="Sensor model does not declare output classes.",
            )

    def load(self) -> None:
        self.loaded = False
        self.load_error = None
        self.version_warning = None
        self._estimator = None
        self._classes = []

        if not os.path.isfile(self.model_path):
            self.load_error = "model_missing"
            raise ModelUnavailableError(
                f"Sensor model is missing: {self.model_path}",
                public_message="Sensor model is missing.",
            )

        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                payload = joblib.load(self.model_path)
        except Exception as exc:  # noqa: BLE001
            self.load_error = "model_unreadable"
            raise ModelUnavailableError(
                f"Sensor model could not be loaded: {exc}",
                public_message="Sensor model could not be loaded.",
            ) from exc

        captured_messages = [str(item.message) for item in captured if str(item.message).strip()]
        incompatible = [message for message in captured_messages if "InconsistentVersionWarning" in message or "version" in message.lower()]
        if incompatible:
            self.version_warning = incompatible[0].splitlines()[0][:240]
            LOGGER.warning("Sensor model version warning: %s", self.version_warning)

        estimator, feature_columns = self._unwrap(payload)
        if feature_columns is not None:
            normalized = [str(column).strip().lower() for column in feature_columns]
            if normalized != list(SENSOR_FEATURE_ORDER):
                raise ModelUnavailableError(
                    f"Sensor artifact feature columns are {feature_columns}; expected {list(SENSOR_FEATURE_ORDER)}.",
                    public_message="Sensor model feature schema does not match the required order.",
                )

        try:
            self.validate_estimator(estimator)
        except ModelUnavailableError as exc:
            self.load_error = "model_incompatible"
            raise exc

        self._estimator = estimator
        self._classes = [str(item) for item in getattr(estimator, "classes_", [])]
        self.loaded = True
        LOGGER.info(
            "Sensor model loaded: type=%s, features=%d, classes=%s, artifact=%s",
            type(estimator).__name__,
            int(estimator.n_features_in_),
            self._classes,
            os.path.basename(self.model_path),
        )

    # ------------------------------------------------------------------ inference
    @property
    def estimator(self) -> Any:
        return self._estimator

    @property
    def classes(self) -> list[str]:
        return list(self._classes)

    def _require_loaded(self) -> Any:
        if not self.loaded or self._estimator is None:
            raise ModelUnavailableError(
                "Sensor model is not loaded.",
                public_message="Sensor model is unavailable.",
            )
        return self._estimator

    @staticmethod
    def _vector(values: dict[str, float]) -> list[float]:
        return [float(values[field]) for field in SENSOR_FEATURE_ORDER]

    def analyze(self, payload: Any) -> dict:
        estimator = self._require_loaded()
        values = normalize_sensor_payload(payload)
        vector = self._vector(values)

        try:
            probabilities = np.asarray(estimator.predict_proba([vector]), dtype=float)
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(
                f"Sensor inference failed: {exc}",
                public_message="Sensor model inference failed.",
            ) from exc

        if probabilities.ndim != 2 or probabilities.shape[0] != 1:
            raise InferenceError(
                f"Unexpected sensor probability shape: {probabilities.shape}",
                public_message="Sensor model returned an unexpected output shape.",
            )
        if probabilities.shape[1] != len(self._classes):
            raise InferenceError(
                "Sensor probability count does not match declared classes.",
                public_message="Sensor model returned inconsistent class probabilities.",
            )
        if not np.isfinite(probabilities).all():
            raise InferenceError(
                "Sensor model returned non-finite probabilities.",
                public_message="Sensor model returned invalid probabilities.",
            )

        row = [float(value) for value in probabilities[0].tolist()]
        top_index = max(range(len(row)), key=row.__getitem__)
        limitations = list(SENSOR_LIMITATIONS)
        if self.version_warning:
            limitations.append(
                "The artifact was trained with a different scikit-learn version; "
                "validate predictions before operational use."
            )

        return {
            "model": "sensor",
            "model_type": type(estimator).__name__,
            "predicted_class": self._classes[top_index],
            "predicted_index": top_index,
            "confidence": round(row[top_index], 6),
            "probabilities": {
                class_name: round(row[index], 6)
                for index, class_name in enumerate(self._classes)
            },
            "features": {field: values[field] for field in SENSOR_FEATURE_ORDER},
            "feature_vector": vector,
            "feature_order": list(SENSOR_FEATURE_ORDER),
            "feature_order_source": (
                "configured project order; the joblib artifact has no feature_names_in_"
            ),
            "units": dict(SENSOR_UNITS),
            "unit_conversion_applied": False,
            "model_metadata": {
                "n_features_in": int(getattr(estimator, "n_features_in_", 0)),
                "n_estimators": int(getattr(estimator, "n_estimators", 0) or 0),
                "classes": self.classes,
                "version_warning": self.version_warning,
            },
            "limitations": limitations,
        }

    def status(self) -> dict:
        estimator = self._estimator
        return {
            "service": "sensor",
            "available": bool(self.loaded),
            "artifact": os.path.basename(self.model_path),
            "model_type": type(estimator).__name__ if estimator is not None else None,
            "n_features_in": int(getattr(estimator, "n_features_in_", 0)) if estimator is not None else None,
            "feature_order": list(SENSOR_FEATURE_ORDER),
            "classes": self.classes,
            "n_estimators": int(getattr(estimator, "n_estimators", 0) or 0) if estimator is not None else None,
            "version_warning": self.version_warning,
            "load_error": self.load_error,
            "unit_conversion_applied": False,
        }
