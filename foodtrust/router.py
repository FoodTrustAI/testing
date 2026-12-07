"""Deterministic no-LLM router.

Routing rules, in priority order:
  1. image + complete sensor values -> combined
  2. image only (or incomplete/invalid sensors) -> image
  3. complete sensor values only -> sensor
  4. attempted but incomplete/invalid sensor values -> clarification
  5. no model input + general food/adulteration question -> knowledge
  6. anything else -> clarification

The router never calls a model itself and never invents a combined result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .sensor_service import SENSOR_FEATURE_ORDER, inspect_sensor_payload

_ACTION_RE = re.compile(
    r"\b(analyz|analys|scan|classif|predict|evaluat|inspect|examine|verify|test|check)\w*\b"
)
_QUESTION_RE = re.compile(
    r"\b(what|why|how|which|explain|tell|difference|meaning|define|describe|list|document)\b"
)
_GREETING_RE = re.compile(r"^\s*(hi|hello|hey|good morning|good afternoon|good evening)\b")
_DEMONSTRATIVE_SAMPLE_RE = re.compile(
    r"\b(my|this|that|the)\s+(sample|image|photo|picture|batch|reading|sensor|frame)\b"
)

_KNOWLEDGE_TERMS = (
    "adulter",
    "authentic",
    "purity",
    "pure",
    "food safety",
    "red chilli",
    "red chili",
    "chilli",
    "turmeric",
    "haldi",
    "image model",
    "vision model",
    "sensor model",
    "sensor",
    "temperature",
    "humidity",
    "gas",
    "light",
    "lux",
    "mq135",
    "mq-135",
    "dataset",
    "accuracy",
    "calibration",
    "class",
    "classes",
    "mobilenet",
    "randomforest",
    "random forest",
    "router",
    "routing",
    "combined",
    "fusion",
    "knowledge",
    "api",
    "endpoint",
    "model",
    "models",
    "unit",
    "units",
    "esp32",
    "labelled",
    "labeled",
    "validation",
)

_ACCEPTED_INPUTS = {
    "image": "multipart field 'image' (JPEG, PNG, or WEBP; maximum 10 MB)",
    "sensor": {
        "required_fields": list(SENSOR_FEATURE_ORDER),
        "aliases": {
            "temperature": ["temperature", "temp", "temperature_c", "temp_avg"],
            "humidity": ["humidity", "hum", "humidity_pct", "humidity_avg"],
            "gas": ["gas", "gas_adc", "gas_adc_mq135", "gas_adc_avg", "mq135"],
            "light": ["light", "light_lux", "light_lux_bh1750", "light_lux_avg", "lux"],
        },
    },
    "query": "text question about food adulteration, the models, units, datasets, or routing",
}


@dataclass
class RoutingDecision:
    service: str
    intent: str
    reason: str
    query: str = ""
    has_image: bool = False
    sensor_status: str = "absent"
    missing_sensor_fields: list[str] = field(default_factory=list)
    sensor_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "service": self.service,
            "category": self.service,
            "intent": self.intent,
            "reason": self.reason,
            "query": self.query,
            "has_image": self.has_image,
            "sensor_status": self.sensor_status,
            "missing_sensor_fields": list(self.missing_sensor_fields),
            "sensor_errors": list(self.sensor_errors),
            "warnings": list(self.warnings),
            "llm_used": False,
        }


def classify_text_intent(query: str) -> str:
    """Classify text-only intent without semantic models."""
    text = str(query or "").strip().lower()
    if not text:
        return "empty"
    if _GREETING_RE.search(text) and len(text.split()) <= 4:
        return "greeting"

    has_question = bool(_QUESTION_RE.search(text)) or "?" in text
    has_action = bool(_ACTION_RE.search(text))
    has_knowledge = any(term in text for term in _KNOWLEDGE_TERMS)
    points_at_sample = bool(_DEMONSTRATIVE_SAMPLE_RE.search(text))

    if has_action and points_at_sample and not has_question:
        return "model_action"
    if has_question and has_knowledge:
        return "knowledge"
    if has_knowledge and not has_action:
        return "knowledge"
    if has_action:
        return "model_action"
    return "ambiguous"


def route_request(query: str = "", has_image: bool = False, sensor_payload=None) -> RoutingDecision:
    """Select exactly one service category using only input presence and lexical intent."""
    query_text = str(query or "").strip()
    inspection = inspect_sensor_payload(sensor_payload)
    sensor_status = inspection["status"]
    missing = list(inspection["missing"])
    errors = list(inspection["errors"])
    warnings: list[str] = []

    if has_image and sensor_status == "complete":
        return RoutingDecision(
            service="combined",
            intent="image_and_sensor",
            reason="An image and complete sensor values were provided; both models run independently.",
            query=query_text,
            has_image=True,
            sensor_status=sensor_status,
        )

    if has_image:
        if sensor_status == "partial":
            warnings.append(
                "Sensor values were incomplete, so sensor inference was not run. Missing: "
                + ", ".join(missing)
            )
        elif sensor_status == "invalid":
            warnings.append(
                "Sensor values were invalid, so sensor inference was not run. " + " ".join(errors)
            )
        return RoutingDecision(
            service="image",
            intent="image",
            reason="An image was provided; image analysis was selected.",
            query=query_text,
            has_image=True,
            sensor_status=sensor_status,
            missing_sensor_fields=missing,
            sensor_errors=errors,
            warnings=warnings,
        )

    if sensor_status == "complete":
        return RoutingDecision(
            service="sensor",
            intent="sensor",
            reason="All four sensor values were provided and no image was uploaded.",
            query=query_text,
            sensor_status=sensor_status,
        )

    if sensor_status in ("partial", "invalid"):
        warnings.append("No model was run because the sensor input was incomplete or invalid.")
        return RoutingDecision(
            service="clarification",
            intent="sensor_incomplete",
            reason="Sensor values were provided but are incomplete or invalid.",
            query=query_text,
            sensor_status=sensor_status,
            missing_sensor_fields=missing,
            sensor_errors=errors,
            warnings=warnings,
        )

    intent = classify_text_intent(query_text)
    if intent == "knowledge":
        return RoutingDecision(
            service="knowledge",
            intent=intent,
            reason="No model input was provided and the query matches a food/adulteration knowledge topic.",
            query=query_text,
            sensor_status=sensor_status,
        )

    if intent == "model_action":
        reason = "The query asks for a sample analysis, but no image or complete sensor values were provided."
    elif intent == "empty":
        reason = "No image, sensor values, or question was provided."
    elif intent == "greeting":
        reason = "The message is a greeting; no analysis target was provided."
    else:
        reason = "The request is ambiguous and no image or complete sensor values were provided."

    return RoutingDecision(
        service="clarification",
        intent=intent,
        reason=reason,
        query=query_text,
        sensor_status=sensor_status,
        warnings=warnings,
    )


def clarification_payload(decision: RoutingDecision) -> dict:
    """Build the user-facing clarification body for a routed clarification decision."""
    message = (
        "Please provide an image, all four sensor values (temperature, humidity, gas, light), "
        "or a specific food/adulteration question."
    )
    if decision.intent == "sensor_incomplete":
        if decision.missing_sensor_fields:
            message = (
                "Sensor analysis needs all four fields. Missing: "
                + ", ".join(decision.missing_sensor_fields)
                + "."
            )
        elif decision.sensor_errors:
            message = "Sensor values are invalid: " + " ".join(decision.sensor_errors)
    elif decision.intent == "model_action":
        message = (
            "You asked for a sample analysis, but no image or complete sensor reading was provided. "
            "Upload an image and/or send temperature, humidity, gas and light."
        )
    elif decision.intent == "greeting":
        message = (
            "Hello. Upload a sample image, send all four sensor values, or ask a food/adulteration "
            "question."
        )

    return {
        "status": "clarification",
        "message": message,
        "detected_intent": decision.intent,
        "missing_sensor_fields": list(decision.missing_sensor_fields),
        "sensor_errors": list(decision.sensor_errors),
        "accepted_inputs": _ACCEPTED_INPUTS,
        "examples": [
            "Upload an image with multipart field 'image'.",
            "Send {\"temperature\": 28.4, \"humidity\": 59.2, \"gas\": 412, \"light\": 315.0}.",
            "Ask: 'What classes can the image model predict?'",
        ],
    }
