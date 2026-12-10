"""Phase 2 service API.

The blueprint is registered alongside the legacy Flask routes. It exposes:
  POST /api/v1/analyze
  POST /api/v1/image/analyze
  POST /api/v1/sensor/analyze
  POST /api/v1/knowledge/query
  GET  /api/v1/models/status
  GET  /api/v1/health

All responses use one envelope:
  {ok, service, request_id, data, warnings, error}

No endpoint in this module calls an LLM.
"""

from __future__ import annotations

import logging
import uuid

from flask import Blueprint, Flask, Response, g, jsonify, request
from werkzeug.exceptions import HTTPException

from .errors import (
    ModelUnavailableError,
    PayloadTooLargeError,
    ServiceError,
    UnsupportedMediaTypeError,
    ValidationError,
)
from .hardware_bridge import (
    check_esp32_cam_status,
    fetch_esp32_cam_image,
    validate_30s_collection_payload,
)
from .image_service import MAX_IMAGE_BYTES
from .orchestrator import IntelligentAnalysisOrchestrator, validate_session_id
from .router import clarification_payload, route_request

LOGGER = logging.getLogger(__name__)

_COMBINED_LIMITATIONS = [
    "Image and sensor models run independently; their probabilities are never blended.",
    "A combined response does not prove food safety or identify a specific adulterant.",
    "Agreement between models is not proof of correctness.",
]

_META_KEYS = {
    "query",
    "message",
    "question",
    "text",
    "sensor",
    "telemetry",
    "session_id",
    "sample_id",
}


def _request_id() -> str:
    return uuid.uuid4().hex[:12]


def _begin(service: str) -> str:
    g.request_id = _request_id()
    g.api_service = service
    return g.request_id


def _success(service: str, data: dict, *, status: int = 200, warnings=None):
    request_id = getattr(g, "request_id", _request_id())
    response = jsonify(
        {
            "ok": True,
            "service": service,
            "request_id": request_id,
            "data": data,
            "warnings": list(warnings or []),
            "error": None,
        }
    )
    response.status_code = status
    response.headers["X-Request-ID"] = request_id
    return response


def _error_response(service: str, error: ServiceError):
    request_id = getattr(g, "request_id", _request_id())
    response = jsonify(
        {
            "ok": False,
            "service": service,
            "request_id": request_id,
            "data": None,
            "warnings": [],
            "error": error.to_public_dict(),
        }
    )
    response.status_code = error.http_status
    response.headers["X-Request-ID"] = request_id
    return response


def _partial_response(service: str, data: dict, error: ServiceError, warnings=None):
    request_id = getattr(g, "request_id", _request_id())
    response = jsonify(
        {
            "ok": False,
            "status": "partial",
            "service": service,
            "request_id": request_id,
            "data": data,
            "warnings": list(warnings or []),
            "error": error.to_public_dict(),
        }
    )
    response.status_code = 207
    response.headers["X-Request-ID"] = request_id
    return response


def _first_text(mapping, keys) -> str:
    for key in keys:
        value = mapping.get(key) if hasattr(mapping, "get") else None
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return ""


def _read_limited(file_stream) -> bytes:
    data = file_stream.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise PayloadTooLargeError(
            "Uploaded image exceeds the size limit.",
            public_message="The uploaded image is too large.",
            details={"max_bytes": MAX_IMAGE_BYTES},
        )
    return data


def _parse_model_request() -> tuple[bytes | None, dict, str]:
    """Parse multipart, urlencoded, raw image, or JSON input without trusting filenames."""
    content_type = (request.content_type or "").lower()

    if request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValidationError(
                "JSON body must be an object.",
                public_message="JSON body must be an object.",
            )
        if payload.get("image"):
            raise ValidationError(
                "Base64 JSON images are not accepted.",
                public_message="Send images as multipart field 'image', not base64 JSON.",
            )
        query = _first_text(payload, ("query", "message", "question", "text"))

        sensor_payload: dict = {}
        for nested_key in ("sensor", "telemetry"):
            nested = payload.get(nested_key)
            if isinstance(nested, dict):
                sensor_payload.update(nested)
        for key, value in payload.items():
            if key not in _META_KEYS:
                sensor_payload.setdefault(key, value)
        return None, sensor_payload, query

    if content_type.startswith("multipart/form-data") or content_type.startswith(
        "application/x-www-form-urlencoded"
    ):
        upload = request.files.get("image") or request.files.get("file")
        image_bytes = _read_limited(upload.stream) if upload is not None else None
        query = _first_text(request.form, ("query", "message", "question", "text"))
        sensor_payload = {
            key: value
            for key, value in request.form.items()
            if key not in _META_KEYS
        }
        return image_bytes, sensor_payload, query

    if content_type.startswith("image/"):
        image_bytes = request.get_data(cache=False)
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise PayloadTooLargeError(
                "Raw image exceeds the size limit.",
                public_message="The uploaded image is too large.",
                details={"max_bytes": MAX_IMAGE_BYTES},
            )
        query = str(request.args.get("query") or "").strip()
        return image_bytes, {}, query

    raise UnsupportedMediaTypeError(
        f"Unsupported Content-Type: {content_type or 'missing'}",
        public_message="Use multipart/form-data, application/json, or a raw image content type.",
    )


def _extract_session_id() -> str:
    """Extract sample/session ID from JSON body, form data, or query args."""
    if request.is_json:
        payload = request.get_json(silent=True)
        if isinstance(payload, dict):
            return _first_text(payload, ("session_id", "sample_id"))
        return ""
    form_val = _first_text(request.form, ("session_id", "sample_id"))
    if form_val:
        return form_val
    return _first_text(request.args, ("session_id", "sample_id"))


def _parse_knowledge_request() -> str:
    content_type = (request.content_type or "").lower()
    if content_type.startswith("text/plain"):
        return request.get_data(as_text=True).strip()
    if request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValidationError(
                "JSON body must be an object.",
                public_message="JSON body must be an object.",
            )
        return _first_text(payload, ("query", "message", "question", "text"))
    if content_type.startswith("application/x-www-form-urlencoded") or content_type.startswith(
        "multipart/form-data"
    ):
        return _first_text(request.form, ("query", "message", "question", "text"))
    raise UnsupportedMediaTypeError(
        f"Unsupported Content-Type: {content_type or 'missing'}",
        public_message="Use application/json, text/plain, or form data.",
    )


def _agreement(image_result: dict, sensor_result: dict) -> str:
    comparable = {
        "Red_Chilli_Authentic": "authentic",
        "Red_Chilli_Adulterated": "adulterated",
    }
    image_label = comparable.get(image_result.get("predicted_class"))
    sensor_label = comparable.get(sensor_result.get("predicted_class"))
    if image_label is None or sensor_label is None:
        return "not_comparable"
    return "agree" if image_label == sensor_label else "disagree"


def register_api(
    app: Flask,
    *,
    image_service,
    sensor_service,
    knowledge_service,
    registry=None,
    orchestrator=None,
    camera_opener=None,
) -> Blueprint:
    """Register the Phase 2 API with one model/service instance per Flask process."""
    bp = Blueprint("foodtrust_api_v1", __name__)
    intelligent_orchestrator = orchestrator or IntelligentAnalysisOrchestrator(
        image_service=image_service,
        sensor_service=sensor_service,
        knowledge_service=knowledge_service,
    )

    @bp.errorhandler(ServiceError)
    def _handle_service_error(exc: ServiceError):
        LOGGER.warning("API error %s: %s", exc.code, exc.internal_message)
        service = getattr(g, "api_service", "api")
        return _error_response(service, exc)

    @bp.errorhandler(Exception)
    def _handle_unexpected_error(exc: Exception):
        if isinstance(exc, HTTPException):
            return exc
        LOGGER.exception("Unexpected API failure")
        service = getattr(g, "api_service", "api")
        return _error_response(
            service,
            ServiceError(public_message="An unexpected server error occurred."),
        )

    @bp.get("/api/v1/health")
    def health():
        _begin("health")
        return _success("health", {"status": "ok", "llm_used": False})

    @bp.get("/api/v1/models/status")
    def models_status():
        _begin("status")
        if registry is not None:
            data = registry.status()
        else:
            data = {
                "image": image_service.status(),
                "sensor": sensor_service.status(),
                "paths_exposed": False,
            }
        data["knowledge"] = knowledge_service.status()
        return _success("status", data)

    @bp.post("/api/v1/image/analyze")
    def image_analyze():
        _begin("image")
        image_bytes, _sensor_payload, _query = _parse_model_request()
        if not image_bytes:
            raise ValidationError(
                "No image was uploaded.",
                public_message="Upload an image in multipart field 'image'.",
            )
        result = image_service.predict_bytes(image_bytes)
        return _success("image", result)

    @bp.post("/api/v1/sensor/analyze")
    def sensor_analyze():
        _begin("sensor")
        _image_bytes, sensor_payload, _query = _parse_model_request()
        result = sensor_service.analyze(sensor_payload)
        return _success("sensor", result)

    @bp.post("/api/v1/knowledge/query")
    def knowledge_query():
        _begin("knowledge")
        query = _parse_knowledge_request()
        if not query:
            raise ValidationError(
                "No query was provided.",
                public_message="Provide a food or adulteration question.",
            )
        result = knowledge_service.query(query)
        warnings = []
        if result.get("status") == "ambiguous":
            warnings.append("The question matched multiple topics; a clarification answer was returned.")
        elif result.get("status") == "no_match":
            warnings.append("No local knowledge topic matched the question.")
        return _success("knowledge", result, warnings=warnings)

    @bp.post("/api/v1/analyze")
    def analyze():
        _begin("router")
        image_bytes, sensor_payload, query = _parse_model_request()
        decision = route_request(
            query=query,
            has_image=image_bytes is not None,
            sensor_payload=sensor_payload,
        )
        routing = decision.to_dict()

        if decision.service == "clarification":
            data = {"routing": routing, **clarification_payload(decision)}
            return _success("router", data, warnings=decision.warnings)

        if decision.service == "knowledge":
            result = knowledge_service.query(query)
            return _success("knowledge", {"routing": routing, "knowledge": result})

        if decision.service == "image":
            image_result = image_service.predict_bytes(image_bytes)
            return _success(
                "image",
                {"routing": routing, "image": image_result},
                warnings=decision.warnings,
            )

        if decision.service == "sensor":
            sensor_result = sensor_service.analyze(sensor_payload)
            return _success(
                "sensor",
                {"routing": routing, "sensor": sensor_result},
                warnings=decision.warnings,
            )

        # Combined: run independently and never fabricate a fused result.
        image_result = None
        sensor_result = None
        failures: list[tuple[str, ServiceError]] = []

        try:
            image_result = image_service.predict_bytes(image_bytes)
        except ServiceError as exc:
            LOGGER.warning("Combined image analysis failed: %s", exc.internal_message)
            failures.append(("image", exc))

        try:
            sensor_result = sensor_service.analyze(sensor_payload)
        except ServiceError as exc:
            LOGGER.warning("Combined sensor analysis failed: %s", exc.internal_message)
            failures.append(("sensor", exc))

        if image_result is None and sensor_result is None:
            failed = ServiceError(
                "Both combined analyses failed.",
                public_message="Neither model completed the combined request.",
                details={"failed_services": [name for name, _ in failures]},
            )
            failed.http_status = 503
            failed.code = "combined_failed"
            raise failed

        if failures:
            failed_name, failed_error = failures[0]
            data = {
                "status": "partial",
                "routing": routing,
                "image": image_result,
                "sensor": sensor_result,
                "agreement": None,
                "combined_note": "Both models run independently; no fused score is produced.",
                "failed_service": failed_name,
                "limitations": _COMBINED_LIMITATIONS,
            }
            return _partial_response("combined", data, failed_error, warnings=decision.warnings)

        data = {
            "status": "completed",
            "routing": routing,
            "image": image_result,
            "sensor": sensor_result,
            "agreement": _agreement(image_result, sensor_result),
            "combined_note": "Both models run independently; no fused score is produced.",
            "limitations": _COMBINED_LIMITATIONS,
        }
        return _success("combined", data, warnings=decision.warnings)

    @bp.post("/api/v1/analyze/intelligent")
    def analyze_intelligent():
        _begin("intelligent")
        image_bytes, sensor_payload, query = _parse_model_request()
        session_id = _extract_session_id()
        result = intelligent_orchestrator.analyze(
            session_id=session_id,
            image_bytes=image_bytes,
            sensor_payload=sensor_payload,
            query=query,
        )
        warnings = list(result.pop("warnings", []))
        return _success("intelligent", result, warnings=warnings)

    @bp.route("/camera/status", methods=["GET", "POST"])
    def camera_status():
        _begin("camera")
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            camera_url = payload.get("camera_url", "")
        else:
            camera_url = request.args.get("camera_url") or request.form.get("camera_url") or ""
        status_data = check_esp32_cam_status(camera_url, opener=camera_opener)
        return _success("camera", status_data)

    @bp.post("/camera/capture")
    def camera_capture():
        _begin("camera")
        if request.is_json:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                raise ValidationError(
                    "JSON body must be an object.",
                    public_message="JSON body must be an object.",
                )
            camera_url = payload.get("camera_url", "")
            raw_session_id = payload.get("session_id")
        else:
            camera_url = request.form.get("camera_url") or request.args.get("camera_url") or ""
            raw_session_id = request.form.get("session_id") or request.args.get("session_id")

        session_id = validate_session_id(raw_session_id) if raw_session_id is not None else None
        image_bytes, image_format = fetch_esp32_cam_image(camera_url, opener=camera_opener)
        response = Response(image_bytes, status=200, mimetype=f"image/{image_format.lower()}")
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Request-ID"] = getattr(g, "request_id", _request_id())
        if session_id:
            response.headers["X-Sample-Session-ID"] = session_id
        return response

    @bp.post("/sensor/collect/average")
    def sensor_collect_average():
        _begin("sensor_collection")
        if not request.is_json:
            raise UnsupportedMediaTypeError(
                "Expected application/json for /sensor/collect/average.",
                public_message="Send sensor readings as application/json.",
            )
        payload = request.get_json(silent=True)
        result = validate_30s_collection_payload(payload)
        return _success("sensor_collection", result)

    app.register_blueprint(bp)
    return bp


def install_legacy_payload_handler(app: Flask) -> None:
    """Return a JSON 413 for oversized legacy uploads instead of an HTML error page."""

    @app.errorhandler(413)
    def _too_large(_exc):
        error = PayloadTooLargeError(
            "Request exceeds MAX_CONTENT_LENGTH.",
            public_message="The uploaded payload is too large.",
        )
        return _error_response("legacy", error)
