"""Shared service exceptions for the FoodTrust backend.

Public messages are safe to return to API clients. Internal messages are for logs only.
"""

from __future__ import annotations


class ServiceError(Exception):
    """Base class for expected service failures."""

    code = "service_error"
    http_status = 500
    default_public_message = "The service could not complete the request."

    def __init__(
        self,
        internal_message: str | None = None,
        *,
        public_message: str | None = None,
        details: dict | None = None,
    ) -> None:
        self.public_message = public_message or self.default_public_message
        self.details = details or {}
        self.internal_message = internal_message or self.public_message
        super().__init__(self.internal_message)

    def to_public_dict(self) -> dict:
        payload = {"code": self.code, "message": self.public_message}
        if self.details:
            payload["details"] = self.details
        return payload


class ValidationError(ServiceError):
    code = "validation_error"
    http_status = 400
    default_public_message = "The request is invalid."


class UnsupportedMediaTypeError(ServiceError):
    code = "unsupported_media_type"
    http_status = 415
    default_public_message = "Unsupported content type."


class PayloadTooLargeError(ServiceError):
    code = "payload_too_large"
    http_status = 413
    default_public_message = "The uploaded payload is too large."


class ModelUnavailableError(ServiceError):
    code = "model_unavailable"
    http_status = 503
    default_public_message = "The requested model is unavailable."


class InferenceError(ServiceError):
    code = "inference_error"
    http_status = 500
    default_public_message = "Model inference failed."
