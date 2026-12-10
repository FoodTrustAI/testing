"""RAG-powered intelligent analysis orchestrator for AI-FoodTrust.

This module implements an explicit, auditable orchestration workflow:
1. Validate session/sample ID and inspect available image/sensor modalities.
2. Retrieve relevant context from the local deterministic RAG knowledge base.
3. Produce a structured analysis plan grounded in available inputs and knowledge.
4. Validate the plan strictly against an allowlist of existing ML services.
5. Execute only the selected existing backend services (MobileNetV2, RandomForest,
   and decision-level RedChilliFusionService when both modalities are ready).
6. Combine retrieved knowledge and actual model results into a grounded explanation.

Important safety invariants:
- Retrieved documents or user text can never execute arbitrary code or unlock new tools.
- The orchestrator never fabricates predictions, probabilities, or sensor values.
- Existing models and fusion weights are reused without retraining or modification.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Mapping
import warnings

from .errors import InferenceError, ServiceError, ValidationError
from .fusion_service import (
    FUSION_LIMITATIONS,
    RED_CHILLI_CLASSES,
    RedChilliFusionService,
    extract_red_chilli_binary_image_probabilities,
    validate_and_normalize_binary_probs,
)
from .sensor_service import inspect_sensor_payload

LOGGER = logging.getLogger(__name__)

ALLOWED_ML_SERVICES = frozenset({"image", "sensor", "fusion"})
ALLOWED_STRATEGIES = frozenset({"combined_fusion", "image_only", "sensor_only"})

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


class RagUnavailableError(ServiceError):
    code = "rag_unavailable"
    http_status = 503
    default_public_message = "Knowledge retrieval is unavailable."


class InvalidOrchestrationError(ServiceError):
    code = "invalid_orchestration_decision"
    http_status = 500
    default_public_message = "Invalid orchestration decision."


def validate_session_id(session_id: Any) -> str:
    """Validate sample/session identifier before orchestrating inference."""
    text = str(session_id or "").strip()
    if not text:
        raise ValidationError(
            "Missing sample/session ID.",
            public_message="Provide a valid sample/session ID before running intelligent analysis.",
            details={"field": "session_id"},
        )
    if not _SESSION_ID_RE.match(text):
        raise ValidationError(
            f"Invalid session_id format: {text!r}",
            public_message=(
                "Invalid session ID format. Use 1-128 alphanumeric characters, '-', '_', '.', or ':'."
            ),
            details={"field": "session_id"},
        )
    return text


def _build_rag_query(
    *,
    has_image: bool,
    sensor_ready: bool,
    user_query: str = "",
) -> str:
    if has_image and sensor_ready:
        base = "combined image and sensor fusion red chilli"
    elif has_image:
        base = "image model classes mobilenet red chilli"
    else:
        base = "sensor model features randomforest temperature humidity gas light"

    cleaned_user_query = str(user_query or "").strip()
    if cleaned_user_query:
        return f"{base} {cleaned_user_query}"
    return base


def _retrieve_rag_context(
    knowledge_service: Any,
    *,
    has_image: bool,
    sensor_ready: bool,
    user_query: str = "",
) -> dict[str, Any]:
    """Query the local RAG retriever and fail safely if retrieval breaks."""
    query_text = _build_rag_query(
        has_image=has_image,
        sensor_ready=sensor_ready,
        user_query=user_query,
    )
    try:
        raw = knowledge_service.query(query_text)
    except ServiceError:
        raise
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("RAG retrieval raised an unexpected error")
        raise RagUnavailableError(
            f"RAG retrieval failed: {exc}",
            public_message="Knowledge retrieval failed; intelligent analysis cannot proceed.",
        ) from exc

    if not isinstance(raw, dict):
        raise RagUnavailableError(
            "RAG retrieval returned a non-dict response.",
            public_message="Knowledge retrieval returned an invalid response.",
        )

    if raw.get("load_error"):
        raise RagUnavailableError(
            f"RAG knowledge base unavailable: {raw.get('load_error')}",
            public_message="Knowledge base is unavailable; intelligent analysis cannot proceed.",
            details={"load_error": raw.get("load_error")},
        )

    matches = raw.get("matches") or []
    if not isinstance(matches, list):
        raise RagUnavailableError(
            "RAG matches payload is invalid.",
            public_message="Knowledge retrieval returned malformed matches.",
        )

    references: list[dict[str, Any]] = []
    limitations: list[str] = []
    for match in matches:
        if not isinstance(match, dict):
            continue
        references.append(
            {
                "id": str(match.get("id") or ""),
                "title": str(match.get("title") or ""),
                "type": str(match.get("type") or "curated"),
                "confidence": match.get("confidence"),
                "sources": list(match.get("sources") or []),
            }
        )
        for item in match.get("limitations") or []:
            text = str(item).strip()
            if text and text not in limitations:
                limitations.append(text)

    summary = str(raw.get("answer") or "").strip()
    if not summary and references:
        summary = f"Retrieved {len(references)} knowledge reference(s)."

    return {
        "status": str(raw.get("status") or "matched"),
        "query": query_text,
        "summary": summary,
        "references": references,
        "limitations": limitations,
        "retrieval": "deterministic_lexical_no_llm",
    }


def _default_plan_builder(
    *,
    has_image: bool,
    sensor_ready: bool,
    rag_context: dict[str, Any],
) -> dict[str, Any]:
    ref_titles = [ref["title"] for ref in rag_context.get("references", []) if ref.get("title")]
    ref_ids = [ref["id"] for ref in rag_context.get("references", []) if ref.get("id")]

    if has_image and sensor_ready:
        return {
            "strategy": "combined_fusion",
            "selected_services": ["image", "sensor", "fusion"],
            "rationale": (
                "Both a sample image and all four sensor features (temperature, humidity, gas, light) "
                "are ready; executing MobileNetV2 image inference, RandomForest sensor inference, and "
                "50:50 Red Chilli decision-level fusion."
            ),
            "knowledge_references": ref_ids,
            "knowledge_titles": ref_titles,
        }
    if has_image:
        return {
            "strategy": "image_only",
            "selected_services": ["image"],
            "rationale": (
                "A sample image is ready and complete sensor telemetry is absent; "
                "executing MobileNetV2 image inference only."
            ),
            "knowledge_references": ref_ids,
            "knowledge_titles": ref_titles,
        }
    if sensor_ready:
        return {
            "strategy": "sensor_only",
            "selected_services": ["sensor"],
            "rationale": (
                "All four sensor features (temperature, humidity, gas, light) are ready and no image "
                "was provided; executing RandomForest sensor inference only."
            ),
            "knowledge_references": ref_ids,
            "knowledge_titles": ref_titles,
        }
    raise ValidationError(
        "Neither image nor complete sensor input was provided.",
        public_message="Provide an image and/or all four sensor values before running intelligent analysis.",
    )


def validate_analysis_plan(
    plan: Any,
    *,
    has_image: bool,
    sensor_ready: bool,
) -> dict[str, Any]:
    """Validate planner output strictly against allowed strategies, allowlisted services, and inputs."""
    if not isinstance(plan, Mapping):
        raise InvalidOrchestrationError(
            "Orchestrator returned a non-mapping analysis plan.",
            public_message="Invalid orchestration decision.",
        )

    strategy = str(plan.get("strategy") or "").strip()
    if strategy not in ALLOWED_STRATEGIES:
        raise InvalidOrchestrationError(
            f"Unsupported orchestration strategy: {strategy!r}",
            public_message="Invalid orchestration strategy selected.",
            details={"strategy": strategy, "allowed_strategies": sorted(ALLOWED_STRATEGIES)},
        )

    raw_services = plan.get("selected_services")
    if not isinstance(raw_services, (list, tuple)) or not raw_services:
        raise InvalidOrchestrationError(
            "Orchestrator selected no ML services.",
            public_message="Invalid orchestration decision: no services selected.",
        )

    selected_services: list[str] = []
    for item in raw_services:
        svc = str(item or "").strip()
        if svc not in ALLOWED_ML_SERVICES:
            raise InvalidOrchestrationError(
                f"Orchestrator attempted to select unsupported service {svc!r}.",
                public_message="Orchestrator selected an unsupported ML service.",
                details={"service": svc, "allowed_services": sorted(ALLOWED_ML_SERVICES)},
            )
        if svc not in selected_services:
            selected_services.append(svc)

    if "image" in selected_services and not has_image:
        raise InvalidOrchestrationError(
            "Orchestrator selected 'image' service without an image input.",
            public_message="Invalid orchestration decision: image service requires an image.",
        )
    if "sensor" in selected_services and not sensor_ready:
        raise InvalidOrchestrationError(
            "Orchestrator selected 'sensor' service without complete sensor inputs.",
            public_message="Invalid orchestration decision: sensor service requires all four sensor values.",
        )
    if "fusion" in selected_services and not ("image" in selected_services and "sensor" in selected_services):
        raise InvalidOrchestrationError(
            "Orchestrator selected 'fusion' without both 'image' and 'sensor' services.",
            public_message="Invalid orchestration decision: fusion requires both image and sensor services.",
        )

    expected_by_strategy = {
        "combined_fusion": {"image", "sensor", "fusion"},
        "image_only": {"image"},
        "sensor_only": {"sensor"},
    }
    if set(selected_services) != expected_by_strategy[strategy]:
        raise InvalidOrchestrationError(
            f"Strategy {strategy!r} is inconsistent with selected services {selected_services}.",
            public_message="Invalid orchestration decision: strategy does not match selected services.",
        )

    return {
        "strategy": strategy,
        "selected_services": selected_services,
        "rationale": str(plan.get("rationale") or "").strip(),
        "knowledge_references": list(plan.get("knowledge_references") or []),
        "knowledge_titles": list(plan.get("knowledge_titles") or []),
        "allowlisted": True,
    }


def _build_grounded_explanation(
    *,
    session_id: str,
    plan: dict[str, Any],
    rag_context: dict[str, Any],
    final_result: dict[str, Any],
    image_result: dict[str, Any] | None,
    sensor_result: dict[str, Any] | None,
    fusion_result: dict[str, Any] | None,
    image_is_non_chilli = False
) -> str:
    parts = [
        f"Session {session_id}: RAG orchestrator selected strategy '{plan['strategy']}' "
        f"using services {', '.join(plan['selected_services'])}."
    ]
    if image_result is not None:
        parts.append(
            f"Image model (MobileNetV2) predicted {image_result['predicted_class']} "
            f"({image_result['confidence'] * 100:.2f}%)."
        )
    if sensor_result is not None:
        parts.append(
            f"Sensor model (RandomForest) predicted {sensor_result['predicted_class']} "
            f"({sensor_result['confidence'] * 100:.2f}%)."
        )
    if fusion_result is not None:
        fused = fusion_result["fused"]
        top_class = fused["predicted_class"]
        top_prob = fused["probabilities"][top_class]
        parts.append(
            f"Decision-level Red Chilli fusion (50:50 baseline) predicted {top_class} "
            f"({top_prob * 100:.2f}%)."
        )
    if rag_context.get("summary"):
        parts.append(f"Knowledge context: {rag_context['summary']}")
    parts.append(
        f"Final screening outcome: {final_result['predicted_class']} "
        "(statistical screening output only, not a laboratory confirmation)."
    )
    return " ".join(parts)


class IntelligentAnalysisOrchestrator:
    """RAG-guided orchestrator over existing image, sensor, knowledge, and fusion services."""

    def __init__(
        self,
        *,
        image_service: Any,
        sensor_service: Any,
        knowledge_service: Any,
        fusion_service: RedChilliFusionService | None = None,
        planner: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.image_service = image_service
        self.sensor_service = sensor_service
        self.knowledge_service = knowledge_service
        self.fusion_service = fusion_service or RedChilliFusionService(
            image_service=image_service,
            sensor_service=sensor_service,
        )
        self._planner = planner or _default_plan_builder

    def analyze(
        self,
        *,
        session_id: Any,
        image_bytes: bytes | None = None,
        sensor_payload: Any = None,
        query: str = "",
    ) -> dict[str, Any]:
        validated_session_id = validate_session_id(session_id)

        has_image = image_bytes is not None and len(image_bytes) > 0
        sensor_inspection = inspect_sensor_payload(sensor_payload)
        sensor_status = sensor_inspection["status"]
        sensor_ready = sensor_status == "complete"
        warnings: list[str] = []

        if not has_image and not sensor_ready:
            if sensor_status == "partial":
                missing = sensor_inspection["missing"]
                raise ValidationError(
                    f"No image provided and sensor input is incomplete (missing: {', '.join(missing)}).",
                    public_message=(
                        "Analysis rejected: no image was provided and sensor telemetry is incomplete "
                        f"(missing {', '.join(missing)})."
                    ),
                    details={
                        "missing_inputs": ["image"] + missing,
                        "sensor_status": sensor_status,
                    },
                )
            if sensor_status == "invalid":
                raise ValidationError(
                    f"No image provided and sensor input is invalid: {sensor_inspection['errors']}",
                    public_message=(
                        "Analysis rejected: no image was provided and sensor telemetry values are invalid."
                    ),
                    details={
                        "missing_inputs": ["image"],
                        "sensor_errors": sensor_inspection["errors"],
                        "sensor_status": sensor_status,
                    },
                )
            raise ValidationError(
                "Neither an image nor complete sensor values were provided.",
                public_message=(
                    "Analysis rejected: both image and sensor inputs are missing. "
                    "Provide an image and/or temperature, humidity, gas, and light."
                ),
                details={
                    "missing_inputs": ["image", "temperature", "humidity", "gas", "light"],
                    "sensor_status": sensor_status,
                },
            )

        if has_image and sensor_status == "partial":
            warnings.append(
                "Sensor telemetry is incomplete (missing: "
                + ", ".join(sensor_inspection["missing"])
                + "); falling back to image-only analysis."
            )
        elif has_image and sensor_status == "invalid":
            warnings.append(
                "Sensor telemetry is invalid ("
                + " ".join(sensor_inspection["errors"])
                + "); falling back to image-only analysis."
            )

        rag_context = _retrieve_rag_context(
            self.knowledge_service,
            has_image=has_image,
            sensor_ready=sensor_ready,
            user_query=query,
        )

        raw_plan = self._planner(
            has_image=has_image,
            sensor_ready=sensor_ready,
            rag_context=rag_context,
        )
        plan = validate_analysis_plan(
            raw_plan,
            has_image=has_image,
            sensor_ready=sensor_ready,
        )

        image_result: dict[str, Any] | None = None
        image_red_chilli_binary: dict[str, Any] | None = None
        sensor_result: dict[str, Any] | None = None
        fusion_result: dict[str, Any] | None = None

        if "image" in plan["selected_services"]:
            image_result = self.image_service.predict_bytes(image_bytes)

        predicted_image_class = (
            str(image_result.get("predicted_class", ""))
            if image_result is not None
            else ""
        )

        image_is_non_chilli = predicted_image_class.startswith("Turmeric_")

        if image_is_non_chilli:
            warnings.append(
                "Non-Red-Chilli sample detected by the 4-class image model. "
                "Red Chilli authenticity classification and fusion were blocked."
            )

        if "sensor" in plan["selected_services"]:
            sensor_result = self.sensor_service.analyze(sensor_payload)

        if "fusion" in plan["selected_services"] and not image_is_non_chilli:
            assert image_result is not None and sensor_result is not None
            try:
                image_red_chilli_binary = extract_red_chilli_binary_image_probabilities(
                    image_result.get("probabilities", {})
                )
                sensor_probs = validate_and_normalize_binary_probs(
                    sensor_result.get("probabilities", {}),
                    source="sensor",
                )
                sensor_binary = {
                    "predicted_class": sensor_result.get("predicted_class"),
                    "probabilities": sensor_probs,
                    "class_order": list(RED_CHILLI_CLASSES),
                }
                fusion_result = self.fusion_service.fuse_binary_results(
                    image_red_chilli_binary,
                    sensor_binary,
                )
            except ServiceError as exc:
                raise InferenceError(
                    f"Decision-level fusion failed: {exc.internal_message}",
                    public_message=f"Decision-level fusion failed: {exc.public_message}",
                    details={"stage": "fusion", "cause": exc.code},
                ) from exc
            except Exception as exc:  # noqa: BLE001
                raise InferenceError(
                    f"Decision-level fusion failed: {exc}",
                    public_message="Decision-level fusion failed unexpectedly.",
                    details={"stage": "fusion"},
                ) from exc

        # ---------------------------------------------------------
        # FINAL RESULT SELECTION
        # ---------------------------------------------------------

        if image_is_non_chilli:
            # The image model detected a non-Red-Chilli class.
            # Block Red Chilli authenticity verdict and fusion.

            assert image_result is not None
            final_result = {
                "predicted_class": "Not Red Chilli",
                "confidence": round(
                    float(image_result["confidence"]), 6
                ),
                "probabilities": {
                    k: round(float(v), 6)
                    for k, v in image_result["probabilities"].items()
                },
                "source_model": "image_identity_gate",
                "detected_class": image_result["predicted_class"],
            }

        elif fusion_result is not None:
            # Both image and sensor predictions are available.
            # Use decision-level fusion.

            fused = fusion_result["fused"]
            top_class = fused["predicted_class"]

            final_result = {
                "predicted_class": top_class,
                "confidence": round(
                    float(fused["probabilities"][top_class]), 6
                ),
                "probabilities": {
                    k: round(float(v), 6)
                    for k, v in fused["probabilities"].items()
                },
                "source_model": "decision_level_fusion",
            }

        elif image_result is not None:
            # Image-only analysis.

            final_result = {
                "predicted_class": image_result["predicted_class"],
                "confidence": image_result["confidence"],
                "probabilities": dict(image_result["probabilities"]),
                "source_model": "image",
            }

        elif sensor_result is not None:
            # Sensor-only screening.
            # Sensor data alone cannot confirm visual food identity.

            final_result = {
                "predicted_class": sensor_result["predicted_class"],
                "confidence": sensor_result["confidence"],
                "probabilities": dict(sensor_result["probabilities"]),
                "source_model": "sensor",
            }

            warnings.append(
                "Sensor-only screening: visual Red Chilli identity "
                "could not be independently verified."
            )

        else:
            raise InferenceError(
                "No ML execution result was produced.",
                public_message="Analysis produced no prediction.",
            )

        limitations: list[str] = []
        for source_list in (
            image_result.get("limitations", []) if image_result else [],
            sensor_result.get("limitations", []) if sensor_result else [],
            FUSION_LIMITATIONS if fusion_result else [],
            rag_context.get("limitations", []),
        ):
            for item in source_list:
                text = str(item).strip()
                if text and text not in limitations:
                    limitations.append(text)

        explanation = _build_grounded_explanation(
            session_id=validated_session_id,
            plan=plan,
            rag_context=rag_context,
            final_result=final_result,
            image_result=image_result,
            sensor_result=sensor_result,
            fusion_result=fusion_result,
        )

        return {
            "session_id": validated_session_id,
            "inputs": {
                "image_available": has_image,
                "sensor_available": sensor_ready,
                "sensor_status": sensor_status,
                "missing_sensor_fields": list(sensor_inspection["missing"]),
                "sensor_errors": list(sensor_inspection["errors"]),
            },
            "rag": rag_context,
            "plan": plan,
            "image": image_result,
            "image_red_chilli_binary": image_red_chilli_binary,
            "sensor": sensor_result,
            "fusion": fusion_result,
            "final_result": final_result,
            "explanation": explanation,
            "limitations": limitations,
            "warnings": warnings,
            "llm_used": False,
        }
