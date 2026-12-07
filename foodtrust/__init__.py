"""FoodTrust service package.

The package contains deterministic model services, a no-LLM router, and knowledge retrieval.
Model loading is explicit so unit tests never import heavyweight checkpoints by accident.
"""

__all__ = [
    "errors",
    "image_service",
    "sensor_service",
    "knowledge",
    "router",
    "registry",
    "api",
]
