"""Hardware integration helpers for ESP32-CAM image capture and 30s sensor averaging.

All communication checks real HTTP/Serial responses and never fabricates images
or hardware sensor readings when devices are disconnected or unreachable.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Mapping, Sequence

from .errors import ServiceError, ValidationError
from .image_service import ImageAnalysisService
from .orchestrator import validate_session_id
from .sensor_service import SENSOR_FEATURE_ORDER, normalize_sensor_payload

DEFAULT_MIN_COLLECTION_SECONDS = 30.0
DEFAULT_CAM_BOARD = "AI-Thinker ESP32-CAM"
CAM_STATUS_TEXT = "AI-FoodTrust Camera is running"


class HardwareUnavailableError(ServiceError):
    code = "hardware_unavailable"
    http_status = 502
    default_public_message = "Hardware device is unreachable or disconnected."


class HardwareTimeoutError(ServiceError):
    code = "hardware_timeout"
    http_status = 504
    default_public_message = "Hardware device timed out."


def normalize_camera_url(raw_url: Any, *, default_path: str = "/capture") -> str:
    """Normalize an IP or URL into a validated http(s) ESP32-CAM endpoint URL."""
    text = str(raw_url or "").strip()
    if not text:
        raise ValidationError(
            "Missing ESP32-CAM IP or URL.",
            public_message="Enter the ESP32-CAM IP address or capture URL first.",
            details={"field": "camera_url"},
        )

    if "://" not in text:
        text = "http://" + text

    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValidationError(
            f"Invalid ESP32-CAM URL: {raw_url!r}",
            public_message="ESP32-CAM URL must be a valid IP or http(s) URL.",
            details={"field": "camera_url"},
        )

    path = parsed.path
    if not path or path == "/":
        path = default_path
    elif default_path == "/status" and path.endswith("/capture"):
        path = path[: -len("/capture")] + "/status"

    rebuilt = urllib.parse.urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))
    return rebuilt


def _normalise_status_text(text: str) -> str:
    """Collapse whitespace and case so the firmware heartbeat is compared exactly."""
    return " ".join(text.split()).rstrip(" .!").casefold()


def check_esp32_cam_status(
    camera_url: Any,
    *,
    timeout: float = 3.0,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Query ESP32-CAM /status and only report connected for a recognised response.

    Two response formats are accepted:

    * The deployed firmware's plain-text heartbeat: ``AI-FoodTrust Camera is running``.
    * JSON from the repository firmware: ``{"ready": true, "board": "...", "ip": "..."}``.

    Any other payload is rejected. HTTP status and timeout checks are unchanged.
    """
    status_url = normalize_camera_url(camera_url, default_path="/status")
    open_fn = opener or urllib.request.urlopen
    req = urllib.request.Request(status_url, method="GET")
    try:
        with open_fn(req, timeout=timeout) as resp:
            http_status = getattr(resp, "status", 200)
            body_bytes = resp.read()
    except TimeoutError as exc:
        raise HardwareTimeoutError(
            f"ESP32-CAM status check timed out ({status_url}): {exc}",
            public_message="ESP32-CAM status check timed out.",
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            raise HardwareTimeoutError(
                f"ESP32-CAM status check timed out ({status_url}): {exc}",
                public_message="ESP32-CAM status check timed out.",
            ) from exc
        raise HardwareUnavailableError(
            f"ESP32-CAM unreachable ({status_url}): {exc}",
            public_message="Could not reach ESP32-CAM. Verify Wi-Fi connection and IP address.",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise HardwareUnavailableError(
            f"ESP32-CAM status failed ({status_url}): {exc}",
            public_message="ESP32-CAM communication failed.",
        ) from exc

    if http_status != 200:
        raise HardwareUnavailableError(
            f"ESP32-CAM returned HTTP {http_status} from /status.",
            public_message=f"ESP32-CAM reported HTTP {http_status} (not ready).",
        )

    try:
        status_text = body_bytes.decode("utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise HardwareUnavailableError(
            f"ESP32-CAM /status returned undecodable bytes: {exc}",
            public_message="ESP32-CAM returned an invalid status payload.",
        ) from exc

    if not status_text:
        raise HardwareUnavailableError(
            f"ESP32-CAM /status returned an empty body ({status_url}).",
            public_message="ESP32-CAM returned an invalid status payload.",
        )

    host = urllib.parse.urlparse(status_url).hostname or ""

    # The deployed firmware responds with a plain-text heartbeat rather than JSON.
    if _normalise_status_text(status_text) == _normalise_status_text(CAM_STATUS_TEXT):
        return {
            "connected": True,
            "ready": True,
            "board": DEFAULT_CAM_BOARD,
            "ip": host,
            "status_url": status_url,
        }

    try:
        payload = json.loads(status_text)
    except json.JSONDecodeError as exc:
        raise HardwareUnavailableError(
            f"ESP32-CAM /status returned an unrecognised payload ({status_url}): "
            f"{status_text[:120]!r}",
            public_message="ESP32-CAM returned an invalid status payload.",
        ) from exc

    if not isinstance(payload, dict):
        raise HardwareUnavailableError(
            f"ESP32-CAM /status returned unexpected JSON ({status_url}): {payload!r}",
            public_message="ESP32-CAM returned an invalid status payload.",
        )

    if not payload.get("ready"):
        raise HardwareUnavailableError(
            f"ESP32-CAM reported not ready: {payload!r}",
            public_message="ESP32-CAM camera sensor is not initialized.",
        )

    return {
        "connected": True,
        "ready": True,
        "board": str(payload.get("board") or DEFAULT_CAM_BOARD),
        "ip": str(payload.get("ip") or host),
        "status_url": status_url,
    }


def fetch_esp32_cam_image(
    camera_url: Any,
    *,
    timeout: float = 6.0,
    opener: Callable[..., Any] | None = None,
) -> tuple[bytes, str]:
    """Fetch and validate one real JPEG/PNG/WEBP frame from the ESP32-CAM HTTP endpoint."""
    capture_url = normalize_camera_url(camera_url, default_path="/capture")
    open_fn = opener or urllib.request.urlopen
    req = urllib.request.Request(capture_url, method="GET")
    try:
        with open_fn(req, timeout=timeout) as resp:
            http_status = getattr(resp, "status", 200)
            image_bytes = resp.read()
    except TimeoutError as exc:
        raise HardwareTimeoutError(
            f"ESP32-CAM capture timed out ({capture_url}): {exc}",
            public_message="ESP32-CAM image capture timed out.",
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            raise HardwareTimeoutError(
                f"ESP32-CAM capture timed out ({capture_url}): {exc}",
                public_message="ESP32-CAM image capture timed out.",
            ) from exc
        raise HardwareUnavailableError(
            f"ESP32-CAM unreachable ({capture_url}): {exc}",
            public_message="Could not reach ESP32-CAM. Verify Wi-Fi connection and IP address.",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise HardwareUnavailableError(
            f"ESP32-CAM capture failed ({capture_url}): {exc}",
            public_message="ESP32-CAM image capture failed.",
        ) from exc

    if http_status != 200 or not image_bytes:
        raise HardwareUnavailableError(
            f"ESP32-CAM returned HTTP {http_status} with {len(image_bytes or b'')} bytes.",
            public_message=f"ESP32-CAM failed to return an image frame (HTTP {http_status}).",
        )

    # Reuse existing image validation (rejects empty/corrupt/non-image payloads)
    _decoded, image_format = ImageAnalysisService._decode_image(image_bytes)
    return image_bytes, image_format


def compute_sensor_averages(readings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate readings and compute independent arithmetic averages for all 4 sensors."""
    if not isinstance(readings, Sequence) or isinstance(readings, (str, bytes)) or len(readings) == 0:
        raise ValidationError(
            "No valid sensor readings were provided for averaging.",
            public_message="At least one valid sensor reading is required to compute averages.",
        )

    totals = {field: 0.0 for field in SENSOR_FEATURE_ORDER}
    for idx, raw_reading in enumerate(readings, start=1):
        try:
            normalized = normalize_sensor_payload(raw_reading)
        except ValidationError as exc:
            raise ValidationError(
                f"Sensor reading #{idx} is invalid: {exc.internal_message}",
                public_message=f"Sensor reading #{idx} is invalid or incomplete: {exc.public_message}",
                details={"reading_index": idx, **exc.details},
            ) from exc

        if not (0.0 <= normalized["humidity"] <= 100.0):
            raise ValidationError(
                f"Sensor reading #{idx} humidity out of range [0, 100]: {normalized['humidity']}",
                public_message=f"Sensor reading #{idx} has out-of-range humidity (must be 0-100%).",
                details={"reading_index": idx, "field": "humidity"},
            )
        if normalized["gas"] < 0.0:
            raise ValidationError(
                f"Sensor reading #{idx} gas cannot be negative: {normalized['gas']}",
                public_message=f"Sensor reading #{idx} has negative gas value.",
                details={"reading_index": idx, "field": "gas"},
            )
        if normalized["light"] < 0.0:
            raise ValidationError(
                f"Sensor reading #{idx} light cannot be negative: {normalized['light']}",
                public_message=f"Sensor reading #{idx} has negative light value.",
                details={"reading_index": idx, "field": "light"},
            )

        for field in SENSOR_FEATURE_ORDER:
            totals[field] += normalized[field]

    count = len(readings)
    averages = {
        field: round(totals[field] / count, 2)
        for field in SENSOR_FEATURE_ORDER
    }
    return {
        **averages,
        "sample_count": count,
        "feature_order": list(SENSOR_FEATURE_ORDER),
    }


def validate_30s_collection_payload(
    payload: Any,
    *,
    min_duration_seconds: float = DEFAULT_MIN_COLLECTION_SECONDS,
) -> dict[str, Any]:
    """Validate a completed 30-second collection submission and return averaged values."""
    if not isinstance(payload, Mapping):
        raise ValidationError(
            "Collection payload must be a JSON object.",
            public_message="Sensor collection payload must be a JSON object.",
        )

    session_id = validate_session_id(payload.get("session_id"))

    raw_elapsed = payload.get("elapsed_seconds")
    if isinstance(raw_elapsed, bool):
        raise ValidationError(
            "elapsed_seconds must be numeric.",
            public_message="Collection duration must be numeric.",
        )
    try:
        elapsed = float(raw_elapsed)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"Invalid elapsed_seconds: {raw_elapsed!r}",
            public_message="Provide a valid elapsed collection duration in seconds.",
        ) from exc

    if not math.isfinite(elapsed) or elapsed < min_duration_seconds:
        raise ValidationError(
            f"30-second collection incomplete: elapsed_seconds={elapsed}, required>={min_duration_seconds}",
            public_message=(
                f"30-second sensor collection is not complete yet ({elapsed:.1f}s / {min_duration_seconds:.0f}s)."
            ),
            details={"elapsed_seconds": elapsed, "required_seconds": min_duration_seconds},
        )

    averages = compute_sensor_averages(payload.get("readings"))
    return {
        "session_id": session_id,
        "elapsed_seconds": round(elapsed, 2),
        **averages,
    }


def collect_30s_from_reader(
    reader: Any,
    *,
    duration_seconds: float = DEFAULT_MIN_COLLECTION_SECONDS,
    interval_seconds: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Continuously sample from a connected ESP32SensorReader for duration_seconds and average."""
    start = clock()
    collected: list[dict[str, float]] = []

    while True:
        pkt = reader.read_telemetry()
        if not isinstance(pkt, Mapping) or not pkt.get("is_hardware_connected"):
            raise HardwareUnavailableError(
                "ESP32 disconnected during 30-second collection.",
                public_message="ESP32 sensor controller disconnected during 30-second collection.",
            )

        if all(pkt.get(k) is not None for k in ("temp", "hum", "gas", "light")):
            collected.append(
                {
                    "temperature": pkt["temp"],
                    "humidity": pkt["hum"],
                    "gas": pkt["gas"],
                    "light": pkt["light"],
                }
            )

        elapsed = clock() - start
        if elapsed >= duration_seconds:
            break
        remaining = duration_seconds - elapsed
        sleeper(min(interval_seconds, remaining))

    if not collected:
        raise HardwareUnavailableError(
            "No valid sensor packets received during 30-second window.",
            public_message="ESP32 connected, but no complete sensor packets were received in 30 seconds.",
        )

    averages = compute_sensor_averages(collected)
    return {
        "elapsed_seconds": round(clock() - start, 2),
        **averages,
    }
