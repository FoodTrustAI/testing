import io
import json
import logging
import os
import time
from collections import OrderedDict

import joblib
import torch
from flask import Flask, jsonify, make_response, request
from PIL import Image
from torchvision import models

from foodtrust.api import install_legacy_payload_handler, register_api
from foodtrust.image_service import MAX_IMAGE_BYTES as SERVICE_MAX_IMAGE_BYTES
from foodtrust.knowledge import KnowledgeRetriever
from foodtrust.registry import ModelRegistry
from verdict_agent import (
    CANONICAL_CLASSES,
    FoodTrustVerdictAgent,
    PatternKnowledgeBase,
    Qwen35AgentClient,
    SensorDatasetStore,
    SpicePerceptionTools,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
LOGGER = logging.getLogger(__name__)

LEGACY_MAX_IMAGE_BYTES = max(16 * 1024 * 1024, SERVICE_MAX_IMAGE_BYTES)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, root_path=BASE_DIR, static_folder=os.path.join(BASE_DIR, "templates"))
AGENT_MEMORY_DIR = os.path.join(BASE_DIR, "agent_memory")
AGENT_SECRET_PATH = os.path.join(BASE_DIR, ".agent_secret.json")
PENDING_CASES_PATH = os.path.join(AGENT_MEMORY_DIR, "pending_cases.json")
MAIN_DEPLOYMENT_KNOWLEDGE_DIR = os.path.abspath(
    os.path.join(BASE_DIR, "..", "FoodTrust-deployed", "deployment_knowledge")
)

# ==========================================
# STAGE 1: THE GATEKEEPER AI (ImageNet)
# ==========================================
print("Loading Stage 1: Gatekeeper AI (ImageNet)...")
gatekeeper_weights = models.MobileNet_V2_Weights.DEFAULT
gatekeeper = models.mobilenet_v2(weights=gatekeeper_weights)
gatekeeper.eval()
gatekeeper_classes = gatekeeper_weights.meta["categories"]

# ==========================================
# STAGE 2: VISION, SENSOR & AGENT INITIALIZATION
# ==========================================
print("Loading Stage 2: Multimodal Vision, Sensor & Verdict Agent...")
model_registry = ModelRegistry(BASE_DIR)
model_registry.load_all()
vision_model = model_registry.image_service.model
sensor_model = model_registry.sensor_service.estimator
transform = model_registry.image_service.transform
if vision_model is None:
    print("[FoodTrust] Warning: FoodTrust image model unavailable. Legacy /predict will return 503.")
if sensor_model is None:
    print("[FoodTrust] Warning: FoodTrust sensor model unavailable. Sensor analysis will return 503.")

fusion_model = None
fusion_model_path = os.path.join(BASE_DIR, "model", "fusion_model.joblib")

if os.path.exists(fusion_model_path):
    try:
        fusion_model = joblib.load(fusion_model_path)
        print("[FoodTrust] Fusion model loaded.")
    except Exception as e:
        print(f"[FoodTrust] Warning: Could not load fusion_model.joblib: {e}")

if sensor_model is None and fusion_model is None:
    print("[FoodTrust] Sensor/Fusion models not found. Running in Vision + Agent mode.")

try:
    from esp32_reader import ESP32SensorReader
    esp32_sensor_reader = ESP32SensorReader()
    print("[FoodTrust] ESP32 Sensor Reader initialized.")
except Exception as e:
    esp32_sensor_reader = None
    print(f"[FoodTrust] Warning: Could not initialize ESP32SensorReader: {e}")

transform = model_registry.image_service.transform


def _load_agent_config():
    cfg = {
        "backend": os.environ.get("FOODTRUST_AGENT_BACKEND", "auto"),
        "model_id": os.environ.get("QWEN_MODEL", "Qwen/Qwen3.5-9B"),
        "endpoint_url": os.environ.get("QWEN_ENDPOINT", ""),
        "api_token": os.environ.get("HF_TOKEN", "") or os.environ.get("HUGGINGFACE_HUB_TOKEN", ""),
    }
    if os.path.exists(AGENT_SECRET_PATH):
        try:
            with open(AGENT_SECRET_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for k in ("backend", "model_id", "endpoint_url", "api_token"):
                if saved.get(k):
                    cfg[k] = saved[k]
        except Exception:
            pass
    return cfg


def _build_verdict_agent():
    cfg = _load_agent_config()
    tools = SpicePerceptionTools(
        gatekeeper_model=gatekeeper,
        gatekeeper_classes=gatekeeper_classes,
        vision_model=vision_model,
        transform=transform,
        sensor_model=sensor_model,
        fusion_model=fusion_model,
    )
    kb = PatternKnowledgeBase(storage_dir=AGENT_MEMORY_DIR, read_only=False)
    qwen_client = Qwen35AgentClient(
        backend=cfg["backend"],
        model_id=cfg["model_id"],
        endpoint_url=cfg["endpoint_url"],
        api_token=cfg["api_token"],
    )
    return FoodTrustVerdictAgent(tools=tools, knowledge_base=kb, qwen_client=qwen_client, mode="testing")


verdict_agent = _build_verdict_agent()
sensor_dataset = SensorDatasetStore(os.path.join(BASE_DIR, "acquired_sensor_datasets"))
knowledge_retriever = KnowledgeRetriever(
    knowledge_path=os.path.join(BASE_DIR, "knowledge", "food_knowledge.json"),
    learned_knowledge_path=os.path.join(AGENT_MEMORY_DIR, "learned_knowledge.json"),
)

app.config["MAX_CONTENT_LENGTH"] = LEGACY_MAX_IMAGE_BYTES
register_api(
    app,
    image_service=model_registry.image_service,
    sensor_service=model_registry.sensor_service,
    knowledge_service=knowledge_retriever,
    registry=model_registry,
)
install_legacy_payload_handler(app)


def _load_pending_cases():
    if os.path.exists(PENDING_CASES_PATH):
        try:
            with open(PENDING_CASES_PATH, "r", encoding="utf-8") as f:
                return OrderedDict(json.load(f))
        except Exception:
            pass
    return OrderedDict()


def _save_pending_cases(cache):
    os.makedirs(AGENT_MEMORY_DIR, exist_ok=True)
    while len(cache) > 60:
        cache.popitem(last=False)
    with open(PENDING_CASES_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


PENDING_CASES = _load_pending_cases()


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/sensor/live", methods=["GET"])
def get_sensor_live():
    """Returns real-time telemetry from connected ESP32, or disconnected status (no simulation)."""
    if esp32_sensor_reader:
        return jsonify(esp32_sensor_reader.read_telemetry())
    return jsonify({
        "temp": None,
        "hum": None,
        "gas": None,
        "light": None,
        "source": "Disconnected",
        "port": None,
        "is_hardware_connected": False,
        "message": "ESP32 Reader not initialized",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/sensor/release", methods=["POST"])
def release_sensor_port():
    """Closes open serial connection so Web Serial or Arduino Serial Monitor can use the COM port."""
    if esp32_sensor_reader:
        esp32_sensor_reader.close()
    return jsonify({"released": True})


@app.route("/sensor/dataset", methods=["GET", "DELETE"])
def api_sensor_dataset():
    if request.method == "DELETE":
        return jsonify(sensor_dataset.clear())
    return jsonify(sensor_dataset.summary())


@app.route("/sensor/dataset/add", methods=["POST"])
def api_sensor_dataset_add():
    data = request.get_json(silent=True) or {}
    items = data.get("rows")
    if not isinstance(items, list) or not items:
        has_single = "temperature" in data and "gas" in data
        has_readings = isinstance(data.get("readings"), list) and len(data.get("readings")) > 0
        if has_single or has_readings:
            items = [data]
        else:
            return jsonify({"error": "Provide sensor readings (temperature, humidity, gas, light) or readings[] array."}), 400
    try:
        return jsonify(sensor_dataset.append_rows(items))
    except (ValueError, TypeError, KeyError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/sensor/dataset/undo", methods=["POST"])
def api_sensor_dataset_undo():
    return jsonify(sensor_dataset.undo_last())


@app.route("/sensor/dataset/download", methods=["GET"])
def api_sensor_dataset_download():
    sensor_dataset._ensure_csv()
    with open(sensor_dataset.csv_path, "r", encoding="utf-8") as f:
        csv_body = f.read()
    resp = make_response(csv_body)
    resp.headers["Content-Type"] = "text/csv; charset=utf-8"
    resp.headers["Content-Disposition"] = 'attachment; filename="sensor_data.csv"'
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/predict", methods=["POST"])
def predict():
    """Runs perception tools -> agent calculation -> returns candidate verdict for human review."""
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    if vision_model is None:
        return jsonify({"error": "Image model is unavailable. Check /api/v1/models/status."}), 503

    file = request.files["image"]
    image_name = file.filename or "uploaded_sample.jpg"

    telemetry = None
    raw_sensor_fields = {
        field: (request.form.get(field) or "").strip()
        for field in ("temp", "hum", "gas", "light")
    }
    if any(raw_sensor_fields.values()):
        if not all(raw_sensor_fields.values()):
            return jsonify({
                "error": "Provide temp, hum, gas and light together, or omit all sensor fields."
            }), 400
        try:
            telemetry = {
                "temp": float(raw_sensor_fields["temp"]),
                "hum": float(raw_sensor_fields["hum"]),
                "gas": float(raw_sensor_fields["gas"]),
                "light": float(raw_sensor_fields["light"]),
            }
        except ValueError:
            return jsonify({"error": "Sensor values must be numeric."}), 400

    image_bytes = file.stream.read(LEGACY_MAX_IMAGE_BYTES + 1)
    if len(image_bytes) > LEGACY_MAX_IMAGE_BYTES:
        return jsonify({"error": "Uploaded image is too large."}), 413
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return jsonify({"error": "Uploaded file is not a readable image."}), 400

    try:
        result = verdict_agent.run_verdict(img, telemetry=telemetry)

        PENDING_CASES[result["case_id"]] = {
            "evidence": result["model_evidence"],
            "agent_verdict": result["class"],
            "image_name": image_name,
        }
        _save_pending_cases(PENDING_CASES)
        return jsonify(result)
    except Exception:
        app.logger.exception("Legacy /predict failed")
        return jsonify({"error": "Prediction failed. Check server logs for details."}), 500


@app.route("/review", methods=["POST"])
def submit_human_review():
    """Human Review Gate on Testing side: confirms or corrects agent verdict and teaches new patterns."""
    payload = request.get_json(silent=True) or {}
    case_id = (payload.get("case_id") or "").strip()
    human_verdict = (payload.get("human_verdict") or "").strip()
    human_note = payload.get("human_note") or ""

    if not case_id:
        return jsonify({"error": "Missing case_id"}), 400
    if human_verdict not in CANONICAL_CLASSES:
        return jsonify({"error": f"human_verdict must be one of {CANONICAL_CLASSES}"}), 400

    case_record = PENDING_CASES.get(case_id)
    if not case_record:
        return jsonify({"error": f"Case {case_id} not found in pending testing cases"}), 404

    review_outcome = verdict_agent.kb.record_human_review(
        case_id=case_id,
        evidence=case_record["evidence"],
        agent_verdict=case_record["agent_verdict"],
        human_verdict=human_verdict,
        human_note=human_note,
        image_name=case_record.get("image_name", "sample.jpg"),
    )

    PENDING_CASES.pop(case_id, None)
    _save_pending_cases(PENDING_CASES)
    return jsonify(review_outcome)


@app.route("/agent/knowledge", methods=["GET"])
def get_agent_knowledge():
    """Returns testing review stats, learned patterns, calibrated thresholds, and sync status."""
    verdict_agent.kb.reload()
    k = verdict_agent.kb.knowledge

    dep_manifest = None
    manifest_file = os.path.join(MAIN_DEPLOYMENT_KNOWLEDGE_DIR, "deployment_manifest.json")
    if os.path.exists(manifest_file):
        try:
            with open(manifest_file, "r", encoding="utf-8") as mf:
                dep_manifest = json.load(mf)
            if isinstance(dep_manifest, dict):
                dep_manifest = {k: v for k, v in dep_manifest.items() if k != "source_testing_dir"}
        except Exception:
            dep_manifest = None

    testing_reviews = k["stats"].get("total_reviews", 0)
    dep_reviews = dep_manifest.get("total_reviews", 0) if dep_manifest else 0

    return jsonify({
        "stats": k["stats"],
        "thresholds": k["thresholds"],
        "safe_gk_exceptions": k.get("safe_gk_exceptions", []),
        "learned_patterns": list(reversed(k.get("learned_patterns", []))),
        "recent_reviews": list(reversed(k.get("verified_cases", [])[-10:])),
        "deployment_sync": {
            "deployment_dir": os.path.basename(MAIN_DEPLOYMENT_KNOWLEDGE_DIR),
            "published_manifest": dep_manifest,
            "has_unpublished_changes": testing_reviews > dep_reviews or (
                dep_manifest is not None and len(k.get("learned_patterns", [])) != dep_manifest.get("learned_patterns_count", 0)
            ),
        },
    })


@app.route("/agent/patterns/<pattern_id>", methods=["DELETE"])
def delete_learned_pattern(pattern_id):
    """Deletes a mistaken test review pattern during QA testing."""
    deleted = verdict_agent.kb.delete_pattern(pattern_id)
    if not deleted:
        return jsonify({"error": f"Pattern {pattern_id} not found"}), 404
    return jsonify({"status": "DELETED", "pattern_id": pattern_id})


@app.route("/deploy/sync", methods=["POST"])
def sync_to_main_deployment():
    """Publishes human-verified learned patterns from Testing to Main Deployment."""
    manifest = verdict_agent.kb.publish_to_deployment(MAIN_DEPLOYMENT_KNOWLEDGE_DIR)
    return jsonify({
        "status": "PUBLISHED_TO_MAIN_DEPLOYMENT",
        "manifest": manifest,
    })


@app.route("/agent/config", methods=["GET", "POST"])
def manage_agent_config():
    """Inspects or updates Qwen/Qwen3.5-9B agent backend configuration safely."""
    global verdict_agent

    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        current = _load_agent_config()
        new_cfg = {
            "backend": data.get("backend", current["backend"]),
            "model_id": (data.get("model_id") or current["model_id"]).strip(),
            "endpoint_url": (data.get("endpoint_url") if "endpoint_url" in data else current["endpoint_url"] or "").strip(),
            "api_token": (data.get("api_token") if "api_token" in data else current["api_token"] or "").strip(),
        }
        with open(AGENT_SECRET_PATH, "w", encoding="utf-8") as f:
            json.dump(new_cfg, f, indent=2)
        verdict_agent = _build_verdict_agent()

    cfg = _load_agent_config()
    url, model_name, token, resolved_mode = verdict_agent.qwen.resolved_target()
    token_str = token or ""
    masked = f"{token_str[:6]}...{token_str[-4:]}" if len(token_str) > 10 else ("***" if token_str else "")
    return jsonify({
        "backend": cfg["backend"],
        "model_id": cfg["model_id"],
        "endpoint_url": cfg["endpoint_url"],
        "has_token": bool(token),
        "masked_token": masked,
        "resolved_mode": resolved_mode,
        "active_endpoint": url,
        "hardware_reality": {
            "cuda_available": torch.cuda.is_available(),
            "note": "No NVIDIA CUDA GPU detected on this host; local fallback uses fast Neuro-Symbolic Reasoner unless HF_TOKEN or Ollama/vLLM endpoint is configured.",
        },
    })


if __name__ == "__main__":
    print("\n[FoodTrust Testing Server] Running with Agentic Verdict & Human Review Learning Gate on port 5000.")
    app.run(host="0.0.0.0", port=5000, debug=True)
