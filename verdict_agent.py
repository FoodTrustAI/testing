import base64
import csv
import hashlib
import io
import json
import math
import os
import shutil
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

import numpy as np
import torch
from PIL import Image

CANONICAL_CLASSES = [
    "Authentic Red Chilli",
    "Adulterated Red Chilli",
    "Not Red Chilli",
    "Undefined Object (Not Red Chilli)",
]

SAFE_POWDER_CONTEXT_WORDS = (
    "powder", "sand", "soil", "earth", "plate", "bowl", "cup", "dish",
    "tray", "pot", "grocery", "menu", "salt", "dough", "volcano",
    "packet", "spice", "mortar", "cauldron", "bucket", "tub",
    "wool", "velvet", "dishrag", "sponge", "fleece", "envelope", "texture",
)

DEFAULT_THRESHOLDS = {
    "rg_authentic_min": 2.70,
    "gk_reject_min": 0.40,
    "non_chilli_rg_min": 1.45,
    "min_red_channel": 75.0,
    "min_rb_diff": 40.0,
}

# Normalization divisors for fixed-scale Case-Based Reasoning (k-NN matching)
FEATURE_NORM_SCALES = {
    "rg_ratio": 4.0,
    "rb_diff": 255.0,
    "chroma": 255.0,
    "saturation": 255.0,
    "lap_var": 2000.0,
    "p_chilli_auth": 1.0,
    "p_chilli_adul": 1.0,
    "brightness": 255.0,
}

FEATURE_WEIGHTS = {
    "rg_ratio": 2.2,
    "rb_diff": 1.4,
    "chroma": 1.4,
    "saturation": 1.0,
    "lap_var": 0.8,
    "p_chilli_auth": 0.9,
    "p_chilli_adul": 0.9,
    "brightness": 0.7,
}


def utc_now_iso():
    """Returns current UTC timestamp formatted cleanly in ISO-8601."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_food_or_powder_context(category_name, learned_exceptions=None):
    """Checks whether an ImageNet label fits spice/container/macro powder textures."""
    lowered = category_name.lower()
    if any(word in lowered for word in SAFE_POWDER_CONTEXT_WORDS):
        return True
    if learned_exceptions:
        return any(exc.lower() == lowered for exc in learned_exceptions)
    return False


def compute_entropy_and_margin(prob_dict):
    """Computes normalized Shannon entropy [0..1] and top-2 probability margin."""
    values = list(prob_dict.values())
    num_classes = len(values)
    if num_classes <= 1:
        return 0.0, 1.0

    raw_entropy = -sum(p * math.log(p + 1e-12) for p in values)
    normalized_entropy = float(raw_entropy / math.log(num_classes))
    sorted_vals = sorted(values, reverse=True)
    margin = float(sorted_vals[0] - sorted_vals[1])
    return round(normalized_entropy, 4), round(margin, 4)


def _clamp(value, low, high):
    return max(low, min(high, value))


def _image_to_base64_jpeg(img, max_dim=448):
    """Encodes a PIL image as a compact base64 JPEG string for multimodal LLM calls."""
    copy_img = img.copy()
    copy_img.thumbnail((max_dim, max_dim))
    buf = io.BytesIO()
    copy_img.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_payload(raw_text):
    """Strips optional Qwen <think> blocks / markdown fences and parses JSON cleanly."""
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    if "```" in text:
        for chunk in text.split("```"):
            candidate = chunk.strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("{") and candidate.endswith("}"):
                return json.loads(candidate)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("No valid JSON object found in agent response.")


class SpicePerceptionTools:
    """
    Model & Optical Tool Suite that the FoodTrust Agent queries for evidence.
    Never makes final decisions alone — strictly reports calibrated measurements.
    """

    def __init__(
        self,
        gatekeeper_model,
        gatekeeper_classes,
        vision_model,
        transform,
        sensor_model=None,
        fusion_model=None,
    ):
        self.gatekeeper = gatekeeper_model
        self.gatekeeper_classes = gatekeeper_classes
        self.vision_model = vision_model
        self.transform = transform
        self.sensor_model = sensor_model
        self.fusion_model = fusion_model

    def ask_gatekeeper_model(self, input_tensor, learned_exceptions=None):
        """Queries Stage 1 ImageNet Gatekeeper for non-food context anomalies."""
        with torch.no_grad():
            gk_out = self.gatekeeper(input_tensor)
            gk_probs = torch.nn.functional.softmax(gk_out[0], dim=0)
            gk_top_prob, gk_top_idx = torch.max(gk_probs, 0)
            pred = self.gatekeeper_classes[gk_top_idx.item()]
            conf = float(gk_top_prob.item())

        return {
            "top_category": pred,
            "clean_label": pred.replace("_", " ").title(),
            "confidence": round(conf, 4),
            "is_powder_context": is_food_or_powder_context(pred, learned_exceptions),
        }

    def ask_vision_cnn_model(self, input_tensor):
        """Queries fine-tuned MobileNetV2 (FoodTrust-model.pth) for 4-class probabilities."""
        if self.vision_model is None:
            raise RuntimeError("Image model is not loaded; refusing to fabricate probabilities.")

        with torch.no_grad():
            outputs = self.vision_model(input_tensor)
            v_probs = torch.nn.functional.softmax(outputs[0], dim=0)

        p_chilli_adul = float(v_probs[0].item())
        p_chilli_auth = float(v_probs[1].item())
        p_turmeric_adul = float(v_probs[2].item())
        p_turmeric_auth = float(v_probs[3].item())

        prob_dict = {
            "Red_Chilli_Adulterated": p_chilli_adul,
            "Red_Chilli_Authentic": p_chilli_auth,
            "Turmeric_Adulterated": p_turmeric_adul,
            "Turmeric_Authentic": p_turmeric_auth,
        }
        entropy, margin = compute_entropy_and_margin(prob_dict)
        chilli_sum = p_chilli_auth + p_chilli_adul

        return {
            "available": True,
            "p_chilli_adul": round(p_chilli_adul, 4),
            "p_chilli_auth": round(p_chilli_auth, 4),
            "p_turmeric_adul": round(p_turmeric_adul, 4),
            "p_turmeric_auth": round(p_turmeric_auth, 4),
            "prob_chilli": round(p_chilli_adul + p_chilli_auth, 4),
            "prob_turmeric": round(p_turmeric_adul + p_turmeric_auth, 4),
            "norm_chilli_auth": round(p_chilli_auth / chilli_sum, 4) if chilli_sum > 0 else 0.5,
            "norm_chilli_adul": round(p_chilli_adul / chilli_sum, 4) if chilli_sum > 0 else 0.5,
            "normalized_entropy": entropy,
            "confidence_margin": margin,
            "raw_v_probs": [p_chilli_adul, p_chilli_auth, p_turmeric_adul, p_turmeric_auth],
        }

    def ask_optical_analyzer(self, img):
        """Extracts light-invariant capsaicin chrominance and surface grain variance."""
        arr = np.array(img, dtype=np.float32)
        h, w, _ = arr.shape
        crop = arr[int(h * 0.20) : int(h * 0.80), int(w * 0.20) : int(w * 0.80)]
        if crop.size == 0:
            crop = arr

        r = float(np.mean(crop[:, :, 0]))
        g = float(np.mean(crop[:, :, 1]))
        b = float(np.mean(crop[:, :, 2]))

        rg_ratio = r / (g + 1e-5)
        rb_diff = r - b
        chroma = ((r - b) / (r + g + b + 1e-5)) * 255.0
        brightness = (r + g + b) / 3.0

        crop_uint8 = crop.astype(np.uint8)
        max_c = np.maximum(np.maximum(crop_uint8[:, :, 0], crop_uint8[:, :, 1]), crop_uint8[:, :, 2])
        min_c = np.minimum(np.minimum(crop_uint8[:, :, 0], crop_uint8[:, :, 1]), crop_uint8[:, :, 2])
        delta = max_c - min_c
        sat = float(np.mean(np.where(max_c == 0, 0, (delta / (max_c.astype(np.float32) + 1e-5)) * 255.0)))

        gray = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
        lap = (
            np.roll(gray, 1, axis=0)
            + np.roll(gray, -1, axis=0)
            + np.roll(gray, 1, axis=1)
            + np.roll(gray, -1, axis=1)
            - 4 * gray
        )
        lap_var = float(np.var(lap))

        return {
            "r": round(r, 2),
            "g": round(g, 2),
            "b": round(b, 2),
            "rg_ratio": round(rg_ratio, 3),
            "rb_diff": round(rb_diff, 2),
            "chroma": round(chroma, 2),
            "saturation": round(sat, 2),
            "brightness": round(brightness, 2),
            "lap_var": round(lap_var, 2),
        }

    def ask_sensor_fusion_model(self, raw_v_probs, telemetry):
        """Queries the trained sensor/fusion models using only validated telemetry."""
        if not telemetry:
            return {"provided": False, "sensor_adjustment": 0.0, "summary": "No ESP32 telemetry attached"}

        required = ("temp", "hum", "gas", "light")
        if any(telemetry.get(field) is None for field in required):
            return {
                "provided": True,
                "sensor_adjustment": 0.0,
                "sensor_error": "All four sensor fields are required; no prediction was made.",
                "summary": "Incomplete ESP32 telemetry rejected",
            }

        try:
            temp, hum, gas, light = (float(telemetry[field]) for field in required)
        except (TypeError, ValueError):
            return {
                "provided": True,
                "sensor_adjustment": 0.0,
                "sensor_error": "Sensor values must be numeric; no prediction was made.",
                "summary": "Non-numeric ESP32 telemetry rejected",
            }
        if not all(math.isfinite(value) for value in (temp, hum, gas, light)):
            return {
                "provided": True,
                "sensor_adjustment": 0.0,
                "sensor_error": "Sensor values must be finite; no prediction was made.",
                "summary": "Non-finite ESP32 telemetry rejected",
            }

        payload = {
            "provided": True,
            "temp": temp,
            "hum": hum,
            "gas": gas,
            "light": light,
            "fusion_used": False,
            "sensor_adjustment": 0.0,
            "summary": f"Temp={temp}C, Hum={hum}%, Gas={gas} ADC, Light={light} lux",
        }

        if self.sensor_model is None:
            payload["sensor_error"] = "Sensor model is unavailable; no sensor prediction was made."
            payload["summary"] += " | Sensor model unavailable"
            return payload

        try:
            s_input = [[temp, hum, gas, light]]
            s_probs = self.sensor_model.predict_proba(s_input)[0]
            s_classes = [str(c) for c in getattr(self.sensor_model, "classes_", [])]

            if self.fusion_model is not None:
                if isinstance(self.fusion_model, dict) and "model" in self.fusion_model:
                    est = self.fusion_model["model"]
                    v_classes = list(self.fusion_model.get("vision_classes") or [])
                    f_s_classes = list(self.fusion_model.get("sensor_classes") or s_classes)
                    feat_cols = list(self.fusion_model.get("feature_columns") or [])
                    row_map = {f"vision_prob_{c}": float(raw_v_probs[i]) for i, c in enumerate(v_classes) if i < len(raw_v_probs)}
                    for i, c in enumerate(f_s_classes):
                        if i < len(s_probs):
                            row_map[f"sensor_prob_{c}"] = float(s_probs[i])
                    combined = [[row_map.get(col, 0.0) for col in feat_cols]] if feat_cols else [list(raw_v_probs) + s_probs.tolist()]
                else:
                    est = self.fusion_model
                    combined = [list(raw_v_probs) + s_probs.tolist()]
                pred = str(est.predict(combined)[0])
                conf = float(np.max(est.predict_proba(combined)))
                payload["fusion_used"] = True
                payload["fusion_prediction"] = pred
                payload["fusion_confidence"] = round(conf, 4)
                payload["sensor_adjustment"] = round((conf * 18.0) if "authentic" in pred.lower() else -(conf * 18.0), 2)
                payload["summary"] += f" | Fusion={pred} ({conf*100:.1f}%)"
                return payload

            if len(s_probs) > 0:
                top_idx = int(np.argmax(s_probs))
                conf = float(s_probs[top_idx])
                pred = s_classes[top_idx] if top_idx < len(s_classes) else ("Authentic" if conf >= 0.5 else "Adulterated")
                payload["sensor_model_used"] = True
                payload["sensor_prediction"] = pred
                payload["sensor_confidence"] = round(conf, 4)
                payload["sensor_adjustment"] = round((conf * 14.0) if "authentic" in pred.lower() else -(conf * 14.0), 2)
                payload["summary"] += f" | SensorML={pred} ({conf*100:.1f}%)"
                return payload
        except Exception:
            payload["sensor_error"] = "Sensor model inference failed; no sensor prediction was made."
            payload["summary"] += " | Sensor model inference failed"

        return payload

    def collect_all_evidence(self, img, telemetry=None, learned_exceptions=None):
        """Executes all perception tools in one pass and compiles unified model evidence."""
        input_tensor = self.transform(img).unsqueeze(0)
        gk = self.ask_gatekeeper_model(input_tensor, learned_exceptions=learned_exceptions)
        cnn = self.ask_vision_cnn_model(input_tensor)
        optical = self.ask_optical_analyzer(img)
        sensors = self.ask_sensor_fusion_model(cnn["raw_v_probs"], telemetry)

        signature = {
            "r": optical["r"],
            "g": optical["g"],
            "b": optical["b"],
            "rg_ratio": optical["rg_ratio"],
            "rb_diff": optical["rb_diff"],
            "chroma": optical["chroma"],
            "saturation": optical["saturation"],
            "brightness": optical["brightness"],
            "lap_var": optical["lap_var"],
            "p_chilli_auth": cnn["p_chilli_auth"],
            "p_chilli_adul": cnn["p_chilli_adul"],
            "p_turmeric": cnn["prob_turmeric"],
            "gk_pred": gk["top_category"],
            "gk_conf": gk["confidence"],
        }

        return {
            "gatekeeper": gk,
            "cnn": cnn,
            "optical": optical,
            "sensors": sensors,
            "signature": signature,
        }


class PatternKnowledgeBase:
    """
    Persistent Memory & Pattern Learning Engine.
    - Testing Side writes Human Reviews -> learns calibrated thresholds, structured triggers,
      feature-space exemplars (CBR), and natural-language guidance for Qwen/Qwen3.5-9B.
    - Main Deployment reads a published knowledge snapshot synced from Testing.
    """

    def __init__(self, storage_dir, read_only=False):
        self.storage_dir = storage_dir
        self.read_only = read_only
        self.knowledge_path = os.path.join(storage_dir, "learned_knowledge.json")
        self.reviews_log_path = os.path.join(storage_dir, "human_reviews.jsonl")
        self.sync_meta_path = os.path.join(storage_dir, "deployment_manifest.json")
        if not read_only:
            os.makedirs(storage_dir, exist_ok=True)
        self.knowledge = self._load_or_init()

    def _default_knowledge(self):
        return {
            "schema_version": 1,
            "stats": {
                "total_reviews": 0,
                "confirmed_count": 0,
                "corrected_count": 0,
                "agent_accuracy_pct": None,
                "last_updated": None,
            },
            "thresholds": dict(DEFAULT_THRESHOLDS),
            "safe_gk_exceptions": [],
            "learned_patterns": [],
            "verified_cases": [],
        }

    def _load_or_init(self):
        if os.path.exists(self.knowledge_path):
            try:
                with open(self.knowledge_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # Ensure all keys exist cleanly on older files
                base = self._default_knowledge()
                for k, v in base.items():
                    if k not in data:
                        data[k] = v
                for tk, tv in DEFAULT_THRESHOLDS.items():
                    data["thresholds"].setdefault(tk, tv)
                return data
            except Exception:
                pass
        data = self._default_knowledge()
        if not self.read_only:
            self._save(data)
        return data

    def reload(self):
        """Reloads knowledge from disk (useful when Main Deployment receives a new sync)."""
        self.knowledge = self._load_or_init()
        return self.knowledge

    def _save(self, data=None):
        if self.read_only:
            raise PermissionError("Knowledge base is in read-only deployment mode.")
        os.makedirs(self.storage_dir, exist_ok=True)
        payload = data if data is not None else self.knowledge
        tmp_path = self.knowledge_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, self.knowledge_path)

    def _compute_similarity(self, sig_a, sig_b):
        """Computes bounded [0..1] similarity between two optical+CNN feature signatures."""
        sq_sum = 0.0
        weight_sum = 0.0
        for feat, scale in FEATURE_NORM_SCALES.items():
            va = float(sig_a.get(feat, 0.0)) / scale
            vb = float(sig_b.get(feat, 0.0)) / scale
            w = FEATURE_WEIGHTS[feat]
            sq_sum += w * ((va - vb) ** 2)
            weight_sum += w
        dist = math.sqrt(sq_sum / max(weight_sum, 1e-6))
        return round(_clamp(1.0 - (dist / 0.35), 0.0, 1.0), 4)

    def retrieve_relevant_memory(self, signature, top_k=3):
        """
        Finds matching learned pattern rules and nearest human-verified precedents.
        Returns memory hits plus a signed score adjustment for authentic vs adulterated.
        """
        self.reload()
        verified_cases = self.knowledge.get("verified_cases", [])
        patterns = self.knowledge.get("learned_patterns", [])
        pattern_map = {p["pattern_id"]: p for p in patterns}

        scored_cases = []
        for case in verified_cases:
            sim = self._compute_similarity(signature, case.get("signature", {}))
            if sim >= 0.72:
                scored_cases.append((sim, case))
        scored_cases.sort(key=lambda item: (item[0], not item[1].get("was_agent_correct", True)), reverse=True)

        top_matches = []
        authenticity_delta = 0.0
        non_chilli_votes = []

        for sim, case in scored_cases[:top_k]:
            label = case.get("human_verdict")
            was_correction = not case.get("was_agent_correct", True)
            # Corrections carry stronger weight so the agent respects human bug fixes
            weight = (sim ** 2) * (34.0 if was_correction else 12.0)
            if label == "Authentic Red Chilli":
                authenticity_delta += weight
            elif label == "Adulterated Red Chilli":
                authenticity_delta -= weight
            elif label in ("Not Red Chilli", "Undefined Object (Not Red Chilli)"):
                non_chilli_votes.append((sim, label, case))

            pat_id = case.get("pattern_id")
            top_matches.append({
                "case_id": case.get("case_id"),
                "pattern_id": pat_id,
                "similarity": round(sim * 100, 1),
                "human_verdict": label,
                "was_correction": was_correction,
                "human_note": case.get("human_note") or (pattern_map.get(pat_id, {}).get("human_note", "")),
                "trigger_summary": pattern_map.get(pat_id, {}).get("trigger_condition", "Verified case prototype"),
            })

        return {
            "thresholds": dict(self.knowledge.get("thresholds", DEFAULT_THRESHOLDS)),
            "safe_gk_exceptions": list(self.knowledge.get("safe_gk_exceptions", [])),
            "top_matches": top_matches,
            "authenticity_adjustment": round(_clamp(authenticity_delta, -42.0, 42.0), 2),
            "non_chilli_precedents": non_chilli_votes,
            "active_patterns": patterns[-12:],
        }

    def _synthesize_pattern_condition(self, ai_verdict, human_verdict, sig):
        """Distills a human correction into a clear quantitative + contextual condition string."""
        rg = sig.get("rg_ratio", 0.0)
        bright = sig.get("brightness", 0.0)
        lap = sig.get("lap_var", 0.0)
        sat = sig.get("saturation", 0.0)
        gk = sig.get("gk_pred", "")
        gk_c = sig.get("gk_conf", 0.0)

        if ai_verdict == "Adulterated Red Chilli" and human_verdict == "Authentic Red Chilli":
            if bright < 115:
                return f"Low-light shift: pure chilli appeared darker (brightness={bright:.1f}, R/G={rg:.2f}, R={sig.get('r',0):.1f})"
            return f"Borderline authentic R/G={rg:.2f} (chroma={sig.get('chroma',0):.1f}, sat={sat:.1f}) misclassified as adulterated"

        if ai_verdict == "Authentic Red Chilli" and human_verdict == "Adulterated Red Chilli":
            if lap < 160:
                return f"Glassy/synthetic dye suspicion: high R/G={rg:.2f} but unusually low grain variance (lap_var={lap:.1f})"
            return f"High-R/G adulterant edge case (R/G={rg:.2f}, sat={sat:.1f}, lap_var={lap:.1f})"

        if "Undefined Object" in ai_verdict and "Red Chilli" in human_verdict:
            return f"Gatekeeper false rejection '{gk}' ({gk_c*100:.1f}%) on real Red Chilli (R/G={rg:.2f})"

        if human_verdict in ("Not Red Chilli", "Undefined Object (Not Red Chilli)"):
            return f"False-positive chilli lookalike trap (R/G={rg:.2f}, R-B={sig.get('rb_diff',0):.1f}, GK='{gk}')"

        return f"Human calibration shift: {ai_verdict} -> {human_verdict} around R/G={rg:.2f}"

    def _calibrate_thresholds(self, ai_verdict, human_verdict, sig):
        """Gently adapts decision thresholds within safe physical bounds upon human correction."""
        th = self.knowledge["thresholds"]
        rg = float(sig.get("rg_ratio", 2.70))
        r_val = float(sig.get("r", 150.0))
        gk_pred = sig.get("gk_pred", "")

        if ai_verdict == "Adulterated Red Chilli" and human_verdict == "Authentic Red Chilli":
            if 2.25 <= rg < th["rg_authentic_min"]:
                # Move threshold partway toward observed authentic sample, clamped safely
                updated = th["rg_authentic_min"] - min(0.08, (th["rg_authentic_min"] - rg) * 0.35)
                th["rg_authentic_min"] = round(_clamp(updated, 2.30, 2.95), 3)

        elif ai_verdict == "Authentic Red Chilli" and human_verdict == "Adulterated Red Chilli":
            if th["rg_authentic_min"] <= rg <= 2.95:
                updated = th["rg_authentic_min"] + min(0.08, (rg - th["rg_authentic_min"]) * 0.35 + 0.02)
                th["rg_authentic_min"] = round(_clamp(updated, 2.30, 2.95), 3)

        elif "Undefined Object" in ai_verdict and human_verdict in ("Authentic Red Chilli", "Adulterated Red Chilli"):
            if gk_pred and gk_pred not in self.knowledge["safe_gk_exceptions"]:
                self.knowledge["safe_gk_exceptions"].append(gk_pred)

        elif ai_verdict == "Not Red Chilli" and human_verdict in ("Authentic Red Chilli", "Adulterated Red Chilli"):
            if 55.0 <= r_val < th["min_red_channel"]:
                th["min_red_channel"] = round(_clamp(r_val - 2.0, 55.0, 85.0), 1)

    def record_human_review(
        self,
        case_id,
        evidence,
        agent_verdict,
        human_verdict,
        human_note="",
        image_name="uploaded_sample.jpg",
    ):
        """
        Records a Testing-Side Human Review, stores case prototype, updates accuracy stats,
        calibrates decision boundaries, and extracts a reusable Pattern when corrected.
        """
        if self.read_only:
            raise PermissionError("Cannot write human reviews in Deployment mode.")
        if human_verdict not in CANONICAL_CLASSES:
            raise ValueError(f"Invalid verdict label: {human_verdict}")

        was_correct = (agent_verdict == human_verdict)
        sig = evidence.get("signature", {})
        now_iso = utc_now_iso()

        stats = self.knowledge["stats"]
        stats["total_reviews"] += 1
        if was_correct:
            stats["confirmed_count"] += 1
        else:
            stats["corrected_count"] += 1
        stats["agent_accuracy_pct"] = round(
            (stats["confirmed_count"] / max(1, stats["total_reviews"])) * 100.0, 1
        )
        stats["last_updated"] = now_iso

        created_pattern = None
        pattern_id = None

        if not was_correct:
            pattern_id = f"PAT-{len(self.knowledge['learned_patterns']) + 1:04d}"
            condition = self._synthesize_pattern_condition(agent_verdict, human_verdict, sig)
            self._calibrate_thresholds(agent_verdict, human_verdict, sig)

            created_pattern = {
                "pattern_id": pattern_id,
                "created_at": now_iso,
                "source_case_id": case_id,
                "mistake_type": f"{agent_verdict} -> {human_verdict}",
                "human_corrected_to": human_verdict,
                "trigger_condition": condition,
                "human_note": human_note.strip() or condition,
                "feature_signature": sig,
            }
            self.knowledge["learned_patterns"].append(created_pattern)

        case_entry = {
            "case_id": case_id,
            "reviewed_at": now_iso,
            "image_name": image_name,
            "agent_verdict": agent_verdict,
            "human_verdict": human_verdict,
            "was_agent_correct": was_correct,
            "human_note": human_note.strip(),
            "pattern_id": pattern_id,
            "signature": sig,
        }
        self.knowledge["verified_cases"].append(case_entry)
        # Keep most recent 250 verified cases to bound lookup latency cleanly
        if len(self.knowledge["verified_cases"]) > 250:
            self.knowledge["verified_cases"] = self.knowledge["verified_cases"][-250:]

        # Append immutable audit log entry
        with open(self.reviews_log_path, "a", encoding="utf-8") as log_f:
            log_f.write(json.dumps({
                **case_entry,
                "sensors": evidence.get("sensors", {}),
            }) + "\n")

        self._save()
        return {
            "status": "REVIEW_RECORDED",
            "was_agent_correct": was_correct,
            "learned_pattern": created_pattern,
            "stats": stats,
            "thresholds": self.knowledge["thresholds"],
        }

    def publish_to_deployment(self, target_knowledge_dir):
        """Exports Testing-verified knowledge bundle to the Main Deployment directory."""
        os.makedirs(target_knowledge_dir, exist_ok=True)
        dest_file = os.path.join(target_knowledge_dir, "learned_knowledge.json")
        shutil.copy2(self.knowledge_path, dest_file)

        manifest = {
            "published_at": utc_now_iso(),
            "source_testing_dir": os.path.basename(os.path.abspath(self.storage_dir)),
            "total_reviews": self.knowledge["stats"]["total_reviews"],
            "learned_patterns_count": len(self.knowledge["learned_patterns"]),
            "verified_cases_count": len(self.knowledge["verified_cases"]),
            "thresholds": self.knowledge["thresholds"],
        }
        with open(os.path.join(target_knowledge_dir, "deployment_manifest.json"), "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
        return manifest

    def delete_pattern(self, pattern_id):
        """Allows tester to remove a mistaken test review pattern during QA testing."""
        if self.read_only:
            raise PermissionError("Cannot modify deployment patterns directly.")
        before = len(self.knowledge["learned_patterns"])
        self.knowledge["learned_patterns"] = [
            p for p in self.knowledge["learned_patterns"] if p["pattern_id"] != pattern_id
        ]
        self.knowledge["verified_cases"] = [
            c for c in self.knowledge["verified_cases"] if c.get("pattern_id") != pattern_id
        ]
        removed = before - len(self.knowledge["learned_patterns"])
        if removed > 0:
            self._save()
        return removed > 0


SENSOR_DATASET_COLUMNS = [
    "sample_id",
    "timestamp",
    "food_type",
    "adulteration_pct",
    "label",
    "target_class",
    "graded_label",
    "temperature",
    "humidity",
    "gas",
    "light",
    "gas_baseline",
    "delta_gas",
    "readings_averaged",
    "interval_seconds",
    "sensor_source",
    "note",
]


class SensorDatasetStore:
    """
    Stores averaged ESP32/telemetry sensor rows for graded adulteration (0%-100% in 10% steps)
    compatible with FoodTrust-model/model_trainer/train_sensor.py and severity modeling.
    """

    def __init__(self, storage_dir):
        self.storage_dir = storage_dir
        self.csv_path = os.path.join(storage_dir, "sensor_data.csv")
        os.makedirs(storage_dir, exist_ok=True)
        self._ensure_csv()

    def _ensure_csv(self):
        if not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0:
            self._write_rows([])
            return
        try:
            with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
                r = csv.reader(f)
                header = next(r, [])
                has_data = next(r, None) is not None
            if not has_data and header != SENSOR_DATASET_COLUMNS:
                self._write_rows([])
        except Exception:
            pass

    def _read_rows(self):
        if not os.path.exists(self.csv_path):
            return []
        try:
            with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))
        except Exception:
            return []

    def _write_rows(self, rows):
        os.makedirs(self.storage_dir, exist_ok=True)
        tmp = self.csv_path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SENSOR_DATASET_COLUMNS)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in SENSOR_DATASET_COLUMNS})
        os.replace(tmp, self.csv_path)

    @staticmethod
    def _clean_food_type(food_type):
        raw = str(food_type or "Red_Chilli").strip().replace(" ", "_")
        cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in raw).strip("_")
        return cleaned or "Red_Chilli"

    @staticmethod
    def _resolve_pct_and_label(item):
        if item.get("adulteration_pct") is not None and str(item.get("adulteration_pct")).strip() != "":
            pct = int(round(_clamp(float(item["adulteration_pct"]), 0.0, 100.0)))
            lbl = "Authentic" if pct == 0 else "Adulterated"
            return pct, lbl
        low = str(item.get("label") or "").strip().lower()
        if low.startswith("adul"):
            return 100, "Adulterated"
        if low.startswith("auth"):
            return 0, "Authentic"
        raise ValueError(f"Provide valid adulteration_pct (0-100) or label, got '{item.get('label')}'")

    def summary(self, limit=12):
        rows = self._read_rows()
        stats_by_class = {}
        stats_by_grade = {}
        for r in rows:
            cls = r.get("target_class") or f"{r.get('food_type', '')}_{r.get('label', '')}"
            grade = r.get("graded_label") or cls
            stats_by_class[cls] = stats_by_class.get(cls, 0) + 1
            stats_by_grade[grade] = stats_by_grade.get(grade, 0) + 1
        return {
            "count": len(rows),
            "csv_path": os.path.basename(self.csv_path),
            "stats_by_class": stats_by_class,
            "stats_by_grade": stats_by_grade,
            "recent_rows": list(reversed(rows[-limit:])),
        }

    def append_rows(self, items):
        if not items:
            raise ValueError("No sensor readings provided.")
        rows = self._read_rows()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        added = []
        for idx, item in enumerate(items, start=1):
            food_type = self._clean_food_type(item.get("food_type"))
            pct, label = self._resolve_pct_and_label(item)
            target_class = f"{food_type}_{label}"
            graded_label = f"{food_type}_{pct}pct"

            raw_readings = item.get("readings")
            if isinstance(raw_readings, list) and len(raw_readings) > 0:
                n = len(raw_readings)
                temp = round(sum(float(r["temperature"]) for r in raw_readings) / n, 2)
                hum = round(sum(float(r["humidity"]) for r in raw_readings) / n, 2)
                gas = round(sum(float(r["gas"]) for r in raw_readings) / n, 2)
                light = round(sum(float(r["light"]) for r in raw_readings) / n, 2)
                readings_count = n
            else:
                temp = round(float(item["temperature"]), 2)
                hum = round(float(item["humidity"]), 2)
                gas = round(float(item["gas"]), 2)
                light = round(float(item["light"]), 2)
                readings_count = max(1, int(item.get("readings_averaged") or 1))

            interval_sec = max(0, int(item.get("interval_seconds") or 0))
            gas_base = round(float(item.get("gas_baseline") or 0.0), 2)
            delta_gas = round(gas - gas_base, 2) if gas_base > 0 else 0.0

            sid = f"{food_type[:3].upper()}_{pct:03d}P_{stamp}_{len(rows) + idx:03d}"
            entry = {
                "sample_id": sid,
                "timestamp": utc_now_iso(),
                "food_type": food_type,
                "adulteration_pct": pct,
                "label": label,
                "target_class": target_class,
                "graded_label": graded_label,
                "temperature": temp,
                "humidity": hum,
                "gas": gas,
                "light": light,
                "gas_baseline": gas_base,
                "delta_gas": delta_gas,
                "readings_averaged": readings_count,
                "interval_seconds": interval_sec,
                "sensor_source": str(item.get("sensor_source") or "ESP32 / UI").strip()[:60],
                "note": str(item.get("note") or "").strip()[:140],
            }
            rows.append(entry)
            added.append(entry)

        self._write_rows(rows)
        return {"added_count": len(added), "added": added, **self.summary()}

    def undo_last(self):
        rows = self._read_rows()
        if not rows:
            return {"removed": None, **self.summary()}
        removed = rows.pop()
        self._write_rows(rows)
        return {"removed": removed, **self.summary()}

    def clear(self):
        self._write_rows([])
        return {"cleared": True, **self.summary()}


class Qwen35AgentClient:
    """
    Lightweight client for Qwen/Qwen3.5-9B (https://huggingface.co/Qwen/Qwen3.5-9B).
    Supports:
      - 'huggingface_api': HuggingFace Inference Router (with HF_TOKEN)
      - 'openai_compatible' / 'ollama': Local Ollama ('qwen3.5:9b') or GPU vLLM server
      - 'local_only': Skip external LLM calls (uses deterministic Neuro-Symbolic Agent)
    Uses stdlib urllib so zero external API libraries are required.
    """

    HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
    DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/v1/chat/completions"

    def __init__(self, backend="auto", model_id="Qwen/Qwen3.5-9B", endpoint_url="", api_token=""):
        self.backend = backend
        self.model_id = model_id
        self.endpoint_url = endpoint_url.strip()
        self.api_token = api_token.strip()

    def resolved_target(self):
        """Determines active URL, model name, and effective mode without mutating state."""
        env_token = (
            self.api_token
            or os.environ.get("HF_TOKEN", "")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN", "")
        ).strip()
        backend = self.backend

        if backend == "local_only":
            return None, None, None, "local_neuro_symbolic"

        if backend == "huggingface_api" or (backend == "auto" and env_token):
            if not env_token:
                return None, None, None, "local_neuro_symbolic"
            url = self.endpoint_url or self.HF_ROUTER_URL
            return url, self.model_id, env_token, "huggingface_api (Qwen/Qwen3.5-9B)"

        if backend in ("ollama", "openai_compatible") or (backend == "auto" and self.endpoint_url):
            url = self.endpoint_url or self.DEFAULT_OLLAMA_URL
            model = self.model_id if backend == "openai_compatible" else (
                "qwen3.5:9b" if self.model_id == "Qwen/Qwen3.5-9B" else self.model_id
            )
            return url, model, env_token, f"{backend} ({model})"

        return None, None, None, "local_neuro_symbolic"

    def query_verdict(self, img, evidence, local_calc, memory_context, mode="testing"):
        """Calls Qwen/Qwen3.5-9B with image + model tool outputs + learned human patterns."""
        url, model_name, token, label = self.resolved_target()
        if not url:
            return None, label, "Qwen3.5-9B endpoint/token not configured; used Local Neuro-Symbolic Agent."

        img_b64 = _image_to_base64_jpeg(img)
        patterns_summary = [
            {
                "id": p["pattern_id"],
                "mistake_fixed": p["mistake_type"],
                "trigger": p["trigger_condition"],
                "human_note": p["human_note"],
            }
            for p in memory_context.get("active_patterns", [])[-8:]
        ]

        prompt_payload = {
            "deployment_role": "Main Production Verdict Agent" if mode == "deployment" else "Testing Candidate Verdict Agent",
            "model_tool_outputs": {
                "gatekeeper": evidence["gatekeeper"],
                "vision_cnn": {k: v for k, v in evidence["cnn"].items() if k != "raw_v_probs"},
                "optical_chrominance": evidence["optical"],
                "esp32_sensors": evidence["sensors"],
            },
            "local_calculation": local_calc,
            "matched_human_precedents": memory_context.get("top_matches", []),
            "learned_human_patterns_to_keep_in_mind": patterns_summary,
        }

        system_prompt = (
            "You are FoodTrust-Verdict-Agent (powered by Qwen3.5-9B), evaluating Red Chilli Powder authenticity.\n"
            "You receive outputs from specialized perception models (ImageNet Gatekeeper, MobileNetV2 CNN, "
            "Capsaicin Optical Chrominance analyzer, optional ESP32 gas/humidity telemetry) PLUS verified human-review "
            "patterns learned during testing.\n"
            "Rules:\n"
            "1. Only choose final_class from: ['Authentic Red Chilli', 'Adulterated Red Chilli', "
            "'Not Red Chilli', 'Undefined Object (Not Red Chilli)'].\n"
            "2. Keep all learned_human_patterns_to_keep_in_mind in mind when model signals disagree.\n"
            "3. Never guess unmeasured raw ratios — rely on optical_chrominance R/G + human precedents + visual inspection.\n"
            "4. Output ONLY strict JSON with keys: final_class, confidence (0-100), decision ('APPROVE_BATCH' or "
            "'REJECT_QUARANTINE'), applied_patterns (list of pattern IDs), reasoning_steps (list of short strings), "
            "verdict_summary (string), needs_human_review (bool), review_reason (string)."
        )

        body = {
            "model": model_name,
            "temperature": 0.1,
            "max_tokens": 550,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Analyze the attached spice sample image and these calculated tool signals, "
                                    "then return your strict JSON verdict:\n" + json.dumps(prompt_payload, indent=2),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        },
                    ],
                },
            ],
        }

        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
            raw_content = resp_data["choices"][0]["message"]["content"]
            parsed = _extract_json_payload(raw_content)
            if parsed.get("final_class") not in CANONICAL_CLASSES:
                raise ValueError(f"Unsupported class from Qwen: {parsed.get('final_class')}")
            return parsed, label, None
        except urllib.error.HTTPError as http_err:
            err_msg = f"Qwen HTTP {http_err.code}: {http_err.reason}"
            return None, label, err_msg
        except Exception as exc:
            return None, label, f"Qwen call failed ({exc}); fell back to Local Neuro-Symbolic Agent"


class FoodTrustVerdictAgent:
    """
    Central FoodTrust Agent:
      1. Queries specialized perception models & hardware sensors.
      2. Retrieves Testing-Side Human-Reviewed Patterns & calibrated thresholds.
      3. Calculates a transparent score breakdown and invokes Qwen/Qwen3.5-9B if configured
         (or runs the calibrated local Neuro-Symbolic reasoner on CPU hardware).
    """

    def __init__(self, tools, knowledge_base, qwen_client=None, mode="testing"):
        self.tools = tools
        self.kb = knowledge_base
        self.qwen = qwen_client or Qwen35AgentClient(backend="auto")
        self.mode = mode  # "testing" or "deployment"

    def _calculate_local_decision(self, evidence, memory):
        """
        Calculates the weighted decision score across Gatekeeper, Optical Chrominance,
        MobileNetV2 CNN, ESP32 Sensors, and Learned Human Review Memory.
        """
        gk = evidence["gatekeeper"]
        cnn = evidence["cnn"]
        opt = evidence["optical"]
        sensors = evidence["sensors"]
        th = memory["thresholds"]

        rg = opt["rg_ratio"]
        r_val = opt["r"]
        g_val = opt["g"]
        b_val = opt["b"]
        rb_diff = opt["rb_diff"]

        steps = []
        steps.append(
            f"1. Asked Gatekeeper AI -> '{gk['clean_label']}' ({gk['confidence']*100:.1f}%, "
            f"food/powder context={gk['is_powder_context']})"
        )
        steps.append(
            f"2. Asked MobileNetV2 CNN -> Chilli={cnn['prob_chilli']*100:.1f}% "
            f"(Auth={cnn['norm_chilli_auth']*100:.1f}%, Adul={cnn['norm_chilli_adul']*100:.1f}%), "
            f"Entropy={cnn['normalized_entropy']:.2f}"
        )
        steps.append(
            f"3. Asked Optical Analyzer -> R/G={rg:.2f}, R-B={rb_diff:.1f}, Chroma={opt['chroma']:.1f}, "
            f"LapVar={opt['lap_var']:.1f} (Learned Auth R/G threshold={th['rg_authentic_min']:.2f})"
        )
        if sensors["provided"]:
            steps.append(f"4. Asked ESP32 Sensors -> {sensors['summary']} (adj={sensors['sensor_adjustment']:+.1f})")
        else:
            steps.append("4. Asked ESP32 Sensors -> Hardware not connected (Vision + Learned Memory mode)")

        top_matches = memory.get("top_matches", [])
        mem_adj = memory.get("authenticity_adjustment", 0.0)
        applied_patterns = [m["pattern_id"] for m in top_matches if m.get("pattern_id")]

        if top_matches:
            best = top_matches[0]
            steps.append(
                f"5. Consulted Learned Memory -> Matched {len(top_matches)} verified human case(s); "
                f"closest: {best['human_verdict']} ({best['similarity']}% match"
                + (f", pattern {best['pattern_id']}" if best.get("pattern_id") else "")
                + f"), authenticity adj={mem_adj:+.1f}"
            )
        else:
            steps.append("5. Consulted Learned Memory -> No close prior human-reviewed edge cases; using baseline.")

        # --- Stage A: Check Non-Chilli / Undefined Object precedents or Screening ---
        non_chilli_hits = memory.get("non_chilli_precedents", [])
        if non_chilli_hits and non_chilli_hits[0][0] >= 0.82:
            sim, hit_label, hit_case = non_chilli_hits[0]
            steps.append(f"6. Final Calculation -> Overridden by high-similarity ({sim*100:.1f}%) human non-chilli pattern!")
            return {
                "final_class": hit_label,
                "confidence": round(max(85.0, sim * 100.0), 1),
                "is_safe": False,
                "is_red_chilli": False,
                "authenticity_label": f"Rejected via Learned Pattern ({hit_case.get('pattern_id') or 'Human Verified'})",
                "details": f"Matched human-reviewed exclusion: {hit_case.get('human_note') or hit_label}",
                "needs_human_review": False,
                "review_reasons": [],
                "applied_patterns": applied_patterns,
                "reasoning_steps": steps,
                "score_breakdown": {
                    "optical_score": 0.0,
                    "cnn_score": round(cnn["norm_chilli_auth"] * 100, 1),
                    "memory_adjustment": mem_adj,
                    "sensor_adjustment": sensors["sensor_adjustment"],
                    "combined_verdict_score": 0.0,
                },
            }

        # Check Stage 1 Gatekeeper non-food rejection
        if gk["confidence"] > th["gk_reject_min"] and not gk["is_powder_context"]:
            # Allow high-confidence human authentic precedent override if Gatekeeper falsely flagged macro powder
            has_strong_chilli_precedent = mem_adj >= 22.0 and r_val >= th["min_red_channel"]
            if not has_strong_chilli_precedent:
                steps.append("6. Final Calculation -> Rejected by Stage 1 Gatekeeper as Undefined Non-Food Object.")
                return {
                    "final_class": "Undefined Object (Not Red Chilli)",
                    "confidence": round(gk["confidence"] * 100, 1),
                    "is_safe": False,
                    "is_red_chilli": False,
                    "authenticity_label": f"Undefined Object: {gk['clean_label']}",
                    "details": f"Gatekeeper screened sample as non-food object ({gk['clean_label']}).",
                    "needs_human_review": gk["confidence"] < 0.65,
                    "review_reasons": ["Moderate Gatekeeper confidence — verify object"] if gk["confidence"] < 0.65 else [],
                    "applied_patterns": applied_patterns,
                    "reasoning_steps": steps,
                    "score_breakdown": {
                        "optical_score": 0.0,
                        "cnn_score": round(cnn["norm_chilli_auth"] * 100, 1),
                        "memory_adjustment": mem_adj,
                        "sensor_adjustment": sensors["sensor_adjustment"],
                        "combined_verdict_score": 0.0,
                    },
                }

        # Check Red Chilli optical identity
        fails_chilli_profile = (
            r_val < th["min_red_channel"]
            or b_val > r_val
            or g_val > (r_val * 0.90)
            or rg < th["non_chilli_rg_min"]
            or rb_diff < th["min_rb_diff"]
        )
        if fails_chilli_profile:
            steps.append("6. Final Calculation -> Rejected as Not Red Chilli (color/spectral profile mismatch).")
            return {
                "final_class": "Not Red Chilli",
                "confidence": 96.5,
                "is_safe": False,
                "is_red_chilli": False,
                "authenticity_label": "Rejected (Sample is not Red Chilli)",
                "details": f"Spectral profile does not match Red Chilli (R={r_val:.0f}, G={g_val:.0f}, B={b_val:.0f}, R/G={rg:.2f}).",
                "needs_human_review": False,
                "review_reasons": [],
                "applied_patterns": applied_patterns,
                "reasoning_steps": steps,
                "score_breakdown": {
                    "optical_score": 0.0,
                    "cnn_score": round(cnn["norm_chilli_auth"] * 100, 1),
                    "memory_adjustment": mem_adj,
                    "sensor_adjustment": sensors["sensor_adjustment"],
                    "combined_verdict_score": 0.0,
                },
            }

        # --- Stage B: Confirmed Red Chilli -> Calculate Combined Verdict Score [0..100] ---
        # Anchor optical_score at 50.0 when rg == rg_authentic_min
        rg_thresh = th["rg_authentic_min"]
        if rg >= rg_thresh:
            optical_score = _clamp(52.0 + (rg - rg_thresh) * 58.0, 52.0, 99.0)
        else:
            optical_score = _clamp(50.0 - (rg_thresh - rg) * 60.0, 4.0, 49.0)

        cnn_auth_score = cnn["norm_chilli_auth"] * 100.0
        # Subtle texture purity bonus for natural organic powder sharpness
        texture_score = 70.0 if 180.0 <= opt["lap_var"] <= 950.0 else 45.0

        base_score = 0.78 * optical_score + 0.14 * cnn_auth_score + 0.08 * texture_score
        combined_score = _clamp(base_score + mem_adj + sensors["sensor_adjustment"], 1.0, 99.5)

        is_authentic = combined_score >= 50.0
        if is_authentic:
            final_class = "Authentic Red Chilli"
            conf = _clamp(50.0 + (combined_score - 50.0) * 1.02, 51.0, 99.4)
            auth_label = f"{round(conf, 1)}% Authentic"
            details = (
                f"Confirmed Authentic Red Chilli (Score={combined_score:.1f}/100, "
                f"R/G={rg:.2f} >= {rg_thresh:.2f})"
            )
        else:
            final_class = "Adulterated Red Chilli"
            conf = _clamp(50.0 + (50.0 - combined_score) * 1.02, 51.0, 99.2)
            auth_label = f"{round(conf, 1)}% Adulterated"
            details = (
                f"Adulteration detected (Score={combined_score:.1f}/100, "
                f"R/G={rg:.2f}, brick/foreign pigment signatures)"
            )

        # --- Uncertainty & Conflict Detection -> Should human verify on testing side? ---
        review_reasons = []
        if 40.0 <= combined_score <= 64.0:
            review_reasons.append(f"Borderline combined verdict score ({combined_score:.1f}/100)")
        if abs(optical_score - cnn_auth_score) > 38.0 and cnn["available"]:
            review_reasons.append(
                f"Signal conflict: Optical ({optical_score:.0f}%) vs MobileNetV2 ({cnn_auth_score:.0f}%)"
            )
        if cnn["normalized_entropy"] > 0.80:
            review_reasons.append(f"High MobileNet uncertainty entropy ({cnn['normalized_entropy']:.2f})")

        steps.append(
            f"6. Final Calculation -> Base={base_score:.1f} + MemAdj={mem_adj:+.1f} + "
            f"SensorAdj={sensors['sensor_adjustment']:+.1f} = {combined_score:.1f}/100 => {final_class}"
        )

        return {
            "final_class": final_class,
            "confidence": round(conf, 1),
            "is_safe": is_authentic,
            "is_red_chilli": True,
            "authenticity_label": auth_label,
            "details": details,
            "needs_human_review": len(review_reasons) > 0,
            "review_reasons": review_reasons,
            "applied_patterns": applied_patterns,
            "reasoning_steps": steps,
            "score_breakdown": {
                "optical_score": round(optical_score, 1),
                "cnn_score": round(cnn_auth_score, 1),
                "texture_score": round(texture_score, 1),
                "memory_adjustment": mem_adj,
                "sensor_adjustment": sensors["sensor_adjustment"],
                "combined_verdict_score": round(combined_score, 1),
            },
        }

    def run_verdict(self, img, telemetry=None):
        """Full end-to-end Agent pipeline: Ask Models -> Recall Patterns -> Calculate Verdict."""
        start_time = time.time()
        learned_exceptions = self.kb.knowledge.get("safe_gk_exceptions", [])

        # 1. Ask all models / analyzers
        evidence = self.tools.collect_all_evidence(
            img, telemetry=telemetry, learned_exceptions=learned_exceptions
        )

        # 2. Retrieve learned patterns & human-reviewed cases
        memory = self.kb.retrieve_relevant_memory(evidence["signature"])

        # 3. Calculate structured baseline verdict + review triggers
        calc = self._calculate_local_decision(evidence, memory)

        # 4. Invoke Qwen/Qwen3.5-9B if configured; otherwise run calibrated local engine cleanly
        qwen_json, active_backend, qwen_note = self.qwen.query_verdict(
            img, evidence, calc, memory, mode=self.mode
        )

        if qwen_json is not None:
            final_class = qwen_json["final_class"]
            confidence = round(float(qwen_json.get("confidence", calc["confidence"])), 1)
            is_safe = final_class == "Authentic Red Chilli"
            is_red_chilli = final_class in ("Authentic Red Chilli", "Adulterated Red Chilli")
            authenticity_label = (
                f"{confidence}% Authentic" if is_safe
                else (f"{confidence}% Adulterated" if is_red_chilli else f"Rejected ({final_class})")
            )
            details = qwen_json.get("verdict_summary", calc["details"])
            reasoning_steps = qwen_json.get("reasoning_steps", calc["reasoning_steps"])
            applied_patterns = qwen_json.get("applied_patterns", calc["applied_patterns"])
            needs_review = bool(qwen_json.get("needs_human_review", calc["needs_human_review"]))
            review_reasons = (
                [qwen_json["review_reason"]]
                if qwen_json.get("review_reason")
                else calc["review_reasons"]
            )
        else:
            final_class = calc["final_class"]
            confidence = calc["confidence"]
            is_safe = calc["is_safe"]
            is_red_chilli = calc["is_red_chilli"]
            authenticity_label = calc["authenticity_label"]
            details = calc["details"]
            reasoning_steps = calc["reasoning_steps"]
            applied_patterns = calc["applied_patterns"]
            needs_review = calc["needs_human_review"]
            review_reasons = calc["review_reasons"]

        # Blockchain hash policy:
        # In Testing side, anchor eligibility is provisional pending Human Review confirmation.
        # In Main Deployment, Final Verdict with high confidence & no review flag gets ledger hash.
        if is_safe and confidence >= 75.0 and (self.mode == "deployment" or not needs_review):
            mock_hash = "0x" + hashlib.sha256(f"{final_class}{time.time()}".encode()).hexdigest()[:40]
        elif is_safe:
            mock_hash = "PENDING_HUMAN_REVIEW" if self.mode == "testing" else "BLOCKED_LOW_CONFIDENCE"
        elif final_class == "Undefined Object (Not Red Chilli)":
            mock_hash = "BLOCKED_UNDEFINED_OBJECT"
        elif final_class == "Not Red Chilli":
            mock_hash = "BLOCKED_NOT_RED_CHILLI"
        else:
            mock_hash = "BLOCKED_ADULTERATED"

        process_time = round((time.time() - start_time) * 1000)
        case_id = f"FT-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{hashlib.md5(str(time.time()).encode()).hexdigest()[:4]}"

        return {
            "case_id": case_id,
            "mode": self.mode,
            "class": final_class,
            "confidence": confidence,
            "is_safe": is_safe,
            "is_red_chilli": is_red_chilli,
            "authenticity_label": authenticity_label,
            "chilli_match_pct": round(evidence["cnn"]["prob_chilli"] * 100, 1) if is_red_chilli else 0.0,
            "process_time_ms": process_time,
            "blockchain_hash": mock_hash,
            "image_width": img.width,
            "image_height": img.height,
            "gatekeeper_prediction": evidence["gatekeeper"]["top_category"],
            "details": details,
            "agent": {
                "backend": active_backend,
                "target_model": self.qwen.model_id,
                "fallback_note": qwen_note,
                "reasoning_steps": reasoning_steps,
                "score_breakdown": calc["score_breakdown"],
                "applied_patterns": applied_patterns,
                "matched_precedents": memory["top_matches"],
                "needs_human_review": needs_review,
                "review_reasons": review_reasons,
                "active_thresholds": memory["thresholds"],
                "total_learned_patterns": len(self.kb.knowledge.get("learned_patterns", [])),
            },
            "model_evidence": {
                "gatekeeper": evidence["gatekeeper"],
                "cnn": {k: v for k, v in evidence["cnn"].items() if k != "raw_v_probs"},
                "optical": evidence["optical"],
                "sensors": evidence["sensors"],
                "signature": evidence["signature"],
            },
        }
