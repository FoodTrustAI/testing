import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, jsonify
import hashlib
import time
import joblib
import numpy as np

app = Flask(__name__, static_folder='templates')

# ==========================================
# STAGE 1: THE GATEKEEPER AI (ImageNet)
# ==========================================
print("Loading Stage 1: Gatekeeper AI (ImageNet)...")
gatekeeper_weights = models.MobileNet_V2_Weights.DEFAULT
gatekeeper = models.mobilenet_v2(weights=gatekeeper_weights)
gatekeeper.eval()
gatekeeper_classes = gatekeeper_weights.meta["categories"]

def is_food_or_powder_context(category_name):
    # ImageNet lacks dedicated spice powder classes and frequently assigns textile/aggregate texture labels
    # (e.g. 'wool', 'velvet', 'dishrag', 'sand') to macro photos of fine spice granules.
    safe_words = [
        'powder', 'sand', 'soil', 'earth', 'plate', 'bowl', 'cup', 'dish',
        'tray', 'pot', 'grocery', 'menu', 'salt', 'dough', 'volcano',
        'packet', 'spice', 'mortar', 'cauldron', 'bucket', 'tub',
        'wool', 'velvet', 'dishrag', 'sponge', 'fleece', 'envelope', 'texture'
    ]
    return any(word in category_name.lower() for word in safe_words)

# ==========================================
# STAGE 2: MULTIMODAL PIPELINE & CLASS MAPPING
# ==========================================
print("Loading Stage 2: Multimodal Pipeline...")

# Exact alphabetical order created by PyTorch ImageFolder during training:
# Index 0: Red_Chilli_Adulterated
# Index 1: Red_Chilli_Authentic
# Index 2: Turmeric_Adulterated
# Index 3: Turmeric_Authentic
ORDERED_MODEL_CLASSES = [
    "Red_Chilli_Adulterated",
    "Red_Chilli_Authentic",
    "Turmeric_Adulterated",
    "Turmeric_Authentic"
]

SPICE_MAPPING = {
    "Chilli": {
        "idx_adulterated": 0,
        "idx_authentic": 1,
        "label_adulterated": "Adulterated Chilli",
        "label_authentic": "Authentic Chilli",
        "peer_spice": "Turmeric",
        "peer_indices": [2, 3]
    },
    "Turmeric": {
        "idx_adulterated": 2,
        "idx_authentic": 3,
        "label_adulterated": "Adulterated Turmeric",
        "label_authentic": "Authentic Turmeric",
        "peer_spice": "Chilli",
        "peer_indices": [0, 1]
    }
}

# Load Vision Model
vision_model = models.mobilenet_v2(weights=None)
vision_model.classifier[1] = nn.Linear(vision_model.last_channel, 4)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "FoodTrust-model.pth")
if not os.path.exists(MODEL_PATH):
    alt_path = os.path.join(BASE_DIR, "..", "FoodTrust-model", "FoodTrust-model.pth")
    if os.path.exists(alt_path):
        MODEL_PATH = alt_path

if os.path.exists(MODEL_PATH):
    vision_model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    vision_model.eval()
    print(f"[FoodTrust] Vision Model loaded from {MODEL_PATH}")
else:
    print("[FoodTrust] Warning: FoodTrust-model.pth not found!")

# Load Sensor & Fusion (if available)
sensor_model = None
fusion_model = None
try:
    sensor_model = joblib.load(os.path.join(BASE_DIR, "model", "sensor_model.joblib"))
    fusion_model = joblib.load(os.path.join(BASE_DIR, "model", "fusion_model.joblib"))
    print("[FoodTrust] Sensor and Fusion models loaded.")
except Exception:
    print("[FoodTrust] Sensor/Fusion models not found. Running in Vision-Only mode.")

# Initialize ESP32 IoT Sensor Reader
try:
    from esp32_reader import ESP32SensorReader
    esp32_sensor_reader = ESP32SensorReader()
    print("[FoodTrust] ESP32 Sensor Reader initialized.")
except Exception as e:
    esp32_sensor_reader = None
    print(f"[FoodTrust] Warning: Could not initialize ESP32SensorReader: {e}")

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/sensor/live', methods=['GET'])
def get_sensor_live():
    """Returns real-time telemetry from connected ESP32, or disconnected status (no simulation)"""
    if esp32_sensor_reader:
        telemetry = esp32_sensor_reader.read_telemetry()
        return jsonify(telemetry)
    return jsonify({
        "temp": None,
        "hum": None,
        "gas": None,
        "light": None,
        "source": "Disconnected",
        "port": None,
        "is_hardware_connected": False,
        "message": "ESP32 Reader not initialized",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    })

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
        
    selected_food_type = request.form.get('food_type', 'Chilli').strip()
    if selected_food_type not in SPICE_MAPPING:
        selected_food_type = 'Chilli'
        
    cfg = SPICE_MAPPING[selected_food_type]
    file = request.files['image']

    try:
        img = Image.open(file.stream).convert('RGB')
        input_tensor = transform(img).unsqueeze(0)
        start_time = time.time()
        
        # 1. GATEKEEPER (Context Screening)
        with torch.no_grad():
            gk_out = gatekeeper(input_tensor)
            gk_probs = torch.nn.functional.softmax(gk_out[0], dim=0)
            gk_top_prob, gk_top_idx = torch.max(gk_probs, 0)
            gatekeeper_pred = gatekeeper_classes[gk_top_idx.item()]
            gk_confidence = float(gk_top_prob.item())

        is_rejected_by_gatekeeper = False
        if gk_confidence > 0.15 and not is_food_or_powder_context(gatekeeper_pred):
            is_rejected_by_gatekeeper = True

        # 2. VISION PREDICTION ACROSS ALL 4 CLASSES
        with torch.no_grad():
            outputs = vision_model(input_tensor)
            v_probs = torch.nn.functional.softmax(outputs[0], dim=0)
            
        prob_chilli = float(v_probs[0].item() + v_probs[1].item())
        prob_turmeric = float(v_probs[2].item() + v_probs[3].item())
        
        # Get raw probabilities for each class
        p_chilli_adulterated = float(v_probs[0].item())
        p_chilli_authentic   = float(v_probs[1].item())
        p_turmeric_adulterated = float(v_probs[2].item())
        p_turmeric_authentic   = float(v_probs[3].item())

        # Determine the detected spice category before checking adulteration
        detected_spice = "Chilli" if prob_chilli >= prob_turmeric else "Turmeric"
        detected_spice_prob = max(prob_chilli, prob_turmeric)

        # 3. SPICE MISMATCH DETECTION
        # If the user selected Chilli in the UI, but the model detects Turmeric with >60% confidence:
        is_spice_mismatch = False
        if selected_food_type == "Chilli" and prob_turmeric > 0.60:
            is_spice_mismatch = True
        elif selected_food_type == "Turmeric" and prob_chilli > 0.60:
            is_spice_mismatch = True

        # 4. AUTHENTICITY EVALUATION
        # Use the correct indices for the selected food type
        idx_adul = cfg["idx_adulterated"]
        idx_auth = cfg["idx_authentic"]
        
        raw_prob_adul = float(v_probs[idx_adul].item())
        raw_prob_auth = float(v_probs[idx_auth].item())
        
        # Normalized within the target spice
        pair_sum = raw_prob_adul + raw_prob_auth
        if pair_sum > 0:
            norm_prob_adul = raw_prob_adul / pair_sum
            norm_prob_auth = raw_prob_auth / pair_sum
        else:
            norm_prob_adul = 0.5
            norm_prob_auth = 0.5

        # Decision
        if is_spice_mismatch:
            peer = cfg["peer_spice"]
            final_class = f"SPICE MISMATCH (Detected: {peer}, Selected: {selected_food_type})"
            final_is_safe = False
            final_confidence = detected_spice_prob
            mock_hash = "BLOCKED_SPICE_MISMATCH"
        else:
            final_is_safe = (norm_prob_auth > norm_prob_adul)
            final_confidence = norm_prob_auth if final_is_safe else norm_prob_adul
            final_class = f"Authentic {selected_food_type}" if final_is_safe else f"Adulterated {selected_food_type}"
            
            # Generate Blockchain Hash only if authentic & high confidence
            if final_is_safe and final_confidence > 0.85:
                mock_hash = "0x" + hashlib.sha256(f"{final_class}{time.time()}".encode()).hexdigest()[:40]
            else:
                mock_hash = "BLOCKED_LOW_TRUST_OR_ADULTERATED"

        # 5. SENSOR / FUSION (If data provided)
        temp = request.form.get('temp')
        if temp and sensor_model and fusion_model:
            try:
                s_input = [[
                    float(temp),
                    float(request.form.get('hum', 0)),
                    float(request.form.get('gas', 0)),
                    float(request.form.get('light', 0))
                ]]
                s_probs = sensor_model.predict_proba(s_input)[0]
                
                # Align features matching train_fusion.py
                combined_features = [v_probs.cpu().numpy().tolist() + s_probs.tolist()]
                fusion_pred = fusion_model.predict(combined_features)[0]
                final_class = str(fusion_pred)
                final_is_safe = "Authentic" in final_class
                final_confidence = float(np.max(fusion_model.predict_proba(combined_features)))
            except Exception as fe:
                print(f"⚠️ Sensor fusion calculation skipped: {fe}")

        process_time = round((time.time() - start_time) * 1000)

        # Gatekeeper Override
        if is_rejected_by_gatekeeper:
            final_class = f"NON_FOOD_OBJECT ({gatekeeper_pred.upper()})"
            final_is_safe = False
            mock_hash = "BLOCKED_BY_GATEKEEPER"
            final_confidence = gk_confidence

        # Return both the targeted comparison and full 4-class transparency
        result = {
            "class": final_class,
            "confidence": round(final_confidence * 100, 2),
            "is_safe": final_is_safe,
            "process_time_ms": process_time,
            "blockchain_hash": mock_hash,
            "selected_food_type": selected_food_type,
            "detected_spice": detected_spice,
            "is_spice_mismatch": is_spice_mismatch,
            "all_probabilities": {
                f"Authentic {selected_food_type}": round(norm_prob_auth * 100, 2),
                f"Adulterated {selected_food_type}": round(norm_prob_adul * 100, 2),
                "Authentic Turmeric (Raw)": round(p_turmeric_authentic * 100, 2),
                "Adulterated Turmeric (Raw)": round(p_turmeric_adulterated * 100, 2),
                "Authentic Chilli (Raw)": round(p_chilli_authentic * 100, 2),
                "Adulterated Chilli (Raw)": round(p_chilli_adulterated * 100, 2)
            },
            "image_width": img.width,
            "image_height": img.height,
            "gatekeeper_prediction": gatekeeper_pred,
            "is_anomaly": is_rejected_by_gatekeeper or is_spice_mismatch
        }
        return jsonify(result)
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("\n🚀 Server is running! Connect your mobile phone or browser to test.")
    app.run(host="0.0.0.0", port=5000, debug=True)
