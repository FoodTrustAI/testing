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
    safe_words = ['powder', 'sand', 'soil', 'earth', 'plate', 'bowl', 'cup', 'dish', 'tray', 'pot', 'grocery', 'menu', 'salt', 'dough', 'volcano']
    return any(word in category_name.lower() for word in safe_words)

# ==========================================
# STAGE 2: MULTIMODAL PIPELINE
# ==========================================
print("Loading Stage 2: Multimodal Pipeline...")
CLASS_NAMES = ["Adulterated Chilli", "Adulterated Turmeric", "Authentic Chilli", "Authentic Turmeric"]

# Load Vision
vision_model = models.mobilenet_v2(weights=None)
vision_model.classifier[1] = nn.Linear(vision_model.last_channel, 4)
MODEL_PATH = os.path.join("model", "FoodTrust-model.pth")
if os.path.exists(MODEL_PATH):
    vision_model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    vision_model.eval()
    print("✅ Vision Model loaded.")

# Load Sensor & Fusion (if they exist)
sensor_model = None
fusion_model = None
try:
    sensor_model = joblib.load(os.path.join("model", "sensor_model.joblib"))
    fusion_model = joblib.load(os.path.join("model", "fusion_model.joblib"))
    print("✅ Sensor and Fusion models loaded.")
except:
    print("⚠️ Sensor/Fusion models not found. Running in Vision-Only mode.")

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
        
    food_type = request.form.get('food_type', 'Chilli') # e.g. "Chilli" or "Turmeric"
    
    file = request.files['image']
    try:
        img = Image.open(file.stream).convert('RGB')
        input_tensor = transform(img).unsqueeze(0)
        start_time = time.time()
        
        # 1. GATEKEEPER
        with torch.no_grad():
            gk_out = gatekeeper(input_tensor)
            gk_probs = torch.nn.functional.softmax(gk_out[0], dim=0)
            gk_top_prob, gk_top_idx = torch.max(gk_probs, 0)
            gatekeeper_pred = gatekeeper_classes[gk_top_idx.item()]
            gk_confidence = gk_top_prob.item()

        is_rejected_by_gatekeeper = False
        if gk_confidence > 0.10 and not is_food_or_powder_context(gatekeeper_pred):
            is_rejected_by_gatekeeper = True

        # 2. VISION PREDICTION
        with torch.no_grad():
            outputs = vision_model(input_tensor)
            v_probs = torch.nn.functional.softmax(outputs[0], dim=0)
            
        # 3. LOGICAL FILTERING BASED ON UI DROPDOWN
        # Instead of 4 classes, we only look at the 2 classes relevant to the selected food
        if food_type == "Chilli":
            idx_adulterated, idx_authentic = 0, 2
        else:
            idx_adulterated, idx_authentic = 1, 3
            
        prob_adulterated = v_probs[idx_adulterated].item()
        prob_authentic = v_probs[idx_authentic].item()
        
        # Normalize probabilities for the selected food type
        total = prob_adulterated + prob_authentic
        if total > 0:
            prob_adulterated /= total
            prob_authentic /= total
            
        final_is_safe = prob_authentic > prob_adulterated
        final_confidence = prob_authentic if final_is_safe else prob_adulterated
        final_class = f"Authentic {food_type}" if final_is_safe else f"Adulterated {food_type}"

        # 4. SENSOR / FUSION (If data provided)
        temp = request.form.get('temp')
        if temp and sensor_model and fusion_model:
            # We have sensor data and fusion models
            s_input = [[float(temp), float(request.form.get('hum')), float(request.form.get('gas')), float(request.form.get('light'))]]
            s_probs = sensor_model.predict_proba(s_input)[0]
            
            # Late Fusion
            combined_features = [v_probs.cpu().numpy().tolist() + s_probs.tolist()]
            fusion_pred_idx = fusion_model.predict(combined_features)[0] 
            # Output logic here would map fusion result...
            # For now, just overriding with fusion logic placeholder
            final_class = fusion_pred_idx
            final_is_safe = "Authentic" in final_class
            final_confidence = np.max(fusion_model.predict_proba(combined_features))

        process_time = round((time.time() - start_time) * 1000)
        
        # Override if Gatekeeper rejected
        mock_hash = "N/A"
        if is_rejected_by_gatekeeper:
            final_class = f"UNIDENTIFIED ({gatekeeper_pred.upper()})"
            final_is_safe = False
            mock_hash = "BLOCKED_BY_GATEKEEPER"
            final_confidence = gk_confidence
        elif final_is_safe and final_confidence > 0.85:
            mock_hash = "0x" + hashlib.sha256(f"{final_class}{time.time()}".encode()).hexdigest()[:40]

        result = {
            "class": final_class,
            "confidence": round(final_confidence * 100, 2),
            "is_safe": final_is_safe,
            "process_time_ms": process_time,
            "blockchain_hash": mock_hash,
            "all_probabilities": {
                f"Authentic {food_type}": round(prob_authentic * 100, 2),
                f"Adulterated {food_type}": round(prob_adulterated * 100, 2)
            },
            "image_width": img.width,
            "image_height": img.height,
            "gatekeeper_prediction": gatekeeper_pred,
            "is_anomaly": is_rejected_by_gatekeeper
        }
        return jsonify(result)
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("\n🚀 Server is running! Connect your mobile phone to this laptop's Wi-Fi network.")
    print("CRITICAL: You MUST use the public localtunnel URL to allow camera access!")
    app.run(host="0.0.0.0", port=5000, debug=True)
