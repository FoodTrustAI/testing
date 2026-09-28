import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, jsonify
import hashlib
import time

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
    """Keywords that ImageNet might confuse for spices/powders"""
    safe_words = ['powder', 'sand', 'soil', 'earth', 'plate', 'bowl', 'cup', 'dish', 'tray', 'pot', 'grocery', 'menu', 'salt', 'dough', 'volcano']
    category_name = category_name.lower()
    return any(word in category_name for word in safe_words)

# ==========================================
# STAGE 2: THE CUSTOM SPICE AI
# ==========================================
print("Loading Stage 2: Custom Spice AI...")
CLASS_NAMES = ["Adulterated Chilli", "Adulterated Turmeric", "Authentic Chilli", "Authentic Turmeric"]

model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, 4)

MODEL_PATH = os.path.join("model", "FoodTrust-model.pth")
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    print("✅ Custom Spice Model loaded successfully.")
else:
    print(f"⚠️ Warning: Model file not found at {MODEL_PATH}")

model.eval()

# Shared preprocessing pipeline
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
        
    file = request.files['image']
    try:
        img = Image.open(file.stream).convert('RGB')
        input_tensor = transform(img).unsqueeze(0)
        
        start_time = time.time()
        
        # ---------------------------------------------------------
        # 1. RUN GATEKEEPER AI FIRST
        # ---------------------------------------------------------
        with torch.no_grad():
            gk_out = gatekeeper(input_tensor)
            gk_probs = torch.nn.functional.softmax(gk_out[0], dim=0)
            gk_top_prob, gk_top_idx = torch.max(gk_probs, 0)
            
            gatekeeper_pred = gatekeeper_classes[gk_top_idx.item()]
            gk_confidence = gk_top_prob.item()
            
        print(f"\n--- GATEKEEPER ANALYSIS ---")
        print(f"Top Guess: {gatekeeper_pred.upper()} (Confidence: {gk_confidence*100:.2f}%)")

        # If Gatekeeper is slightly confident (>10%) and it's NOT a powder/plate context
        # we reject it immediately before even asking the Spice AI.
        is_rejected_by_gatekeeper = False
        if gk_confidence > 0.10 and not is_food_or_powder_context(gatekeeper_pred):
            print(">>> ACTION: REJECTED BY GATEKEEPER! <<<")
            is_rejected_by_gatekeeper = True
        else:
            print(">>> ACTION: PASSED TO SPICE AI <<<")

        # ---------------------------------------------------------
        # 2. RUN CUSTOM SPICE AI
        # ---------------------------------------------------------
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted_idx = torch.max(probabilities, 0)
            
            process_time = round((time.time() - start_time) * 1000)
            
            predicted_class = CLASS_NAMES[predicted_idx.item()]
            
            # Logic: Authentic = Safe, Adulterated = Danger
            is_safe = "Authentic" in predicted_class
            
            # Simulated Blockchain Anchor
            mock_hash = "N/A"
            if is_safe and confidence.item() > 0.85:
                mock_hash = "0x" + hashlib.sha256(f"{predicted_class}{time.time()}".encode()).hexdigest()[:40]
            
            # Format detailed response
            class_probs = {CLASS_NAMES[i]: round(probabilities[i].item() * 100, 2) for i in range(len(CLASS_NAMES))}
            
            # If rejected by gatekeeper, override the main classification
            if is_rejected_by_gatekeeper:
                predicted_class = f"ANOMALY: {gatekeeper_pred.upper()}"
                is_safe = False
                mock_hash = "BLOCKED_BY_GATEKEEPER"

            result = {
                "class": predicted_class,
                "confidence": round(confidence.item() * 100, 2) if not is_rejected_by_gatekeeper else round(gk_confidence * 100, 2),
                "is_safe": is_safe,
                "process_time_ms": process_time,
                "blockchain_hash": mock_hash,
                "all_probabilities": class_probs,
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
