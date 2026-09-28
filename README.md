# FoodTrust Engineering Test Suite

This directory contains a data-dense, professional testing dashboard designed to validate the `FoodTrust-model.pth` PyTorch model using a real mobile phone camera.

It features a specialized **Live In-Browser Camera Feed** designed specifically to prevent "Out-Of-Memory" OS crashes on high-end Android devices (like the Galaxy S24) by bypassing the native camera app.

## ⚙️ Setup & Requirements

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: You also need Node.js installed on your system to run the `npx` tunnel command below).*

2. **Place your Model**
   Ensure your trained `FoodTrust-model.pth` file is located inside the `model/` directory.

## 🚀 How to Run the Test Suite (Mobile Tunnel Workflow)

Because modern mobile browsers strictly require HTTPS to allow live camera streaming, and because Windows Firewalls block incoming traffic on Public networks (like mobile hotspots), we use a secure tunnel (`localtunnel`) to seamlessly bypass both issues.

**Step 1: Start the AI Server**
Open your terminal and start the Flask backend:
```bash
python app.py
```

**Step 2: Open the Secure Tunnel**
Open a *second* terminal window and run:
```bash
npx localtunnel --port 5000
```
This will output a secure public URL (e.g., `https://some-random-words.loca.lt`).

**Step 3: Connect Your Phone**
1. Open your phone's web browser and go to the `loca.lt` URL generated in Step 2.
2. *Localtunnel Anti-Phishing Screen:* It will ask for an endpoint IP. Look up your public IP (e.g., by googling "what is my IP") and enter it to proceed.
3. Click **"📷 Start Live Camera"**.
4. Allow camera permissions when your browser prompts you. 
5. Point your phone at the specimen and click **"🔴 Capture Frame & Test"**.

## 📊 Telemetry Output
The engineering dashboard will output detailed clinical metadata, including:
- **Primary Classification & Confidence Score**
- **Inference Latency (ms)**
- **System Decision** (Approve vs Reject/Quarantine)
- **Simulated Blockchain Ledger Hash**
- **Image Resolution** 
- **All 4 Underlying Class Probabilities** (Adulterated Chilli, Adulterated Turmeric, Authentic Chilli, Authentic Turmeric)

## 📁 Directory Structure
* `app.py`: The Flask backend that handles PyTorch inference and metadata extraction.
* `templates/index.html`: The strict engineering UI and WebRTC camera streaming logic.
* `requirements.txt`: Python dependencies.
* `model/`: Directory intended for the `.pth` weights.

## 🔮 Future Work: The 'Closed-World' Problem
Because the current PyTorch model uses Softmax activation, it forces all predictions into one of the 4 known spice categories, causing the "Closed-World" problem when shown random objects.

To address this, we implemented a dual-model pipeline:
* **Current Mitigation (Gatekeeper AI):** A pre-trained ImageNet model intercepts the image first to block known common objects (keyboards, laptops, cars) before they reach the spice model.
* **Limitation:** ImageNet was never trained on loose spice powders. Therefore, the Gatekeeper cannot confidently reject all "Unidentified Objects" without accidentally blocking real spices.
* **Production Solution:** To definitively solve this anomaly detection issue, the core PyTorch model must be retrained with a **5th Class** (e.g., `Unidentified_Object`). By feeding the model 500+ random images of tables, hands, and backgrounds, the AI will mathematically learn to classify non-spice images with high confidence instead of forcing them into a spice category.
