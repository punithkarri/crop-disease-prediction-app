import os
import json
import numpy as np
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import tensorflow as tf

# -----------------------
# App initialization
# -----------------------
app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------
# Load models
# -----------------------
image_model = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "models", "crop_disease_model.h5")
)

future_model = joblib.load(
    os.path.join(BASE_DIR, "models", "future_disease_risk_model.pkl")
)

# -----------------------
# Load data files
# -----------------------
with open(os.path.join(BASE_DIR, "data", "class_labels.json")) as f:
    class_labels = json.load(f)

with open(os.path.join(BASE_DIR, "data", "disease_knowledge.json")) as f:
    disease_knowledge = json.load(f)

with open(os.path.join(BASE_DIR, "data", "disease_progression_rules.json")) as f:
    progression_rules = json.load(f)

# -----------------------
# Image preprocessing
# -----------------------
def preprocess_image(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# -----------------------
# Routes
# -----------------------
@app.route("/")
def home():
    return "Backend is running successfully!"

@app.route("/predict/current", methods=["POST"])
def predict_current():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    try:
        file = request.files["image"]
        img = Image.open(file).convert("RGB")
        img = preprocess_image(img)
    except:
        return jsonify({"error": "Invalid image"}), 400

    preds = image_model.predict(img)[0]
    idx = int(np.argmax(preds))
    confidence = float(np.max(preds))

    disease = class_labels[idx]
    info = disease_knowledge.get(disease, {})

    return jsonify({
        "current_disease": disease,
        "confidence": round(confidence, 3),
        "cause": info.get("cause", "Not available"),
        "cure": info.get("cure", []),
        "prevention": info.get("prevention", [])
    })

@app.route("/predict/future", methods=["POST"])
def predict_future():
    data = request.json

    soil = float(data["soil_moisture"])
    temp = float(data["temperature"])
    humidity = float(data["humidity"])
    chl = float(data["chlorophyll_index"])

    # Hybrid rule-based future risk logic (stable & explainable)
    if humidity >= 75 and soil >= 50 and 20 <= temp <= 30:
        future_risk = "High"
    elif humidity >= 60:
        future_risk = "Medium"
    else:
        future_risk = "Low"

    return jsonify({
        "future_risk": future_risk
    })

@app.route("/simulate", methods=["POST"])
def simulate():
    risk = request.json.get("future_risk")
    result = progression_rules.get(risk, {})
    return jsonify(result)

# -----------------------
# Run app
# -----------------------
if __name__ == "__main__":
    app.run(debug=True)
