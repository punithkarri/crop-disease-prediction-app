import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app, origins=os.getenv("CORS_ORIGINS", "*"))

# ---------------------------------------------------------------------------
# Load data files
# ---------------------------------------------------------------------------
with open(DATA_DIR / "class_labels.json", encoding="utf-8") as f:
    class_labels = json.load(f)

with open(DATA_DIR / "disease_knowledge.json", encoding="utf-8") as f:
    disease_knowledge = json.load(f)

with open(DATA_DIR / "disease_progression_rules.json", encoding="utf-8") as f:
    progression_rules = json.load(f)

# ---------------------------------------------------------------------------
# Optional model loading with explicit fallback mode
# ---------------------------------------------------------------------------
image_model = None
IMAGE_MODEL_PATH = MODELS_DIR / "crop_disease_model.h5"
if IMAGE_MODEL_PATH.exists() and IMAGE_MODEL_PATH.stat().st_size > 0:
    try:
        import tensorflow as tf

        image_model = tf.keras.models.load_model(str(IMAGE_MODEL_PATH))
        logger.info("Loaded Keras image model from %s", IMAGE_MODEL_PATH)
    except Exception as exc:
        logger.warning("Failed to load Keras image model (%s); using heuristic fallback.", exc)
else:
    logger.info(
        "Keras model %s not found; running image endpoint in demonstration heuristic fallback mode.",
        IMAGE_MODEL_PATH,
    )

future_model = None
FUTURE_MODEL_PATH = MODELS_DIR / "future_disease_risk_model.pkl"
if FUTURE_MODEL_PATH.exists() and FUTURE_MODEL_PATH.stat().st_size > 0:
    try:
        future_model = joblib.load(str(FUTURE_MODEL_PATH))
        logger.info("Loaded future risk model from %s", FUTURE_MODEL_PATH)
    except Exception as exc:
        logger.warning("Could not load future risk pickle (%s); using rule-based fallback.", exc)


def preprocess_image(img: Image.Image) -> np.ndarray:
    resized = img.resize((224, 224))
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def _heuristic_leaf_fallback(img: Image.Image) -> Tuple[str, float]:
    """Deterministic RGB leaf-color heuristic when crop_disease_model.h5 is absent."""
    arr = np.asarray(img.resize((224, 224)), dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    green_excess = float(np.mean(g - 0.5 * (r + b)))
    yellow_brown_ratio = float(np.mean((r > g * 0.95) & (b < 0.45)))

    if green_excess > 0.08 and yellow_brown_ratio < 0.15:
        return "Tomato___healthy", 0.78
    if yellow_brown_ratio >= 0.45:
        return "Tomato___Late_blight", 0.71
    if yellow_brown_ratio >= 0.22:
        return "Tomato___Early_blight", 0.66
    return "Potato___Early_blight", 0.61


@app.route("/")
def serve_index():
    if (FRONTEND_DIR / "index.html").exists():
        return send_from_directory(str(FRONTEND_DIR), "index.html")
    return jsonify({"status": "ok", "message": "AgroAI backend running"})


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "image_model_loaded": image_model is not None,
            "image_mode": "keras_cnn" if image_model is not None else "demo_heuristic",
            "future_model_loaded": future_model is not None,
            "num_classes": len(class_labels),
        }
    )


@app.route("/predict/current", methods=["POST"])
def predict_current():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided under field 'image'."}), 400

    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({"error": "Empty filename provided."}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"error": "Invalid or unsupported image file."}), 400

    demo_mode = image_model is None
    if not demo_mode:
        arr = preprocess_image(img)
        preds = image_model.predict(arr, verbose=0)[0]
        idx = int(np.argmax(preds))
        confidence = float(np.max(preds))
        disease = class_labels[idx]
    else:
        disease, confidence = _heuristic_leaf_fallback(img)

    info: Dict[str, Any] = disease_knowledge.get(disease, {})
    return jsonify(
        {
            "current_disease": disease,
            "confidence": round(confidence, 3),
            "demo_mode": demo_mode,
            "note": (
                "Demonstration color-heuristic fallback active (crop_disease_model.h5 not present locally)."
                if demo_mode
                else "Predicted by Keras CNN model."
            ),
            "cause": info.get("cause", "Not available in local knowledge base."),
            "cure": info.get("cure", []),
            "prevention": info.get("prevention", []),
        }
    )


@app.route("/predict/future", methods=["POST"])
def predict_future():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Expected JSON request body."}), 400

    required = ("soil_moisture", "temperature", "humidity", "chlorophyll_index")
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing required field(s): {', '.join(missing)}"}), 400

    try:
        soil = float(data["soil_moisture"])
        temp = float(data["temperature"])
        humidity = float(data["humidity"])
        chl = float(data["chlorophyll_index"])
    except (TypeError, ValueError):
        return jsonify({"error": "All sensor values must be numeric."}), 400

    if not (0 <= soil <= 100 and 0 <= humidity <= 100 and -20 <= temp <= 60 and 0 <= chl <= 100):
        return jsonify({"error": "Sensor values are outside valid physical ranges."}), 400

    # Use serialized future_model when compatible; otherwise use explainable rules
    future_risk = None
    source = "rule_based_fallback"
    if future_model is not None:
        try:
            features = pd.DataFrame(
                [[soil, temp, humidity, chl]],
                columns=["soil_moisture", "temperature", "humidity", "chlorophyll_index"],
            )
            pred = future_model.predict(features)[0]
            label_map = {0: "Low", 1: "Medium", 2: "High"}
            if isinstance(pred, (int, np.integer)):
                future_risk = label_map.get(int(pred), str(pred))
            else:
                future_risk = str(pred).capitalize()
            if future_risk in {"Low", "Medium", "High"}:
                source = "ml_model"
            else:
                future_risk = None
        except Exception as exc:
            logger.warning("future_model.predict failed (%s); falling back to rules.", exc)

    if future_risk is None:
        if humidity >= 75 and soil >= 50 and 20 <= temp <= 30:
            future_risk = "High"
        elif humidity >= 60 or chl < 25:
            future_risk = "Medium"
        else:
            future_risk = "Low"

    return jsonify({"future_risk": future_risk, "prediction_source": source})


@app.route("/simulate", methods=["POST"])
def simulate():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data.get("future_risk"):
        return jsonify({"error": "Provide 'future_risk' ('Low', 'Medium', or 'High')."}), 400

    risk = str(data["future_risk"]).strip().capitalize()
    if risk not in progression_rules:
        return jsonify({"error": f"Unknown future_risk value: {risk}"}), 400

    return jsonify(progression_rules[risk])


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=os.getenv("FLASK_ENV") == "development")
