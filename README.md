<div align="center">

# 🌱 AgroAI — Crop Disease Prediction & Risk Monitoring

### *Leaf Disease Classification & 10-Day Environmental Risk Forecasting*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-REST%20API-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Risk%20Model-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![CI](https://img.shields.io/github/actions/workflow/status/punithkarri/crop-disease-prediction-app/ci.yml?style=for-the-badge&label=CI)](https://github.com/punithkarri/crop-disease-prediction-app/actions)

> A dual-stage agricultural decision-support web app combining **leaf image diagnostics** (optional TensorFlow/Keras CNN with a built-in deterministic heuristic fallback) and a **10-day environmental disease risk + yield-loss simulator**.

</div>

---

## 📌 Overview

Farmers and agronomists often lack accessible tooling that connects immediate visual leaf inspection with short-term environmental disease risk. **AgroAI** provides a unified Flask REST API and vanilla HTML/CSS/JavaScript frontend (`frontend/`) supporting:
- **Card 1 — Leaf Disease Diagnosis (`POST /predict/current`)**: Accepts leaf uploads (`jpg`/`png`), runs the optional Keras model (`backend/crop_disease_model.h5`) if supplied, or automatically activates a transparent RGB leaf-color heuristic fallback (`demo_mode: true`) when the optional `.h5` checkpoint is absent so the application remains runnable out of the box.
- **Card 2 — 10-Day Environmental Risk Forecast (`POST /predict/future`)**: Evaluates `soil_moisture`, `temperature`, `humidity`, and `chlorophyll_index` against `backend/future_disease_risk_model.pkl` (`scikit-learn`).
- **Card 3 — Yield-Loss & Action Simulator (`POST /simulate`)**: Combines detected pathology and environmental risk using `backend/data/disease_progression_rules.json` to estimate 10-day severity, estimated yield loss range, and preventive field actions.

---

## 📸 Application Preview

![AgroAI Crop Disease Prediction and Environmental Risk Dashboard](docs/screenshots/agroai-dashboard.png)

*Verified local preview running on `http://127.0.0.1:5000` (`Backend Ready (Demo Heuristic Mode)`), showing 10-day risk prediction (`Medium`) and yield-loss simulation (`Moderate`, `10 to 20 percent`).*

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    UI["Frontend UI (frontend/)"] -->|GET /health| Flask["Flask API (backend/app.py)"]
    UI -->|POST /predict/current| CNN{"crop_disease_model.h5 present?"}
    CNN -- Yes --> TF["Keras CNN Inference"]
    CNN -- No --> Heuristic["RGB Leaf-Color Demo Heuristic (demo_mode=true)"]
    UI -->|POST /predict/future| Risk["Scikit-Learn Risk Model (.pkl)"]
    UI -->|POST /simulate| Rules["Progression Rules (JSON)"]
```

---

## 📁 Project Structure

```text
crop-disease-prediction-app/
├── .github/workflows/ci.yml               # Automated API unittest CI pipeline
├── .env.example                           # Environment variable template (PORT, etc.)
├── requirements.txt                       # Python dependencies
├── backend/
│   ├── app.py                             # Flask server, API endpoints & model loaders
│   ├── crop_disease_model.h5              # (Optional, gitignored) Keras CNN checkpoint
│   ├── future_disease_risk_model.pkl      # Pre-trained scikit-learn environmental risk model
│   └── data/
│       ├── class_labels.json              # Plant disease label mappings
│       └── disease_progression_rules.json # Severity, yield loss & action rules
├── frontend/
│   ├── index.html                         # Three-card diagnostic dashboard
│   ├── style.css                          # Responsive dashboard styling
│   └── script.js                          # Safe DOM rendering & API client
├── docs/screenshots/agroai-dashboard.png  # Live UI verification screenshot
└── tests/
    └── test_api.py                        # Flask test client unit tests (3 test cases)
```

---

## ⚙️ Installation & Running Locally

### 1. Create a virtual environment & install dependencies
```bash
git clone https://github.com/punithkarri/crop-disease-prediction-app.git
cd crop-disease-prediction-app
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure optional environment variables
```bash
cp .env.example .env
```

### 3. Run the application
```bash
python backend/app.py
```
Open `http://127.0.0.1:5000/` in your browser. The Flask app serves both the REST API and the `frontend/` UI.

---

## 🧪 Testing & Verification

Run the API unit test suite (`tests/test_api.py`):

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Test coverage verifies:
1. `GET /health` returns service status and `demo_mode` state.
2. `POST /predict/current` validates missing uploads cleanly (`400`) and processes valid leaf images (`200`).
3. `POST /predict/future` and `POST /simulate` return validated risk levels, yield loss estimates, and action recommendations.

---

## ⚠️ Model & Scope Notes

- `backend/crop_disease_model.h5` is omitted from version control due to binary size limits (~254 MB). Without it, `/predict/current` operates in **Demo Heuristic Mode** (`demo_mode: true`), clearly indicated in both API responses and the header badge.
- `backend/future_disease_risk_model.pkl` runs live via `scikit-learn` with exact feature names `['soil_moisture', 'temperature', 'humidity', 'chlorophyll_index']`.

---

## 👤 Author

**Karri Punith**
- GitHub: [@punithkarri](https://github.com/punithkarri)
- Portfolio: [karri-punith.vercel.app](https://karri-punith.vercel.app/)
- LinkedIn: [linkedin.com/in/karripunith](https://www.linkedin.com/in/karripunith/)
