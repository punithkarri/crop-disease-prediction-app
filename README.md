# Crop Disease Prediction Web App 🌿

An AI-powered full-stack web application designed to help farmers and agricultural specialists predict, identify, and manage crop diseases. The application uses a deep learning model for image-based disease detection and a hybrid rule-based system for future disease risk forecasting based on environmental conditions.

## Features ✨

* **Image-Based Disease Detection**: Upload a picture of a crop leaf to immediately identify potential diseases.
* **Treatment & Prevention Guidelines**: Get detailed information about the cause of the disease, how to cure it, and how to prevent it in the future.
* **Future Risk Forecasting**: Input environmental parameters (soil moisture, temperature, humidity, and chlorophyll index) to calculate the risk level of future infections.
* **Disease Progression Simulation**: Simulate how the disease might progress under given environmental risk conditions.

## Tech Stack 🛠️

**Frontend:**
* HTML5, CSS3, Vanilla JavaScript

**Backend:**
* Python, Flask
* TensorFlow / Keras (Deep Learning Image Classification)
* Scikit-Learn / Joblib (Machine Learning Risk Model)
* Pillow (Image processing)

## Project Structure 📂

```
crop_disease_fullstack/
├── backend/
│   ├── app.py                      # Main Flask application and API endpoints
│   ├── data/                       # JSON knowledge bases for diseases, causes, cures
│   │   ├── class_labels.json
│   │   ├── disease_knowledge.json
│   │   └── disease_progression_rules.json
│   └── models/                     # Saved AI/ML models
│       ├── crop_disease_model.h5          # (See note below on this file)
│       └── future_disease_risk_model.pkl
├── frontend/
│   ├── index.html                  # Main UI
│   ├── script.js                   # API communication logic
│   └── style.css                   # Stylesheet
├── .gitignore
└── README.md
```

## Setup & Installation 🚀

### 1. Prerequisites
Ensure you have Python 3.8+ installed on your system.

### 2. Clone the Repository
```bash
git clone https://github.com/punithkarri/crop-disease-prediction-app.git
cd crop-disease-prediction-app
```

### 3. Important Note Regarding the Deep Learning Model ⚠️
Due to GitHub's strict 100 MB file size limit, the large pre-trained deep learning model (`crop_disease_model.h5`, ~254 MB) **is not included in this repository**. 

**To run the application, you must manually download the `.h5` model file and place it in the `backend/models/` directory:**
* `backend/models/crop_disease_model.h5`

*(Please contact the repository owner or check the Releases page for the download link to the model.)*

### 4. Install Dependencies
Navigate to the project directory and install the required Python packages. It is recommended to use a virtual environment.

```bash
# Create and activate virtual environment (optional but recommended)
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install required libraries
pip install Flask flask-cors numpy Pillow tensorflow joblib scikit-learn
```

### 5. Run the Backend
Start the Flask server. It will run on `http://127.0.0.1:5000` by default.

```bash
cd backend
python app.py
```

### 6. Run the Frontend
You can run the frontend simply by opening `frontend/index.html` in your web browser, or by using a local live server (e.g., VS Code Live Server extension).
