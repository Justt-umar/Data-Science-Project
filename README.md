# Dementia Care Agitation Detection

This repository contains code and assets for a dementia care agitation detection project.
It includes:

- `csv_create.py` — synthetic dataset generator
- `classify_agitation.py` — classifier training / evaluation script
- `agitation_portal.py` — interactive CLI portal
- `colab_web_app.py` — generator for web app and Flask backend
- `flask_backend.py` — Flask API for predictions
- `index.html`, `styles.css`, `script.js` — frontend web app files
- `agitation_model.pkl`, `agitation_scaler.pkl`, `feature_names.pkl` — trained model artifacts

How to run:

1. Create a Python virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Generate dataset (if not available):

```bash
python3 csv_create.py
```

3. Run the web app backend:

```bash
python3 flask_backend.py
# then open http://127.0.0.1:8080
```

4. Open `index.html` for standalone demo (client-side mock predictions) or use the full backend for real predictions.

License: MIT
