from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import joblib
import os

app = Flask(__name__)
CORS(app)

# Load model
model = joblib.load('agitation_model.pkl')
scaler = joblib.load('agitation_scaler.pkl')
feature_names = joblib.load('feature_names.pkl')

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('.', path)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Create DataFrame
        df_sample = pd.DataFrame([data])
        
        # Ensure all features present
        for feature in feature_names:
            if feature not in df_sample.columns:
                df_sample[feature] = 0
        
        df_sample = df_sample[feature_names]
        
        # Scale and predict
        sample_scaled = scaler.transform(df_sample)
        prediction = model.predict(sample_scaled)[0]
        probability = model.predict_proba(sample_scaled)[0]
        
        return jsonify({
            'prediction': int(prediction),
            'probability': float(probability[1]),
            'calm_probability': float(probability[0])
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)
