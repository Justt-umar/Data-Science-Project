import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

print("="*80)
print("DEMENTIA CARE AGITATION DETECTION PORTAL")
print("Machine Learning System - Logistic Regression Model")
print("="*80)

# --- STEP 1: TRAIN AND SAVE MODEL (Run once) ---
def train_and_save_model():
    """Train the Logistic Regression model and save it along with the scaler"""
    print("\n[STEP 1] TRAINING MODEL...")
    print("-"*80)
    
    try:
        df = pd.read_csv('dementia_care_synthetic_dataset_20k.csv')
        print(f"✓ Dataset loaded: {df.shape[0]:,} samples")
    except FileNotFoundError:
        print("✗ Error: Dataset not found. Please run csv_create.py first.")
        return False
    
    # Preprocess data
    TARGET_VARIABLE = 'agitation_label'
    df = pd.get_dummies(df, columns=['archetype'], drop_first=True)
    X = df.drop(columns=['timestamp', 'patient_id', TARGET_VARIABLE, 'wandering_label', 'fall_detected'])
    y = df[TARGET_VARIABLE]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    print("Training Logistic Regression model...")
    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\n✓ Model Training Complete!")
    print(f"  Test Accuracy:  {accuracy:.4f}")
    print(f"  Precision:      {precision:.4f}")
    print(f"  Recall:         {recall:.4f} (catches {recall*100:.1f}% of agitation events)")
    print(f"  F1-Score:       {f1:.4f}")
    print(f"  ROC-AUC:        {roc_auc:.4f}")
    
    # Save model and scaler
    joblib.dump(model, 'agitation_model.pkl')
    joblib.dump(scaler, 'agitation_scaler.pkl')
    
    # Save feature names for reference
    feature_names = list(X.columns)
    joblib.dump(feature_names, 'feature_names.pkl')
    
    print("\n✓ Model saved to 'agitation_model.pkl'")
    print("✓ Scaler saved to 'agitation_scaler.pkl'")
    print("✓ Feature names saved to 'feature_names.pkl'")
    
    return True

# --- STEP 2: LOAD MODEL ---
def load_model():
    """Load the trained model, scaler, and feature names"""
    try:
        model = joblib.load('agitation_model.pkl')
        scaler = joblib.load('agitation_scaler.pkl')
        feature_names = joblib.load('feature_names.pkl')
        return model, scaler, feature_names
    except FileNotFoundError:
        print("✗ Model files not found. Training new model...")
        if train_and_save_model():
            return load_model()
        else:
            return None, None, None

# --- STEP 3: PREDICTION FUNCTIONS ---
def predict_single_sample(model, scaler, feature_names, sample_data):
    """Predict agitation for a single data sample"""
    # Create DataFrame with proper feature order
    df_sample = pd.DataFrame([sample_data])
    
    # Ensure all required features are present
    for feature in feature_names:
        if feature not in df_sample.columns:
            df_sample[feature] = 0
    
    # Reorder columns to match training data
    df_sample = df_sample[feature_names]
    
    # Scale features
    sample_scaled = scaler.transform(df_sample)
    
    # Predict
    prediction = model.predict(sample_scaled)[0]
    probability = model.predict_proba(sample_scaled)[0]
    
    return prediction, probability

def predict_from_csv(model, scaler, feature_names, csv_file):
    """Predict agitation for data from CSV file"""
    try:
        df = pd.read_csv(csv_file)
        print(f"✓ Loaded {len(df)} samples from '{csv_file}'")
        
        # Preprocess similar to training
        if 'archetype' in df.columns:
            df = pd.get_dummies(df, columns=['archetype'], drop_first=True)
        
        # Keep only relevant columns
        cols_to_drop = ['timestamp', 'patient_id', 'agitation_label', 'wandering_label', 'fall_detected']
        cols_to_drop = [col for col in cols_to_drop if col in df.columns]
        X = df.drop(columns=cols_to_drop)
        
        # Ensure all required features are present
        for feature in feature_names:
            if feature not in X.columns:
                X[feature] = 0
        
        # Reorder columns
        X = X[feature_names]
        
        # Scale and predict
        X_scaled = scaler.transform(X)
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)[:, 1]
        
        # Add results to dataframe
        df['predicted_agitation'] = predictions
        df['agitation_probability'] = probabilities
        df['risk_level'] = pd.cut(probabilities, 
                                   bins=[0, 0.3, 0.6, 1.0], 
                                   labels=['LOW', 'MEDIUM', 'HIGH'])
        
        return df
        
    except FileNotFoundError:
        print(f"✗ Error: File '{csv_file}' not found.")
        return None
    except Exception as e:
        print(f"✗ Error processing file: {e}")
        return None

# --- STEP 4: INTERACTIVE PORTAL ---
def run_portal():
    """Main interactive portal"""
    print("\n[STEP 2] LOADING MODEL...")
    print("-"*80)
    
    model, scaler, feature_names = load_model()
    
    if model is None:
        print("✗ Failed to load or train model. Exiting.")
        return
    
    print("✓ Model loaded successfully!")
    print(f"✓ Features required: {len(feature_names)}")
    
    while True:
        print("\n" + "="*80)
        print("AGITATION DETECTION PORTAL - MAIN MENU")
        print("="*80)
        print("\n1. Predict from Manual Input (Single Patient)")
        print("2. Predict from CSV File (Batch Processing)")
        print("3. View Feature Requirements")
        print("4. View Model Information")
        print("5. Retrain Model")
        print("6. Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == '1':
            manual_input_prediction(model, scaler, feature_names)
        
        elif choice == '2':
            batch_csv_prediction(model, scaler, feature_names)
        
        elif choice == '3':
            show_feature_requirements(feature_names)
        
        elif choice == '4':
            show_model_info(model)
        
        elif choice == '5':
            if train_and_save_model():
                model, scaler, feature_names = load_model()
                print("✓ Model retrained successfully!")
        
        elif choice == '6':
            print("\n" + "="*80)
            print("Thank you for using the Agitation Detection Portal!")
            print("="*80)
            break
        
        else:
            print("✗ Invalid choice. Please enter 1-6.")

def manual_input_prediction(model, scaler, feature_names):
    """Manual input for single patient prediction"""
    print("\n" + "-"*80)
    print("MANUAL INPUT PREDICTION")
    print("-"*80)
    print("Enter patient data (or type 'cancel' to go back):\n")
    
    sample_data = {}
    
    # Essential features with descriptions
    essential_features = {
        'motion_bedroom': 'Motion sensor count in bedroom',
        'motion_bathroom': 'Motion sensor count in bathroom',
        'motion_kitchen': 'Motion sensor count in kitchen',
        'motion_lounge': 'Motion sensor count in lounge',
        'motion_hallway': 'Motion sensor count in hallway',
        'door_front': 'Front door sensor (0 or 1)',
        'door_back': 'Back door sensor (0 or 1)',
        'door_fridge': 'Fridge door sensor (0 or 1)',
        'door_bathroom': 'Bathroom door sensor (0 or 1)',
        'heart_rate_bpm': 'Heart rate (BPM)',
        'step_count': 'Step count',
        'temperature_celsius': 'Room temperature (°C)',
        'sleep_total_duration_m': 'Total sleep duration (minutes)',
        'sleep_efficiency': 'Sleep efficiency (0-1)',
        'sleep_waso_m': 'Wake After Sleep Onset (minutes)',
        'sleep_hr_mean': 'Average heart rate during sleep',
        'sleep_rr_mean': 'Average respiratory rate during sleep'
    }
    
    for feature, description in essential_features.items():
        while True:
            try:
                value = input(f"{description} ({feature}): ").strip()
                if value.lower() == 'cancel':
                    return
                sample_data[feature] = float(value)
                break
            except ValueError:
                print("  ✗ Invalid input. Please enter a number.")
    
    # Ask about archetype
    print("\nPatient Archetype:")
    print("  1. Pacer/Wanderer")
    print("  2. Sundowner")
    print("  3. Apathetic")
    print("  4. Frail Resident")
    
    while True:
        archetype_choice = input("Select archetype (1-4): ").strip()
        if archetype_choice in ['1', '2', '3', '4']:
            archetypes = ['Pacer/Wanderer', 'Sundowner', 'Apathetic', 'Frail Resident']
            archetype = archetypes[int(archetype_choice) - 1]
            
            # One-hot encode (drop_first=True means first category is baseline)
            if archetype != 'Apathetic':  # Apathetic is dropped (baseline)
                sample_data[f'archetype_{archetype}'] = 1
            break
        else:
            print("  ✗ Invalid choice. Please enter 1-4.")
    
    # Make prediction
    print("\n" + "-"*80)
    print("ANALYZING DATA...")
    print("-"*80)
    
    prediction, probability = predict_single_sample(model, scaler, feature_names, sample_data)
    
    # Display results
    print("\n" + "="*80)
    print("PREDICTION RESULTS")
    print("="*80)
    
    agitation_prob = probability[1]
    calm_prob = probability[0]
    
    print(f"\n📊 Agitation Probability: {agitation_prob*100:.2f}%")
    print(f"📊 Calm Probability:      {calm_prob*100:.2f}%")
    
    if agitation_prob >= 0.6:
        risk = "🔴 HIGH RISK"
        recommendation = "IMMEDIATE ATTENTION REQUIRED"
    elif agitation_prob >= 0.3:
        risk = "🟡 MEDIUM RISK"
        recommendation = "Monitor closely, check patient soon"
    else:
        risk = "🟢 LOW RISK"
        recommendation = "Continue routine monitoring"
    
    print(f"\n{risk}")
    print(f"Recommendation: {recommendation}")
    
    if prediction == 1:
        print("\n⚠️  ALERT: Model predicts AGITATION")
        print("   → Check patient immediately")
        print("   → Verify environmental factors")
        print("   → Review recent activity patterns")
    else:
        print("\n✓ Model predicts CALM state")
        print("   → Patient appears stable")
        print("   → Continue normal care routine")
    
    # Save to log
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"{timestamp}, Manual Input, Agitation Prob: {agitation_prob:.4f}, Prediction: {prediction}\n"
    
    with open('prediction_log.txt', 'a') as f:
        f.write(log_entry)
    
    print(f"\n✓ Prediction logged to 'prediction_log.txt'")

def batch_csv_prediction(model, scaler, feature_names):
    """Batch prediction from CSV file"""
    print("\n" + "-"*80)
    print("BATCH CSV PREDICTION")
    print("-"*80)
    
    csv_file = input("Enter CSV file path (or 'cancel' to go back): ").strip()
    
    if csv_file.lower() == 'cancel':
        return
    
    print("\nProcessing file...")
    results_df = predict_from_csv(model, scaler, feature_names, csv_file)
    
    if results_df is not None:
        # Display summary
        print("\n" + "="*80)
        print("BATCH PREDICTION RESULTS")
        print("="*80)
        
        total_samples = len(results_df)
        agitation_count = results_df['predicted_agitation'].sum()
        high_risk_count = (results_df['risk_level'] == 'HIGH').sum()
        medium_risk_count = (results_df['risk_level'] == 'MEDIUM').sum()
        low_risk_count = (results_df['risk_level'] == 'LOW').sum()
        
        print(f"\nTotal samples processed: {total_samples}")
        print(f"Predicted agitation cases: {agitation_count} ({agitation_count/total_samples*100:.2f}%)")
        print(f"\nRisk Level Distribution:")
        print(f"  🔴 HIGH RISK:   {high_risk_count:4d} ({high_risk_count/total_samples*100:.1f}%)")
        print(f"  🟡 MEDIUM RISK: {medium_risk_count:4d} ({medium_risk_count/total_samples*100:.1f}%)")
        print(f"  🟢 LOW RISK:    {low_risk_count:4d} ({low_risk_count/total_samples*100:.1f}%)")
        
        # Save results
        output_file = f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        results_df.to_csv(output_file, index=False)
        print(f"\n✓ Detailed results saved to '{output_file}'")
        
        # Show high-risk cases
        high_risk_df = results_df[results_df['risk_level'] == 'HIGH']
        if len(high_risk_df) > 0:
            print(f"\n⚠️  HIGH RISK ALERTS ({len(high_risk_df)} cases):")
            if 'patient_id' in high_risk_df.columns:
                for _, row in high_risk_df.head(10).iterrows():
                    print(f"   Patient {row['patient_id']}: {row['agitation_probability']*100:.2f}% probability")
            else:
                for idx, row in high_risk_df.head(10).iterrows():
                    print(f"   Row {idx}: {row['agitation_probability']*100:.2f}% probability")

def show_feature_requirements(feature_names):
    """Display required features"""
    print("\n" + "="*80)
    print("REQUIRED FEATURES FOR PREDICTION")
    print("="*80)
    print(f"\nTotal features: {len(feature_names)}\n")
    
    for i, feature in enumerate(feature_names, 1):
        print(f"{i:2d}. {feature}")
    
    print("\nNote: All features must be provided for accurate prediction.")

def show_model_info(model):
    """Display model information"""
    print("\n" + "="*80)
    print("MODEL INFORMATION")
    print("="*80)
    
    print(f"\nModel Type: Logistic Regression")
    print(f"Regularization: L2 (Ridge)")
    print(f"Solver: lbfgs")
    print(f"Class Weight: Balanced (handles imbalance)")
    print(f"Number of Features: {model.n_features_in_}")
    print(f"Classes: {model.classes_}")
    
    print(f"\n📊 Key Characteristics:")
    print(f"  • High Recall (~91%): Catches most agitation events")
    print(f"  • Interpretable: Feature coefficients show importance")
    print(f"  • Fast Prediction: Suitable for real-time monitoring")
    print(f"  • Probability Outputs: Provides confidence scores")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    run_portal()
