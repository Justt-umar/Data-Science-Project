import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# --- Simulation Parameters ---
# 3 patients for 70 days at 15-min intervals = 3 * 70 * (24 * 4) = 20,160 rows
NUM_PATIENTS = 3
NUM_DAYS = 70
START_DATE = datetime(2024, 1, 1)

# --- Archetype Definitions ---
archetypes = {
    "Pacer/Wanderer": {
        "motion_lambda_scale": 1.5,
        "step_scale": 1.6,
        "wandering_prob": 0.03,
        "agitation_sleep_factor": 0.01,
        "agitation_sundown_factor": 1.0,
        "fall_prob_scale": 1.0,
        "sleep_fragmentation": 1.2,
        "uti_risk_prob": 0.005
    },
    "Sundowner": {
        "motion_lambda_scale": 1.0,
        "step_scale": 1.0,
        "wandering_prob": 0.005,
        "agitation_sleep_factor": 0.015,
        "agitation_sundown_factor": 3.0, # Strong sundowning effect
        "fall_prob_scale": 1.0,
        "sleep_fragmentation": 1.0,
        "uti_risk_prob": 0.005
    },
    "Apathetic": {
        "motion_lambda_scale": 0.6,
        "step_scale": 0.5,
        "wandering_prob": 0.001,
        "agitation_sleep_factor": 0.008,
        "agitation_sundown_factor": 0.8,
        "fall_prob_scale": 0.8,
        "sleep_fragmentation": 1.0,
        "uti_risk_prob": 0.005
    },
    "Frail Resident": {
        "motion_lambda_scale": 0.8,
        "step_scale": 0.7,
        "wandering_prob": 0.01,
        "agitation_sleep_factor": 0.012,
        "agitation_sundown_factor": 1.2,
        "fall_prob_scale": 2.5, # Higher fall risk
        "sleep_fragmentation": 1.8, # More fragmented sleep
        "uti_risk_prob": 0.01
    }
}

# Helper function for logistic probability
def logistic(x):
    return 1 / (1 + np.exp(-x))

# --- Main Data Generation Loop ---
all_patient_data = []
patient_archetype_map = {}
for i in range(NUM_PATIENTS):
    patient_id = i + 1
    # Assign an archetype to each patient
    archetype_name = list(archetypes.keys())[i % len(archetypes)]
    patient_archetype_map[patient_id] = archetype_name
    params = archetypes[archetype_name]
    
    print(f"Generating data for Patient {patient_id} (Archetype: {archetype_name})...")

    # Latent state for UTI risk
    uti_active = False
    uti_days_left = 0

    # Initialize daily data storage
    patient_day_data = []
    
    for day in range(NUM_DAYS):
        current_date = START_DATE + timedelta(days=day)

        # --- Daily State Updates ---
        if uti_days_left > 0:
            uti_days_left -= 1
        else:
            uti_active = False
        if not uti_active and np.random.rand() < params["uti_risk_prob"]:
            uti_active = True
            uti_days_left = np.random.randint(3, 7)

        # --- Simulate Previous Night's Sleep ---
        sleep_minutes = 480 # 8 hours in bed
        waso = np.random.normal(30, 10) * params["sleep_fragmentation"]
        tst = max(0, sleep_minutes - waso - np.random.normal(15, 5))
        sleep_efficiency = tst / sleep_minutes if sleep_minutes > 0 else 0
        sleep_hr_mean = np.random.normal(65, 5)
        sleep_rr_mean = np.random.normal(16, 1)

        # --- Generate 15-minute intervals for the current day ---
        for interval in range(96): # 96 intervals of 15 mins in a day
            timestamp = current_date + timedelta(minutes=15 * interval)
            hour = timestamp.hour

            # Circadian rhythm for activity
            if 6 <= hour < 10: activity_level = 1.5 # Morning peak
            elif 17 <= hour < 22: activity_level = 1.2 # Evening peak
            elif 22 <= hour or hour < 6: activity_level = 0.1 # Night
            else: activity_level = 1.0 # Daytime

            # Ambient Sensors
            motion_base_lambda = 0.5 * activity_level * params["motion_lambda_scale"]
            motion_bathroom_lambda = motion_base_lambda * (3.0 if uti_active else 1.0)
            
            record = {
                "timestamp": timestamp,
                "patient_id": patient_id,
                "archetype": archetype_name,
                "motion_bedroom": np.random.poisson(motion_base_lambda),
                "motion_bathroom": np.random.poisson(motion_bathroom_lambda),
                "motion_kitchen": np.random.poisson(motion_base_lambda * 1.2),
                "motion_lounge": np.random.poisson(motion_base_lambda * 1.5),
                "motion_hallway": np.random.poisson(motion_base_lambda * 0.8),
                "temperature_celsius": 21 + 2 * np.sin((hour - 8) * np.pi / 12) + np.random.normal(0, 0.5)
            }

            # Door Sensors (simplified logic)
            record["door_front"] = 1 if activity_level > 0.2 and np.random.rand() < 0.01 else 0
            record["door_back"] = 1 if activity_level > 0.2 and np.random.rand() < 0.005 else 0
            record["door_fridge"] = 1 if record["motion_kitchen"] > 0 and np.random.rand() < 0.1 else 0
            record["door_bathroom"] = 1 if record["motion_bathroom"] > 0 and np.random.rand() < 0.4 else 0

            # Wearable Data
            step_count = max(0, np.random.poisson(activity_level * 20 * params["step_scale"]))
            record["step_count"] = step_count
            base_hr = np.random.normal(75, 5)
            record["heart_rate_bpm"] = base_hr + (step_count / 10) + np.random.normal(0, 2)

            # Sleep Metrics (constant for the day)
            record["sleep_total_duration_m"] = tst
            record["sleep_efficiency"] = sleep_efficiency
            record["sleep_waso_m"] = waso
            record["sleep_hr_mean"] = sleep_hr_mean
            record["sleep_rr_mean"] = sleep_rr_mean

            # --- Target Labels Generation ---
            
            # Agitation Label
            sundown_effect = params["agitation_sundown_factor"] if 16 <= hour <= 20 else 1.0
            agitation_logit = -5.0 + (waso * params["agitation_sleep_factor"]) + np.log(sundown_effect) + (2.0 if uti_active else 0.0)
            agitation_prob = logistic(agitation_logit)
            record["agitation_label"] = 1 if np.random.rand() < agitation_prob else 0
            if record["agitation_label"] == 1:
                record["heart_rate_bpm"] += np.random.uniform(10, 25) # HR spike during agitation

            # Wandering Label
            is_night_wandering_time = 1 <= hour <= 5
            record["wandering_label"] = 1 if is_night_wandering_time and record["door_front"] == 1 and np.random.rand() < params["wandering_prob"] else 0

            # Fall Label
            base_fall_prob = 0.00005 * params["fall_prob_scale"]
            fall_risk_multiplier = 3.0 if is_night_wandering_time and record["motion_bathroom"] > 0 else 1.0
            record["fall_detected"] = 1 if np.random.rand() < (base_fall_prob * fall_risk_multiplier) else 0

            patient_day_data.append(record)

    all_patient_data.extend(patient_day_data)

# --- Finalize Dataset ---
df = pd.DataFrame(all_patient_data)

# Reorder columns to match the report's data dictionary
column_order = [
    'timestamp', 'patient_id', 'archetype',
    'motion_bedroom', 'motion_bathroom', 'motion_kitchen', 'motion_lounge', 'motion_hallway',
    'door_front', 'door_back', 'door_fridge', 'door_bathroom',
    'heart_rate_bpm', 'step_count', 'temperature_celsius',
    'sleep_total_duration_m', 'sleep_efficiency', 'sleep_waso_m', 'sleep_hr_mean', 'sleep_rr_mean',
    'agitation_label', 'wandering_label', 'fall_detected'
]
df = df[column_order]

# Save to CSV
output_filename = 'dementia_care_synthetic_dataset_20k.csv'
df.to_csv(output_filename, index=False)

print(f"\nDataset generation complete.")
print(f"Total rows generated: {len(df)}")
print(f"Dataset saved to '{output_filename}'")