import pandas as pd
import joblib
from datetime import datetime

# CONFIGURATION
MODEL_DIR = '../models/'

def load_models():
    try:
        sys = joblib.load(f'{MODEL_DIR}systolic_model.pkl')
        dia = joblib.load(f'{MODEL_DIR}diastolic_model.pkl')
        risk = joblib.load(f'{MODEL_DIR}risk_model.pkl')
        return sys, dia, risk
    except FileNotFoundError:
        print("❌ Error: Models not found! Run 'train.py' first.")
        return None, None, None

def predict_future(patient_data, target_date_str):
    model_sys, model_dia, model_risk = load_models()
    if not model_sys: return

    # 1. Parse the Future Date
    target_date = pd.to_datetime(target_date_str)
    day_of_week = target_date.dayofweek
    month = target_date.month
    is_weekend = 1 if day_of_week >= 5 else 0

    # 2. Prepare Input Data (Must match training features exactly)
    # [Age, Diabetic, Meds, AvgSys, AvgDia, Volatility, Stress, Sleep, Day, Month, Weekend]
    input_vector = [[
        patient_data['age'],
        patient_data['is_diabetic'],
        patient_data['is_on_medication'],
        patient_data['current_avg_sys'],    # From history
        patient_data['current_avg_dia'],    # From history
        patient_data['volatility'],         # From history
        patient_data['stress_level'],       # From history
        patient_data['sleep_minutes'],      # From history
        day_of_week,
        month,
        is_weekend
    ]]

    # 3. Predict
    pred_sys = model_sys.predict(input_vector)[0]
    pred_dia = model_dia.predict(input_vector)[0]
    pred_risk = model_risk.predict(input_vector)[0]

    # 4. Display Result
    print(f"\n🔮 PREDICTION REPORT for {target_date.strftime('%A, %b %d, %Y')}")
    print("=" * 40)
    print(f"Expected BP:   {int(pred_sys)} / {int(pred_dia)} mmHg")
    
    if pred_risk > 0.6:
        print(f"Risk Status:   ⚠️ HIGH RISK ({pred_risk:.1%} probability)")
        print("Suggestion:    Alert Patient to check BP immediately.")
    else:
        print(f"Risk Status:   ✅ STABLE ({pred_risk:.1%} probability)")
    print("=" * 40)

# --- SIMULATION AREA ---
if __name__ == "__main__":
    # Example: Patient "John" (Fetched from DB usually, here manually entered)
    patient_john = {
        'age': 55,
        'is_diabetic': 1,           # Yes
        'is_on_medication': 1,      # Yes
        'current_avg_sys': 138,     # Trending high
        'current_avg_dia': 88,
        'volatility': 12.5,         # Unstable BP
        'stress_level': 75,         # High Stress
        'sleep_minutes': 300        # 5 hours sleep
    }

    # Ask user for a date
    print("\n--- Hypertension Forecaster ---")
    user_date = input("Enter a date to predict (YYYY-MM-DD): ")
    
    predict_future(patient_john, user_date)