import pandas as pd
import joblib
from datetime import datetime, timedelta
from predictor import BPPredictor # Uses your new class

MODEL_PATH = '../models/lgbm_predictor.pkl'

def predict_cli():
    print("--- 🩺 Revival AI CLI ---")
    try:
        predictor = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print("❌ Model not found! Run 'python src/train_new.py' first.")
        return

    # Simulate inputs for a quick test
    print("🔮 Predicting for tomorrow (with avg stress/sleep)...")
    
    # Create a dummy context (you can make this interactive input if you want)
    context = {
        'age': 55, 'is_diabetic': 1, 'is_on_medication': 1,
        'stress_level': 50, 'sleep_minutes': 420,
        'heart_rate': 72, 'steps': 0
    }
    
    # Predict for 24 hours
    res = predictor.predict_future(hours=24, patient_context=context)
    
    print("\n📊 Forecast Summary:")
    print(f"   Max BP: {int(res['systolic'].max())}/{int(res['diastolic'].max())}")
    print(f"   Min BP: {int(res['systolic'].min())}/{int(res['diastolic'].min())}")
    print("-------------------------")

if __name__ == "__main__":
    predict_cli()