import pandas as pd
import joblib
import os
import sys
from datetime import datetime, timedelta

# Ensure we can import from src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from predictor import BPPredictor
from train_new import fetch_and_merge_data
from preprocessor import BPPreprocessor

# Check for model directory in current or parent folder
MODEL_DIR = 'models/' 
if not os.path.exists(MODEL_DIR): 
    MODEL_DIR = '../models/'

def predict_cli():
    print("\n--- 🩺 Revival AI: Command Line Interface ---")
    
    # 1. Select Model
    print("Available Models:")
    print("1. LightGBM (Default)")
    print("2. Facebook Prophet")
    print("3. XGBoost")
    print("4. CatBoost")
    print("5. Deep Learning (LSTM)")
    print("6. Ridge Regression")
    print("7. Random Forest")
    
    choice = input("\nSelect Model (1-7): ")
    
    algo_map = {
        '1': 'lightgbm', 
        '2': 'prophet', 
        '3': 'xgboost', 
        '4': 'catboost', 
        '5': 'lstm',
        '6': 'ridge',
        '7': 'random_forest'
    }
    algo = algo_map.get(choice, 'lightgbm')
    
    model_path = f"{MODEL_DIR}{algo}_predictor.pkl"
    
    # 2. Load Model
    try:
        predictor = joblib.load(model_path)
        print(f"✅ Loaded {algo.upper()} model.")
    except FileNotFoundError:
        print(f"❌ Model not found at {model_path}!")
        print("   Run 'python src/train_new.py' to train and save the models first.")
        return

    # 3. Fetch Live Data context
    print("🔌 Fetching live patient history (Patient 132)...")
    try:
        df = fetch_and_merge_data(patient_id=132)
    except Exception as e:
        print(f"❌ Database Error: {e}")
        return

    # 4. Process Data (Same logic as Dashboard)
    # This applies PCHIP Spline Interpolation to handle gaps correctly
    print("🧹 Processing data (Spline Curves)...")
    preprocessor = BPPreprocessor()
    cleaned_df = preprocessor.clean_data(df)
    
    if cleaned_df.empty:
        print("❌ Error: No valid data found after cleaning.")
        return

    # 5. Get Recent Context from Real Data
    # We grab the very last row to get the current "State" of the patient
    last_row = cleaned_df.iloc[-1]
    
    # Calculate trend from last 24 hours
    last_24h_avg = cleaned_df.tail(24)['systolic'].mean()
    
    context = {
        'age': int(last_row.get('age', 55)),
        'is_diabetic': int(last_row.get('is_diabetic', 0)),
        'is_on_medication': int(last_row.get('is_on_medication', 0)),
        'stress_level': int(last_row.get('stress_level', 50)),
        'sleep_minutes': int(last_row.get('sleep_minutes', 420)),
        'heart_rate': int(last_row.get('heart_rate', 72)),
        'steps': int(last_row.get('steps', 0)),
        'bp_last_24h_avg': last_24h_avg
    }
    
    print("\n📝 Current Context (from Database):")
    print(f"   Heart Rate: {context['heart_rate']} bpm")
    print(f"   Stress:     {context['stress_level']} / 100")
    print(f"   Sleep:      {context['sleep_minutes'] / 60:.1f} hrs")
    print(f"   Trend (24h):{int(last_24h_avg)} mmHg")
    
    # 6. Predict
    print("\n🔮 Predicting for next 24 hours...")
    try:
        res = predictor.predict_future(hours=24, patient_context=context)
        
        # 7. Show Summary
        peak = res.iloc[res['systolic'].idxmax()]
        low = res.iloc[res['systolic'].idxmin()]
        
        print("-" * 40)
        print(f"📈 Daily Peak: {int(peak['systolic'])}/{int(peak['diastolic'])} at {peak['timestamp'].strftime('%I:%M %p')}")
        print(f"📉 Daily Low:  {int(low['systolic'])}/{int(low['diastolic'])} at {low['timestamp'].strftime('%I:%M %p')}")
        print("-" * 40)
        
    except Exception as e:
        print(f"❌ Prediction Error: {e}")

if __name__ == "__main__":
    predict_cli()