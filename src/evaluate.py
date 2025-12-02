import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error
from predictor import BPPredictor
# Reuse the robust fetcher
from train_new import fetch_and_merge_data 

def evaluate():
    print("1. 🔌 Fetching Multi-Source Data...")
    df = fetch_and_merge_data(patient_id=132)
    
    print("2. 🧹 Preparing Data...")
    # Resample to Hourly (Same logic as training)
    df_clean = df.set_index('timestamp')
    cleaned_df = df_clean.resample('h').agg({
        'systolic': 'mean', 'diastolic': 'mean',
        'heart_rate': 'mean', 'steps': 'sum', 'stress_level': 'mean',
        'sleep_minutes': 'max', 'age': 'max', 
        'is_diabetic': 'max', 'is_on_medication': 'max'
    }).interpolate(limit=24).dropna().reset_index()
    
    # Split
    split_idx = int(len(cleaned_df) * 0.80)
    train_df = cleaned_df.iloc[:split_idx].copy()
    test_df = cleaned_df.iloc[split_idx:].copy()
    
    print(f"   Training on {len(train_df)} | Testing on {len(test_df)}")

    # Train
    print("3. 🧠 Training Evaluation Model (LightGBM)...")
    predictor = BPPredictor(algorithm='lightgbm')
    predictor.train(train_df)

    # Predict
    print("4. 🔮 Predicting...")
    # Create features for test set
    test_feat = predictor._create_features(test_df)
    X_test = test_feat[predictor.feature_cols]
    
    pred_sys = predictor.models_sys['mid'].predict(X_test)
    pred_dia = predictor.models_dia['mid'].predict(X_test)

    # Metrics
    mae_sys = mean_absolute_error(test_df['systolic'], pred_sys)
    mae_dia = mean_absolute_error(test_df['diastolic'], pred_dia)
    
    print("\n" + "="*40)
    print("📊 ACCURACY REPORT")
    print("="*40)
    print(f"Systolic Error:  +/- {mae_sys:.2f} mmHg")
    print(f"Diastolic Error: +/- {mae_dia:.2f} mmHg")
    print("="*40)

if __name__ == "__main__":
    evaluate()