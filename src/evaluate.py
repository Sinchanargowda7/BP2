import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error
from preprocessor import BPPreprocessor
from predictor import BPPredictor
# We reuse the robust data fetcher we already built
from train_new import fetch_and_merge_data 

def evaluate():
    print("1. 🔌 Fetching Multi-Source Data...")
    # 1. Fetch the complete dataset (BP + Heart Rate + Activity + Stress + Sleep)
    df = fetch_and_merge_data(patient_id=132)
    
    print("2. 🧹 Preparing & Resampling...")
    # 2. Resample to Hourly (Same logic as training)
    # We must do this manually here to ensure we keep all columns
    df_clean = df.set_index('timestamp')
    cleaned_df = df_clean.resample('h').agg({
        'systolic': 'mean',
        'diastolic': 'mean',
        'heart_rate': 'mean',
        'steps': 'sum',
        'stress_level': 'mean',
        'sleep_minutes': 'max',
        'age': 'max',
        'is_diabetic': 'max',
        'is_on_medication': 'max'
    })
    
    # Fill gaps
    cleaned_df = cleaned_df.interpolate(limit=24).dropna().reset_index()
    
    # 3. Train/Test Split (Time-based)
    # Hide the last 20% of data to test the model
    split_idx = int(len(cleaned_df) * 0.80)
    train_df = cleaned_df.iloc[:split_idx].copy()
    test_df = cleaned_df.iloc[split_idx:].copy()
    
    print(f"   Training on {len(train_df)} records (Jan - Oct)")
    print(f"   Testing on {len(test_df)} records (Nov - Dec)")

    # 4. Train Model on ONLY the Training set
    print("3. 🧠 Training Evaluation Model (LightGBM)...")
    # Using 'lightgbm' specifically to test the main logic
    predictor = BPPredictor(algorithm='lightgbm')
    predictor.train(train_df)

    # 5. Predict on the Test set
    print("4. 🔮 Predicting the 'Hidden' Data...")
    
    # Generate the full feature set (11 features) for the test data
    test_feat = predictor._create_features(test_df)
    X_test = test_feat[predictor.feature_cols]
    
    # Get Predictions (using the Median model for accuracy check)
    pred_sys = predictor.models_sys['mid'].predict(X_test)
    pred_dia = predictor.models_dia['mid'].predict(X_test)

    # 6. Calculate Error Metrics
    mae_sys = mean_absolute_error(test_df['systolic'], pred_sys)
    mae_dia = mean_absolute_error(test_df['diastolic'], pred_dia)
    
    print("\n" + "="*40)
    print("📊 ACCURACY REPORT (Context-Aware)")
    print("="*40)
    print(f"Systolic Error (MAE):  +/- {mae_sys:.2f} mmHg")
    print(f"Diastolic Error (MAE): +/- {mae_dia:.2f} mmHg")
    print("-" * 40)
    
    if mae_sys < 5:
        print("🏆 Verdict: WORLD CLASS (< 5 mmHg)")
    elif mae_sys < 10:
        print("✅ Verdict: EXCELLENT (< 10 mmHg)")
    elif mae_sys < 15:
        print("⚠️ Verdict: GOOD (Standard variability)")
    else:
        print("❌ Verdict: POOR (Needs more data)")
    print("="*40)

if __name__ == "__main__":
    evaluate()