import pandas as pd
import joblib
import mysql.connector
import os
import json
from sklearn.metrics import mean_absolute_error # Removed r2_score
from config import DB_CONFIG
from preprocessor import BPPreprocessor
from predictor import BPPredictor

def fetch_and_merge_data(patient_id=132):
    print("1. 🔌 Connecting to Database...")
    conn = mysql.connector.connect(**DB_CONFIG)
    
    # 1. FETCH BP
    query_bp = f"""
    SELECT bp.timestamp, bp.systolic, bp.diastolic, bp.patient_id,
           p.age, p.is_diabetic, p.is_on_medication
    FROM blood_pressure_readings bp
    JOIN patient_details p ON bp.patient_id = p.patient_id
    WHERE bp.patient_id = {patient_id} ORDER BY bp.timestamp
    """
    df_bp = pd.read_sql(query_bp, conn)
    df_bp['timestamp'] = pd.to_datetime(df_bp['timestamp'])
    
    # 2. FETCH OTHERS (Simplified merge logic)
    try: df_hr = pd.read_sql(f"SELECT timestamp, heart_rate FROM heart_rate_readings WHERE patient_id = {patient_id}", conn); df_hr['timestamp'] = pd.to_datetime(df_hr['timestamp'])
    except: df_hr = pd.DataFrame(columns=['timestamp', 'heart_rate'])
    try: df_act = pd.read_sql(f"SELECT timestamp, steps FROM activity_readings WHERE patient_id = {patient_id}", conn); df_act['timestamp'] = pd.to_datetime(df_act['timestamp'])
    except: df_act = pd.DataFrame(columns=['timestamp', 'steps'])
    try: df_stress = pd.read_sql(f"SELECT timestamp, stress_level FROM stress_readings WHERE patient_id = {patient_id}", conn); df_stress['timestamp'] = pd.to_datetime(df_stress['timestamp'])
    except: df_stress = pd.DataFrame(columns=['timestamp', 'stress_level'])
    try: df_sleep = pd.read_sql(f"SELECT timestamp, sleep_minutes FROM sleep_readings_details WHERE patient_id = {patient_id}", conn); df_sleep['timestamp'] = pd.to_datetime(df_sleep['timestamp'])
    except: df_sleep = pd.DataFrame(columns=['timestamp', 'sleep_minutes'])
    conn.close()

    df_bp = df_bp.sort_values('timestamp')
    def merge_stream(main_df, other_df, col_name, default_val, tol='30min'):
        if not other_df.empty:
            other_df = other_df.sort_values('timestamp').drop_duplicates('timestamp')
            return pd.merge_asof(main_df, other_df, on='timestamp', direction='nearest', tolerance=pd.Timedelta(tol))
        main_df[col_name] = default_val
        return main_df

    df = merge_stream(df_bp, df_hr, 'heart_rate', 72, '15min')
    df = merge_stream(df, df_act, 'steps', 0, '60min')
    df = merge_stream(df, df_stress, 'stress_level', 50, '60min')
    if not df_sleep.empty:
        df_sleep = df_sleep.sort_values('timestamp').drop_duplicates('timestamp')
        df = pd.merge_asof(df, df_sleep, on='timestamp', direction='backward', tolerance=pd.Timedelta('24h'))
    else: df['sleep_minutes'] = 420
    
    return df.fillna({'heart_rate':72, 'steps':0, 'stress_level':50, 'sleep_minutes':420})

def main():
    df = fetch_and_merge_data()
    print("3. 🧹 Cleaning & Resampling...")
    
    preprocessor = BPPreprocessor()
    anomalies = preprocessor.detect_anomalies(df)
    cleaned_df = preprocessor.clean_data(df)
    
    # --- IMMEDIATE VERIFICATION IN MEMORY ---
    print("\n🔍 VERIFYING DATA IN MEMORY (Before Saving):")
    day_val = cleaned_df[cleaned_df['timestamp'].dt.hour.between(10, 18)]['systolic'].mean()
    night_val = cleaned_df[cleaned_df['timestamp'].dt.hour.between(1, 4)]['systolic'].mean()
    print(f"   Avg Day BP:   {day_val:.1f}")
    print(f"   Avg Night BP: {night_val:.1f}")
    
    # --- PREPARE METRICS ---
    print("\n📊 Calculating Performance Metrics (MAE Only)...")
    split_idx = int(len(cleaned_df) * 0.80)
    train_df_split = cleaned_df.iloc[:split_idx].copy()
    test_df_split = cleaned_df.iloc[split_idx:].copy()
    
    metrics_storage = {}

    algos = {
        "lightgbm": "Quantile LightGBM",
        "xgboost": "XGBoost",
        "random_forest": "Random Forest",
        "ridge": "Ridge Regression",
        "knn": "KNN",
        "svr": "SVR",
        "prophet": "Facebook Prophet",
        "catboost": "CatBoost", # <--- NEW
        "lstm": "Deep Learning (LSTM)" # <--- NEW
    }

    for algo_key, algo_name in algos.items():
        print(f"4. 🧠 Training {algo_name}...")
        
        # A. TEST RUN
        scorer = BPPredictor(algorithm=algo_key)
        scorer.train(train_df_split)
        test_feat = scorer._create_features(test_df_split).dropna(subset=['bp_last_24h_avg']) 
        
        if not test_feat.empty:
            X_test = test_feat[scorer.feature_cols]
            y_true = test_feat['systolic']
            
            if algo_key == 'prophet':
                p_test = test_feat.rename(columns={'timestamp': 'ds'})
                pred = scorer.models_sys['mid'].predict(p_test)['yhat']
            elif algo_key in ['ridge', 'knn', 'svr','lstm']:
                X_sc = scorer.scaler_sys.transform(X_test)
                pred = scorer.models_sys['mid'].predict(X_sc)
            else:
                pred = scorer.models_sys['mid'].predict(X_test)
            
            mae = mean_absolute_error(y_true, pred)
            metrics_storage[algo_key] = {'mae': round(mae, 1)}
            print(f"   -> Score: MAE={mae:.1f} mmHg") # Only showing MAE

        # B. FINAL TRAINING
        predictor = BPPredictor(algorithm=algo_key)
        predictor.train(cleaned_df)
        joblib.dump(predictor, f'../models/{algo_key}_predictor.pkl')

    # --- SAVE ---
    if not os.path.exists('data'): os.makedirs('data')
    with open('data/model_metrics.json', 'w') as f: json.dump(metrics_storage, f)
    cleaned_df.to_csv('data/cleaned_history.csv', index=False)
    anomalies.to_csv('data/anomalies.csv', index=False)
    print("\n✅ All Models Trained, Metrics Calculated & Saved!")

if __name__ == "__main__":
    main()