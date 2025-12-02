import pandas as pd
import joblib
import mysql.connector
from config import DB_CONFIG
from preprocessor import BPPreprocessor
from predictor import BPPredictor

def fetch_and_merge_data(patient_id=132):
    # ... [SAME FETCH LOGIC AS BEFORE - OMITTED FOR BREVITY] ...
    # (Just copy the fetch_and_merge_data function from the previous step)
    # The key change is in main() below
    print("1. 🔌 Connecting to Database...")
    conn = mysql.connector.connect(**DB_CONFIG)
    
    # 1. FETCH BP & PATIENT DETAILS
    print("   Fetching Blood Pressure & Patient Details...")
    query_bp = f"""
    SELECT 
        bp.timestamp, bp.systolic, bp.diastolic, bp.patient_id,
        p.age, p.is_diabetic, p.is_on_medication
    FROM blood_pressure_readings bp
    JOIN patient_details p ON bp.patient_id = p.patient_id
    WHERE bp.patient_id = {patient_id}
    ORDER BY bp.timestamp
    """
    df_bp = pd.read_sql(query_bp, conn)
    df_bp['timestamp'] = pd.to_datetime(df_bp['timestamp'])
    
    # 2. FETCH HEART RATE
    try:
        query_hr = f"SELECT timestamp, heart_rate FROM heart_rate_readings WHERE patient_id = {patient_id} ORDER BY timestamp"
        df_hr = pd.read_sql(query_hr, conn)
        df_hr['timestamp'] = pd.to_datetime(df_hr['timestamp'])
    except:
        df_hr = pd.DataFrame(columns=['timestamp', 'heart_rate'])

    # 3. FETCH ACTIVITY
    try:
        query_act = f"SELECT timestamp, steps FROM activity_readings WHERE patient_id = {patient_id} ORDER BY timestamp"
        df_act = pd.read_sql(query_act, conn)
        df_act['timestamp'] = pd.to_datetime(df_act['timestamp'])
    except:
        df_act = pd.DataFrame(columns=['timestamp', 'steps'])

    # 4. FETCH STRESS
    try:
        query_stress = f"SELECT timestamp, stress_level FROM stress_readings WHERE patient_id = {patient_id} ORDER BY timestamp"
        df_stress = pd.read_sql(query_stress, conn)
        df_stress['timestamp'] = pd.to_datetime(df_stress['timestamp'])
    except:
        df_stress = pd.DataFrame(columns=['timestamp', 'stress_level'])

    # 5. FETCH SLEEP
    try:
        query_sleep = f"SELECT timestamp, sleep_minutes FROM sleep_readings_details WHERE patient_id = {patient_id} ORDER BY timestamp"
        df_sleep = pd.read_sql(query_sleep, conn)
        df_sleep['timestamp'] = pd.to_datetime(df_sleep['timestamp'])
    except:
        df_sleep = pd.DataFrame(columns=['timestamp', 'sleep_minutes'])
        
    conn.close()
    
    print("2. 🔗 Merging 5 Data Sources...")
    df_bp = df_bp.sort_values('timestamp')
    
    def merge_stream(main_df, other_df, col_name, default_val, tol='30min'):
        if not other_df.empty:
            other_df = other_df.sort_values('timestamp').drop_duplicates('timestamp')
            return pd.merge_asof(main_df, other_df, on='timestamp', direction='nearest', tolerance=pd.Timedelta(tol))
        main_df[col_name] = default_val
        return main_df

    df_merged = merge_stream(df_bp, df_hr, 'heart_rate', 72, '15min')
    df_merged = merge_stream(df_merged, df_act, 'steps', 0, '60min')
    df_merged = merge_stream(df_merged, df_stress, 'stress_level', 50, '60min')
    
    if not df_sleep.empty:
        df_sleep = df_sleep.sort_values('timestamp').drop_duplicates('timestamp')
        df_merged = pd.merge_asof(df_merged, df_sleep, on='timestamp', direction='backward', tolerance=pd.Timedelta('24h'))
    else:
        df_merged['sleep_minutes'] = 420

    df_merged = df_merged.fillna({'heart_rate':72, 'steps':0, 'stress_level':50, 'sleep_minutes':420})
    return df_merged

def main():
    df = fetch_and_merge_data()
    
    print("3. 🧹 Cleaning & Resampling...")
    preprocessor = BPPreprocessor()
    anomalies = preprocessor.detect_anomalies(df)
    
    df_clean = df.set_index('timestamp')
    cleaned_df = df_clean.resample('h').agg({
        'systolic': 'mean', 'diastolic': 'mean', 'heart_rate': 'mean',     
        'steps': 'sum', 'stress_level': 'mean', 'sleep_minutes': 'max',
        'age': 'max', 'is_diabetic': 'max', 'is_on_medication': 'max'
    }).interpolate(limit=24).dropna().reset_index()
    
    print(f"   Training on {len(cleaned_df)} hours...")

    # --- TRAIN ALL ALGORITHMS ---
    algos = {
        "lightgbm": "Quantile LightGBM",
        "xgboost": "XGBoost",
        "random_forest": "Random Forest",
        "ridge": "Ridge Regression",
        "knn": "KNN",
        "svr": "SVR"
    }

    for algo_key, algo_name in algos.items():
        print(f"4. 🧠 Training {algo_name}...")
        predictor = BPPredictor(algorithm=algo_key)
        predictor.train(cleaned_df)
        joblib.dump(predictor, f'../models/{algo_key}_predictor.pkl')

    cleaned_df.to_csv('../data/cleaned_history.csv', index=False)
    anomalies.to_csv('../data/anomalies.csv', index=False)
    print("✅ All 6 Models Trained & Saved!")

if __name__ == "__main__":
    main()