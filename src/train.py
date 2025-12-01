import mysql.connector
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
import joblib
import os
import sys
import warnings

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# ==========================================
# 1. CONFIGURATION
# ==========================================
DB_CONFIG = {
    'host': 'revival365ai-db.chisukc6ague.ap-south-1.rds.amazonaws.com',
    'user': 'admin',
    'password': 'MvqHf1QnpP1F1UqT57Pr',  # <--- UPDATE THIS
    'database': 'revival'
}

MODEL_DIR = '../models/'
DATA_DIR = '../data/'
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ==========================================
# 2. DATA EXTRACTION
# ==========================================
def get_data_from_db():
    print("🔌 Connecting to Revival Database...")
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
    except mysql.connector.Error as err:
        print(f"❌ Error connecting to DB: {err}")
        sys.exit(1)
    
    query = """
    SELECT 
        bp.patient_id, bp.timestamp,
        bp.systolic as target_sys, bp.diastolic as target_dia,
        p.age, p.is_diabetic, p.is_on_medication
    FROM blood_pressure_readings bp
    JOIN patient_details p ON bp.patient_id = p.patient_id
    ORDER BY bp.patient_id, bp.timestamp ASC
    """
    
    warnings.filterwarnings('ignore')
    df = pd.read_sql(query, conn)
    conn.close()
    return df

# ==========================================
# 3. TRAINING ENGINE
# ==========================================
def train_models():
    # A. Load & Process
    df = get_data_from_db()
    print("⚙️ Engineering Features...")
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    
    # Lag Features
    df['recent_sys'] = df.groupby('patient_id')['target_sys'].shift(1).rolling(3).mean()
    df['recent_dia'] = df.groupby('patient_id')['target_dia'].shift(1).rolling(3).mean()
    
    df = df.dropna()
    
    features = ['age', 'is_diabetic', 'is_on_medication', 'recent_sys', 'recent_dia', 'hour', 'day_of_week', 'month']
    
    # B. Split Data
    X = df[features]
    y_sys = df['target_sys']
    y_dia = df['target_dia']
    
    X_train, X_test, y_s_tr, y_s_te, y_d_tr, y_d_te = train_test_split(
        X, y_sys, y_dia, test_size=0.2, random_state=42
    )

    print(f"🧠 Training on {len(X_train)} records...")

    # ==========================================
    # C. TRAIN THE "BIG THREE" ALGORITHMS
    # ==========================================
    algorithms = {
        'lightgbm': {
            'sys': lgb.LGBMRegressor(n_estimators=100),
            'dia': lgb.LGBMRegressor(n_estimators=100),
        },
        'xgboost': {
            'sys': xgb.XGBRegressor(n_estimators=100),
            'dia': xgb.XGBRegressor(n_estimators=100),
        },
        'random_forest': {
            'sys': RandomForestRegressor(n_estimators=50, n_jobs=-1),
            'dia': RandomForestRegressor(n_estimators=50, n_jobs=-1),
        }
    }

    results = []

    for name, models in algorithms.items():
        print(f"🚀 Training {name.replace('_', ' ').upper()}...")
        
        # Train Systolic
        models['sys'].fit(X_train, y_s_tr)
        p_sys = models['sys'].predict(X_test)
        mae_sys = mean_absolute_error(y_s_te, p_sys)
        
        # Train Diastolic
        models['dia'].fit(X_train, y_d_tr)
        p_dia = models['dia'].predict(X_test)
        mae_dia = mean_absolute_error(y_d_te, p_dia)
        
        # Save Models
        joblib.dump(models['sys'], f'{MODEL_DIR}systolic_{name}.pkl')
        joblib.dump(models['dia'], f'{MODEL_DIR}diastolic_{name}.pkl')
        
        results.append({'Algorithm': name, 'Systolic Error': mae_sys, 'Diastolic Error': mae_dia})

    # Save Lookup Data
    patient_lookup = df.groupby('patient_id').last().reset_index()
    patient_lookup.to_csv(f'{DATA_DIR}patient_lookup.csv', index=False)

    # ==========================================
    # D. COMPARISON REPORT
    # ==========================================
    print("\n" + "="*50)
    print("🏆 LEADERBOARD (Who is the smartest?)")
    print("="*50)
    res_df = pd.DataFrame(results).sort_values(by='Systolic Error')
    print(res_df)
    print("="*50)
    print("✅ All models saved. Ready for Dashboard.")

if __name__ == "__main__":
    train_models()