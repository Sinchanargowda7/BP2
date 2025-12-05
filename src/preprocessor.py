import pandas as pd
import numpy as np
from scipy import stats
from config import MIN_SYS, MAX_SYS, MIN_DIA, MAX_DIA, ANOMALY_STD_THRESHOLD

class BPPreprocessor:
    def __init__(self):
        self.anomalies = None
        self.cleaned_data = None

    def detect_anomalies(self, df):
        """
        Detects anomalies: Sensor Errors, Statistical Outliers, Sudden Spikes
        """
        anomalies = pd.DataFrame()
        
        # 1. Sensor Errors
        sys_errors = (df['systolic'] < MIN_SYS) | (df['systolic'] > MAX_SYS)
        dia_errors = (df['diastolic'] < MIN_DIA) | (df['diastolic'] > MAX_DIA)
        sensor_mask = sys_errors | dia_errors
        
        # 2. Statistical Outliers (Z-Score)
        z_sys = np.abs(stats.zscore(df['systolic'].fillna(df['systolic'].mean())))
        z_dia = np.abs(stats.zscore(df['diastolic'].fillna(df['diastolic'].mean())))
        
        stat_outliers = pd.Series(
            (z_sys > ANOMALY_STD_THRESHOLD) | (z_dia > ANOMALY_STD_THRESHOLD),
            index=df.index
        )

        # 3. Sudden Spikes
        time_diff = df['timestamp'].diff().dt.total_seconds() / 60
        time_diff = time_diff.replace(0, np.nan) 
        sys_change = df['systolic'].diff().abs() / time_diff
        sudden_spikes = sys_change > 3.0 

        # Combine
        mask = sensor_mask | stat_outliers | sudden_spikes
        
        anomalies = df[mask].copy()
        anomalies['type'] = 'Unknown'
        
        if not anomalies.empty:
            anomalies.loc[sensor_mask.loc[anomalies.index], 'type'] = 'Sensor Error'
            anomalies.loc[stat_outliers.loc[anomalies.index], 'type'] = 'Statistical Outlier'
            anomalies.loc[sudden_spikes.loc[anomalies.index], 'type'] = 'Sudden Spike'
        
        self.anomalies = anomalies
        return anomalies

    def clean_data(self, df):
        print("\n--- 🛠️ PREPROCESSOR: REAL DATA MODE (Smooth Curves) ---")
        df = df.copy()
        
        # Filter valid range
        mask = (df['systolic'].between(MIN_SYS, MAX_SYS)) & \
               (df['diastolic'].between(MIN_DIA, MAX_DIA))
        df = df[mask]
        
        df = df.set_index('timestamp')
        
        # Resample to Hourly
        cleaned = df.resample('h').agg({
            'systolic': 'mean',
            'diastolic': 'mean',
            'patient_id': 'first'
        })
        
        # 1. Forward Fill Patient ID (Crucial to prevent dropping rows)
        cleaned['patient_id'] = cleaned['patient_id'].ffill()
        
        # 2. Interpolate with PCHIP (Smooth Curve)
        # This draws a curved line between points instead of a straight one.
        # It handles 'Night Gaps' by following the momentum of your evening data.
        print("   -> Applying PCHIP Spline Interpolation (Natural biological curve)...")
        cleaned['systolic'] = cleaned['systolic'].interpolate(method='pchip', limit=24)
        cleaned['diastolic'] = cleaned['diastolic'].interpolate(method='pchip', limit=24)
        
        # 3. Final Cleanup
        final_df = cleaned.dropna().reset_index()
        print(f"   -> Final Output: {len(final_df)} rows ready for training.")
        print("----------------------------------------------------------\n")
        
        self.cleaned_data = final_df
        return self.cleaned_data