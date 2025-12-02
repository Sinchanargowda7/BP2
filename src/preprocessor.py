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
        
        # 1. Sensor Errors (Returns Pandas Series -> Has index)
        sys_errors = (df['systolic'] < MIN_SYS) | (df['systolic'] > MAX_SYS)
        dia_errors = (df['diastolic'] < MIN_DIA) | (df['diastolic'] > MAX_DIA)
        sensor_mask = sys_errors | dia_errors
        
        # 2. Statistical Outliers (Z-Score)
        # FIX: zscore returns a numpy array, we must convert it to a Series with df.index
        z_sys = np.abs(stats.zscore(df['systolic'].fillna(df['systolic'].mean())))
        z_dia = np.abs(stats.zscore(df['diastolic'].fillna(df['diastolic'].mean())))
        
        # Create boolean Series explicitly aligned with the DataFrame index
        stat_outliers = pd.Series(
            (z_sys > ANOMALY_STD_THRESHOLD) | (z_dia > ANOMALY_STD_THRESHOLD),
            index=df.index
        )

        # 3. Sudden Spikes (Returns Pandas Series -> Has index)
        time_diff = df['timestamp'].diff().dt.total_seconds() / 60
        time_diff = time_diff.replace(0, np.nan) 
        sys_change = df['systolic'].diff().abs() / time_diff
        sudden_spikes = sys_change > 3.0 

        # Combine
        mask = sensor_mask | stat_outliers | sudden_spikes
        
        # Create anomalies dataframe
        anomalies = df[mask].copy()
        
        # Label types
        anomalies['type'] = 'Unknown'
        
        if not anomalies.empty:
            # Now all masks are Pandas Series, so .loc[anomalies.index] works safely
            anomalies.loc[sensor_mask.loc[anomalies.index], 'type'] = 'Sensor Error'
            anomalies.loc[stat_outliers.loc[anomalies.index], 'type'] = 'Statistical Outlier'
            anomalies.loc[sudden_spikes.loc[anomalies.index], 'type'] = 'Sudden Spike'
        
        self.anomalies = anomalies
        return anomalies

    def clean_data(self, df):
        """
        Resamples to hourly intervals, handling gaps
        """
        df = df.copy()
        mask = (df['systolic'].between(MIN_SYS, MAX_SYS)) & \
               (df['diastolic'].between(MIN_DIA, MAX_DIA))
        df = df[mask]
        
        df = df.set_index('timestamp')
        cleaned = df.resample('H').agg({
            'systolic': 'mean',
            'diastolic': 'mean',
            'patient_id': 'first'
        })
        
        cleaned['systolic'] = cleaned['systolic'].interpolate(limit=24)
        cleaned['diastolic'] = cleaned['diastolic'].interpolate(limit=24)
        
        self.cleaned_data = cleaned.dropna().reset_index()
        return self.cleaned_data