import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Helper to create "Upper/Lower" bands for standard models
class OffsetModel:
    def __init__(self, model, offset):
        self.model = model
        self.offset = offset
    def predict(self, X):
        return self.model.predict(X) + self.offset

class BPPredictor:
    def __init__(self, algorithm='lightgbm'):
        self.algorithm = algorithm
        self.models_sys = {}
        self.models_dia = {}
        self.last_timestamp = None
        self.scaler_sys = StandardScaler()
        self.scaler_dia = StandardScaler()
        
        # INPUTS
        self.feature_cols = [
            'hour', 'day_of_week', 'is_weekend', 'day_of_month',
            'age', 'is_diabetic', 'is_on_medication', 
            'stress_level', 'sleep_minutes',
            'heart_rate', 'steps'
        ]
        
    def _create_features(self, df):
        df = df.copy()
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['day_of_month'] = df['timestamp'].dt.day
        
        defaults = {'age': 55, 'is_diabetic': 0, 'is_on_medication': 0, 'stress_level': 50, 'sleep_minutes': 420, 'heart_rate': 72, 'steps': 0}
        for col, val in defaults.items():
            if col not in df.columns: df[col] = val
        return df

    def _train_standard_model(self, X, y, model_class, **kwargs):
        """Helper to train standard models and generate safety bands"""
        model = model_class(**kwargs)
        model.fit(X, y)
        preds = model.predict(X)
        
        # Calculate strict error margin (Standard Deviation)
        # We use 1.96 * StdDev to capture 95% of variability
        residuals = y - preds
        std_dev = np.std(residuals)
        
        return {
            'mid': model,
            'lower': OffsetModel(model, -1.96 * std_dev),
            'upper': OffsetModel(model, 1.96 * std_dev)
        }

    def train(self, df):
        print(f"   Training {self.algorithm.upper()} Models (High Precision)...")
        df_feat = self._create_features(df)
        X = df_feat[self.feature_cols]
        self.last_timestamp = df['timestamp'].max()
        
        # ---------------------------------------------------------
        # 1. LIGHTGBM (Quantile - The Gold Standard)
        # ---------------------------------------------------------
        if self.algorithm == 'lightgbm':
            cat_features = ['hour', 'day_of_week', 'is_diabetic', 'is_on_medication']
            params = {
                'n_estimators': 1000,      # High Power
                'learning_rate': 0.01,     # Slow & Careful
                'num_leaves': 31, 
                'subsample': 0.8,
                'colsample_bytree': 0.8
            }
            for q, name in zip([0.05, 0.5, 0.95], ['lower', 'mid', 'upper']):
                m_sys = lgb.LGBMRegressor(objective='quantile', alpha=q, **params)
                m_sys.fit(X, df['systolic'], categorical_feature=cat_features)
                self.models_sys[name] = m_sys
                
                m_dia = lgb.LGBMRegressor(objective='quantile', alpha=q, **params)
                m_dia.fit(X, df['diastolic'], categorical_feature=cat_features)
                self.models_dia[name] = m_dia

        # ---------------------------------------------------------
        # 2. XGBOOST (Gradient Boosting - Tuned)
        # ---------------------------------------------------------
        elif self.algorithm == 'xgboost':
            # Increased estimators to 1000 and lowered learning rate for precision
            kwargs = {
                'n_estimators': 1000, 
                'learning_rate': 0.01, 
                'max_depth': 6,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'n_jobs': -1
            }
            self.models_sys = self._train_standard_model(X, df['systolic'], xgb.XGBRegressor, **kwargs)
            self.models_dia = self._train_standard_model(X, df['diastolic'], xgb.XGBRegressor, **kwargs)

        # ---------------------------------------------------------
        # 3. RANDOM FOREST (Bagging - Tuned)
        # ---------------------------------------------------------
        elif self.algorithm == 'random_forest':
            # Increased trees to 500 for maximum stability
            kwargs = {'n_estimators': 500, 'min_samples_leaf': 2, 'n_jobs': -1}
            self.models_sys = self._train_standard_model(X, df['systolic'], RandomForestRegressor, **kwargs)
            self.models_dia = self._train_standard_model(X, df['diastolic'], RandomForestRegressor, **kwargs)

        # ---------------------------------------------------------
        # 4. RIDGE REGRESSION (Linear - Tuned)
        # ---------------------------------------------------------
        elif self.algorithm == 'ridge':
            # Lower alpha allows it to fit closer to the data (less smoothing)
            X_sc = self.scaler_sys.fit_transform(X)
            self.models_sys = self._train_standard_model(X_sc, df['systolic'], Ridge, alpha=0.5)
            self.models_dia = self._train_standard_model(X_sc, df['diastolic'], Ridge, alpha=0.5)

        # ---------------------------------------------------------
        # 5. KNN (Distance - Tuned)
        # ---------------------------------------------------------
        elif self.algorithm == 'knn':
            # Reduced neighbors to 5 to catch local spikes (less smoothing)
            X_sc = self.scaler_sys.fit_transform(X)
            self.models_sys = self._train_standard_model(X_sc, df['systolic'], KNeighborsRegressor, n_neighbors=5, weights='distance')
            self.models_dia = self._train_standard_model(X_sc, df['diastolic'], KNeighborsRegressor, n_neighbors=5, weights='distance')

        # ---------------------------------------------------------
        # 6. SVR (Curve Fitting - Tuned)
        # ---------------------------------------------------------
        elif self.algorithm == 'svr':
            X_sc = self.scaler_sys.fit_transform(X)
            # High C (10) forces it to respect outliers. Low epsilon (0.01) makes the tube tighter.
            self.models_sys = self._train_standard_model(X_sc, df['systolic'], SVR, C=10.0, epsilon=0.01)
            self.models_dia = self._train_standard_model(X_sc, df['diastolic'], SVR, C=10.0, epsilon=0.1)

        return True

    def predict_future(self, hours=24, patient_context=None, start_date=None):
        """
        Generates future predictions.
        start_date: (Optional) datetime object. If provided, forecasts start from here.
                    If None, forecasts start from the end of training data.
        """
        if not self.models_sys: raise ValueError("Train first!")
        
        # Determine start time for forecast
        if start_date:
            base_time = start_date
        else:
            base_time = self.last_timestamp

        # Generate timestamps
        future_dates = [base_time + timedelta(hours=x+1) for x in range(hours)]
        future_df = pd.DataFrame({'timestamp': future_dates})
        
        if patient_context:
            for col, val in patient_context.items(): future_df[col] = val
        
        future_feat = self._create_features(future_df)
        X = future_feat[self.feature_cols]
        
        # Scale if needed
        if self.algorithm in ['ridge', 'knn', 'svr']:
            X = self.scaler_sys.transform(X)
        
        res = pd.DataFrame({'timestamp': future_dates})
        res['systolic'] = self.models_sys['mid'].predict(X)
        res['sys_lower'] = self.models_sys['lower'].predict(X)
        res['sys_upper'] = self.models_sys['upper'].predict(X)
        res['diastolic'] = self.models_dia['mid'].predict(X)
        res['dia_lower'] = self.models_dia['lower'].predict(X)
        res['dia_upper'] = self.models_dia['upper'].predict(X)
        return res