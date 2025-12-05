import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor # <--- NEW
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import warnings
import os

# --- IMPORT PROPHET ---
try:
    from prophet import Prophet
except ImportError:
    Prophet = None

# --- IMPORT TENSORFLOW (LSTM) ---
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.callbacks import EarlyStopping
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # Quiet TensorFlow

class OffsetModel:
    def __init__(self, model, offset):
        self.model = model
        self.offset = offset
    def predict(self, X):
        return self.model.predict(X) + self.offset

# Custom Wrapper to make Keras Pickle-able with Joblib
class LSTMWrapper:
    def __init__(self, input_shape):
        self.input_dim = input_shape
        self.model = None
        self.weights = None
        
    def _build_model(self):
        model = Sequential([
            Input(shape=(1, self.input_dim)),
            LSTM(50, activation='relu', return_sequences=False),
            Dropout(0.2),
            Dense(20, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def fit(self, X, y):
        # Reshape for LSTM: (samples, time_steps, features)
        X_reshaped = X.reshape((X.shape[0], 1, X.shape[1]))
        self.model = self._build_model()
        
        early_stop = EarlyStopping(monitor='loss', patience=5)
        self.model.fit(X_reshaped, y, epochs=50, batch_size=32, verbose=0, callbacks=[early_stop])
        self.weights = self.model.get_weights() # Save weights for pickling
        
    def predict(self, X):
        if self.model is None:
            self.model = self._build_model()
            self.model.set_weights(self.weights)
            
        X_reshaped = X.reshape((X.shape[0], 1, X.shape[1]))
        preds = self.model.predict(X_reshaped, verbose=0)
        return preds.flatten()
        
    def __getstate__(self):
        # When pickling, only save weights, not the complex TF object
        return {'input_dim': self.input_dim, 'weights': self.weights}
    
    def __setstate__(self, state):
        self.input_dim = state['input_dim']
        self.weights = state['weights']
        self.model = None # Model will rebuild on first predict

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
            'heart_rate', 'steps',
            'bp_last_24h_avg'
        ]
        
    def _create_features(self, df):
        df = df.copy()
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['day_of_month'] = df['timestamp'].dt.day
        
        if 'systolic' in df.columns:
            df['bp_last_24h_avg'] = df['systolic'].rolling(window=24, min_periods=1).mean().shift(1)
            df['bp_last_24h_avg'] = df['bp_last_24h_avg'].bfill()
            
        defaults = {'age': 55, 'is_diabetic': 0, 'is_on_medication': 0, 'stress_level': 50, 'sleep_minutes': 420, 'heart_rate': 72, 'steps': 0, 'bp_last_24h_avg': 120}
        for col, val in defaults.items():
            if col not in df.columns: df[col] = val
        return df

    def _train_prophet(self, df, target_col):
        if Prophet is None: raise ImportError("Pip install prophet first!")
        p_df = df.rename(columns={'timestamp': 'ds', target_col: 'y'})
        m = Prophet(daily_seasonality=True, yearly_seasonality=False, weekly_seasonality=True)
        for col in self.feature_cols: m.add_regressor(col)
        m.fit(p_df)
        return m

    def _train_standard_model(self, X, y, model_class, **kwargs):
        model = model_class(**kwargs)
        model.fit(X, y)
        preds = model.predict(X)
        residuals = y - preds
        std_dev = np.std(residuals)
        return {'mid': model, 'lower': OffsetModel(model, -1.96 * std_dev), 'upper': OffsetModel(model, 1.96 * std_dev)}

    def train(self, df):
        print(f"   Training {self.algorithm.upper()} Models...")
        df_feat = self._create_features(df)
        df_feat = df_feat.dropna(subset=['bp_last_24h_avg'])
        X = df_feat[self.feature_cols]
        self.last_timestamp = df['timestamp'].max()
        
        # 1. PROPHET
        if self.algorithm == 'prophet':
            self.models_sys['mid'] = self._train_prophet(df_feat, 'systolic')
            self.models_dia['mid'] = self._train_prophet(df_feat, 'diastolic')
            
        # 2. CATBOOST (New)
        elif self.algorithm == 'catboost':
            kwargs = {'iterations': 1000, 'learning_rate': 0.01, 'depth': 6, 'silent': True}
            self.models_sys = self._train_standard_model(X, df_feat['systolic'], CatBoostRegressor, **kwargs)
            self.models_dia = self._train_standard_model(X, df_feat['diastolic'], CatBoostRegressor, **kwargs)

        # 3. LSTM (New)
        elif self.algorithm == 'lstm':
            if not TF_AVAILABLE: raise ImportError("Pip install tensorflow first!")
            # Scale data for Neural Network
            X_sc = self.scaler_sys.fit_transform(X)
            
            # Train Systolic
            lstm_sys = LSTMWrapper(X.shape[1])
            lstm_sys.fit(X_sc, df_feat['systolic'].values)
            
            # Train Diastolic
            lstm_dia = LSTMWrapper(X.shape[1])
            lstm_dia.fit(X_sc, df_feat['diastolic'].values)
            
            # Calculate Residuals for Bands
            pred_sys = lstm_sys.predict(X_sc)
            std_sys = np.std(df_feat['systolic'] - pred_sys)
            
            pred_dia = lstm_dia.predict(X_sc)
            std_dia = np.std(df_feat['diastolic'] - pred_dia)
            
            self.models_sys = {'mid': lstm_sys, 'lower': OffsetModel(lstm_sys, -1.96*std_sys), 'upper': OffsetModel(lstm_sys, 1.96*std_sys)}
            self.models_dia = {'mid': lstm_dia, 'lower': OffsetModel(lstm_dia, -1.96*std_dia), 'upper': OffsetModel(lstm_dia, 1.96*std_dia)}

        # 4. LIGHTGBM
        elif self.algorithm == 'lightgbm':
            cat_features = ['hour', 'day_of_week', 'is_diabetic', 'is_on_medication']
            params = {'n_estimators': 1000, 'learning_rate': 0.01, 'num_leaves': 31, 'subsample': 0.8, 'colsample_bytree': 0.8, 'verbose': -1}
            for q, name in zip([0.05, 0.5, 0.95], ['lower', 'mid', 'upper']):
                m_sys = lgb.LGBMRegressor(objective='quantile', alpha=q, **params)
                m_sys.fit(X, df_feat['systolic'], categorical_feature=cat_features)
                self.models_sys[name] = m_sys
                m_dia = lgb.LGBMRegressor(objective='quantile', alpha=q, **params)
                m_dia.fit(X, df_feat['diastolic'], categorical_feature=cat_features)
                self.models_dia[name] = m_dia

        # 5. XGBOOST
        elif self.algorithm == 'xgboost':
            kwargs = {'n_estimators': 1000, 'learning_rate': 0.01, 'max_depth': 6, 'subsample': 0.8, 'colsample_bytree': 0.8, 'n_jobs': -1}
            self.models_sys = self._train_standard_model(X, df_feat['systolic'], xgb.XGBRegressor, **kwargs)
            self.models_dia = self._train_standard_model(X, df_feat['diastolic'], xgb.XGBRegressor, **kwargs)

        # 6. RANDOM FOREST
        elif self.algorithm == 'random_forest':
            kwargs = {'n_estimators': 500, 'min_samples_leaf': 2, 'n_jobs': -1}
            self.models_sys = self._train_standard_model(X, df_feat['systolic'], RandomForestRegressor, **kwargs)
            self.models_dia = self._train_standard_model(X, df_feat['diastolic'], RandomForestRegressor, **kwargs)

        # 7. RIDGE / KNN / SVR (Scaled Models)
        elif self.algorithm in ['ridge', 'knn', 'svr']:
            X_sc = self.scaler_sys.fit_transform(X)
            if self.algorithm == 'ridge':
                model_cls, kwargs = Ridge, {'alpha': 0.5}
            elif self.algorithm == 'knn':
                model_cls, kwargs = KNeighborsRegressor, {'n_neighbors': 5, 'weights': 'distance'}
            elif self.algorithm == 'svr':
                model_cls, kwargs = SVR, {'C': 10.0, 'epsilon': 0.01}
            
            self.models_sys = self._train_standard_model(X_sc, df_feat['systolic'], model_cls, **kwargs)
            self.models_dia = self._train_standard_model(X_sc, df_feat['diastolic'], model_cls, **kwargs)

        return True

    def predict_future(self, hours=24, patient_context=None, start_date=None):
        if not self.models_sys: raise ValueError("Train first!")
        if start_date: base_time = start_date
        else: base_time = self.last_timestamp

        future_dates = [base_time + timedelta(hours=x+1) for x in range(hours)]
        future_df = pd.DataFrame({'timestamp': future_dates})
        if patient_context:
            for col, val in patient_context.items(): future_df[col] = val
        
        future_feat = self._create_features(future_df)
        res = pd.DataFrame({'timestamp': future_dates})
        
        # PROPHET Logic
        if self.algorithm == 'prophet':
            p_future = future_feat.rename(columns={'timestamp': 'ds'})
            fcst_sys = self.models_sys['mid'].predict(p_future)
            res['systolic'] = fcst_sys['yhat']
            res['sys_lower'] = fcst_sys['yhat_lower']
            res['sys_upper'] = fcst_sys['yhat_upper']
            fcst_dia = self.models_dia['mid'].predict(p_future)
            res['diastolic'] = fcst_dia['yhat']
            res['dia_lower'] = fcst_dia['yhat_lower']
            res['dia_upper'] = fcst_dia['yhat_upper']
            return res

        # STANDARD Logic
        X = future_feat[self.feature_cols]
        if self.algorithm in ['ridge', 'knn', 'svr', 'lstm']:
            X = self.scaler_sys.transform(X)
            
        res['systolic'] = self.models_sys['mid'].predict(X)
        res['sys_lower'] = self.models_sys['lower'].predict(X)
        res['sys_upper'] = self.models_sys['upper'].predict(X)
        res['diastolic'] = self.models_dia['mid'].predict(X)
        res['dia_lower'] = self.models_dia['lower'].predict(X)
        res['dia_upper'] = self.models_dia['upper'].predict(X)
        return res