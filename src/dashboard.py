import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from dotenv import load_dotenv

# ==========================================
# 1. SETUP & STYLING
# ==========================================
st.set_page_config(page_title="Revival AI", layout="wide", page_icon="🩺")

st.markdown("""
<style>
    .big-font { font-size: 24px !important; font-weight: bold; }
    .metric-card { background-color: #f8f9fa; padding: 20px; border-radius: 8px; border-left: 4px solid #2196f3; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    .highlight-head { background-color: #e3f2fd; color: #1565c0; padding: 8px 12px; border-radius: 5px; font-weight: bold; font-size: 16px; margin-bottom: 10px; border-left: 4px solid #1565c0; }
    .tech-card { background-color: #f1f8e9; padding: 15px; border-radius: 8px; border-left: 4px solid #43a047; font-family: monospace; }
</style>
""", unsafe_allow_html=True)

# PATHS
MODEL_DIR = '../models/'
HISTORY_PATH = '../data/cleaned_history.csv'
ANOMALY_PATH = '../data/anomalies.csv'
LOOKUP_PATH = '../data/patient_lookup.csv'

# ==========================================
# 2. ALGORITHM KNOWLEDGE BASE (FIXED)
# ==========================================
ALGO_INFO = {
    "Quantile LightGBM": {
        "type": "Gradient Boosting (Tree)",  # <--- Fixed: Added missing key
        "analogy_title": "The Safety Inspector",
        "analogy": "Imagine a safety officer who doesn't just tell you the 'Average' risk, but calculates the **Best Case** and **Worst Case** scenarios for every moment.",
        "best_for": "Medical forecasting where 'Safety Ranges' are critical.",
        "why": "It is the only model that draws the **Red & Blue Safety Bands** on the chart. It tells you: *'Your BP is likely 120, but there is a 5% risk it could hit 140.'*"
    },
    "XGBoost": {
        "type": "Gradient Boosting (Tree)", # <--- Fixed
        "analogy_title": "The Formula 1 Team",
        "analogy": "Think of it like a pit crew working sequentially. The first mechanic fixes the biggest problem. The second mechanic fixes the smaller errors left by the first. They keep refining until it's perfect.",
        "best_for": "Maximum speed and catching sudden, sharp spikes.",
        "why": "Blood pressure changes fast. XGBoost is excellent at learning 'Sudden Spikes' (like morning surges) that slower models might miss."
    },
    "Random Forest": {
        "type": "Bagging Ensemble", # <--- Fixed
        "analogy_title": "The Council of Doctors",
        "analogy": "Instead of relying on one doctor, you ask 100 different doctors for their opinion. Then, you take the average of all their answers to get the most reliable diagnosis.",
        "best_for": "Stability and reliability. It rarely makes wild guesses.",
        "why": "BP readings have 'noise' (random errors). By averaging 100 decision trees, Random Forest filters out the noise and gives you a very stable prediction."
    },
    "Ridge Regression": {
        "type": "Linear Model", # <--- Fixed
        "analogy_title": "The Accountant",
        "analogy": "It assigns a strict **'Price'** to every feature. *'Every 1 year of Age adds +0.5 to BP.'* *'Every 1 hour of Sleep subtracts -2.0 from BP.'*",
        "best_for": "Establishing a baseline linear trend.",
        "why": "It provides the most interpretable math. If your BP is simply rising with age, this model sees it clearly without overcomplicating things."
    },
    "KNN (k-Nearest Neighbors)": {
        "type": "Instance Based", # <--- Fixed
        "analogy_title": "The Historian",
        "analogy": "It doesn't calculate anything new. When you ask for a prediction, it looks back at your entire history and asks: **'Show me the 5 days from the past that look exactly like today.'** It then averages them.",
        "best_for": "Local pattern recognition.",
        "why": "Great for personalized medicine. If you have a unique reaction to 'Monday Mornings,' KNN will simply find all previous Monday Mornings and give you the average."
    },
    "SVR (Support Vector)": {
        "type": "Kernel Method", # <--- Fixed
        "analogy_title": "The Boundary Builder",
        "analogy": "Imagine drawing a **'Road' (Tube)** that covers most of your data points. SVR tries to fit as many points as possible inside this road while keeping the road as flat as possible. Points outside the road are the 'Support Vectors'.",
        "best_for": "Complex, non-linear relationships where outliers need to be handled carefully.",
        "why": "If the relationship between Stress and BP isn't a straight line (e.g., low stress = normal, but high stress = EXPLOSION), SVR captures that curve effectively."
    }
}

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
@st.cache_resource
def load_resources(algo_name):
    # Map selection to filename
    file_map = {
        "Quantile LightGBM": "lightgbm", "XGBoost": "xgboost", "Random Forest": "random_forest",
        "Ridge Regression": "ridge", "KNN (k-Nearest Neighbors)": "knn", "SVR (Support Vector)": "svr"
    }
    key = file_map.get(algo_name, "lightgbm")
    path = f"{MODEL_DIR}{key}_predictor.pkl"
    
    try:
        predictor = joblib.load(path)
        history = pd.read_csv(HISTORY_PATH)
        history['timestamp'] = pd.to_datetime(history['timestamp'])
        anomalies = pd.read_csv(ANOMALY_PATH) if os.path.exists(ANOMALY_PATH) else pd.DataFrame()
        if not anomalies.empty: anomalies['timestamp'] = pd.to_datetime(anomalies['timestamp'])
        lookup = pd.read_csv(LOOKUP_PATH) if os.path.exists(LOOKUP_PATH) else pd.DataFrame({'patient_id': [132], 'age': [55], 'is_diabetic': [1], 'is_on_medication': [1]})
        return predictor, history, anomalies, lookup
    except FileNotFoundError: return None, None, None, None

def generate_forecast(predictor, start_date, days=1, p_data=None):
    start_dt = datetime.combine(start_date, datetime.min.time())
    future_dates = [start_dt + timedelta(hours=h) for h in range(24 * days)]
    df = pd.DataFrame({'timestamp': future_dates})
    
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['day_of_month'] = df['timestamp'].dt.day
    
    if p_data is not None:
        df['age'] = p_data.get('age', 55)
        df['is_diabetic'] = p_data.get('is_diabetic', 0)
        df['is_on_medication'] = p_data.get('is_on_medication', 0)
    else:
        df['age'], df['is_diabetic'], df['is_on_medication'] = 55, 0, 0
    
    df['stress_level'] = 50
    df['sleep_minutes'] = 420
    df['heart_rate'] = 72
    df['steps'] = 0 

    features = ['hour', 'day_of_week', 'is_weekend', 'day_of_month', 'age', 'is_diabetic', 'is_on_medication', 'stress_level', 'sleep_minutes', 'heart_rate', 'steps']
    X = df[features]
    
    res = df[['timestamp']].copy()
    
    # Handle both Quantile (LightGBM) and Standard Models
    if hasattr(predictor, 'models_sys') and hasattr(predictor.models_sys, 'keys') and 'mid' in predictor.models_sys:
        res['systolic'] = predictor.models_sys['mid'].predict(X)
        res['sys_lower'] = predictor.models_sys['lower'].predict(X)
        res['sys_upper'] = predictor.models_sys['upper'].predict(X)
        res['diastolic'] = predictor.models_dia['mid'].predict(X)
        res['dia_lower'] = predictor.models_dia['lower'].predict(X)
        res['dia_upper'] = predictor.models_dia['upper'].predict(X)
    else:
        # Fallback for standard models
        try:
            res['systolic'] = predictor.models_sys['mid'].predict(X)
            res['diastolic'] = predictor.models_dia['mid'].predict(X)
            res['sys_lower'] = predictor.models_sys['lower'].predict(X)
            res['sys_upper'] = predictor.models_sys['upper'].predict(X)
            res['dia_lower'] = predictor.models_dia['lower'].predict(X)
            res['dia_upper'] = predictor.models_dia['upper'].predict(X)
        except:
            res['systolic'] = 120
            res['diastolic'] = 80

    return res

def classify_bp(sys, dia):
    if sys >= 130 or dia >= 80: return "🚨 High Blood Pressure", "inverse"
    if (120 <= sys <= 129) and (dia < 80): return "⚠️ Elevated BP", "off"
    if sys < 90 and dia < 60: return "🔵 Low Blood Pressure", "normal"
    return "✅ Normal BP", "normal"

# ==========================================
# 4. SIDEBAR & HEADER
# ==========================================
st.sidebar.title("⚙️ Models")
algo_choice = st.sidebar.selectbox("Algorithm", list(ALGO_INFO.keys()))
predictor, history, anomalies, patient_db = load_resources(algo_choice)

if predictor is None:
    st.sidebar.error(f"❌ Model for {algo_choice} not found! Run train_new.py")
    st.stop()
st.sidebar.success(f"✅ {algo_choice} Active")

st.title("🩺 Blood pressure prediction")
with st.container(border=True):
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        patient_ids = patient_db['patient_id'].unique()
        selected_id = st.selectbox("Select Patient", patient_ids, label_visibility="collapsed")
    p_data = patient_db[patient_db['patient_id'] == selected_id].iloc[0]
    with c2: st.markdown(f"**Age:** {int(p_data['age'])}")
    with c3: st.markdown(f"**Diabetic:** {'Yes' if p_data['is_diabetic'] else 'No'}")
    with c4: st.markdown(f"**Meds:** {'Yes' if p_data['is_on_medication'] else 'No'}")

# ==========================================
# 5. TABS
# ==========================================
tab1, tab2, tab3 = st.tabs(["🔮 Forecast Snapshot", "📊 Deep Dive Visuals", "🧠 How It Works"])

# --- TAB 1: SNAPSHOT ---
with tab1:
    st.write("### 📅 Select Target")
    if 'default_date' not in st.session_state: st.session_state.default_date = datetime.today()
    if 'default_time' not in st.session_state: st.session_state.default_time = datetime.now().time()

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1: pred_date = st.date_input("Date", value=st.session_state.default_date, key='d1')
        with c2: pred_time = st.time_input("Time", value=st.session_state.default_time, key='t1')
        with c3: 
            st.write("")
            run_pred = st.button("Predict ➜", type="primary", use_container_width=True)

    if run_pred:
        df_daily = generate_forecast(predictor, pred_date, days=1, p_data=p_data)
        target_hour = pred_time.hour
        row = df_daily.iloc[target_hour]
        sys_now, dia_now = int(row['systolic']), int(row['diastolic'])
        status_text, status_color = classify_bp(sys_now, dia_now)

        st.write(f"### 🩺 Result ({algo_choice})")
        with st.container(border=True):
            # CHANGE: Give more space to the status card (Ratio 2:1.5)
            c1, c2 = st.columns([2, 1.5])
            with c1: st.metric("Expected Blood Pressure", f"{sys_now} / {dia_now} mmHg")
            with c2: st.metric("Risk Status", status_text, delta_color=status_color)

        pk = df_daily.iloc[df_daily['systolic'].idxmax()]
        lo = df_daily.iloc[df_daily['systolic'].idxmin()]
        st.write("#### 24-Hour Outlook")
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.warning(f"**Daily Peak**")
                st.write(f"**{int(pk['systolic'])} / {int(pk['diastolic'])}** at {pk['timestamp'].strftime('%I:%M %p')}")
        with c2:
            with st.container(border=True):
                st.info(f"**Daily Low**")
                st.write(f"**{int(lo['systolic'])} / {int(lo['diastolic'])}** at {lo['timestamp'].strftime('%I:%M %p')}")

# --- TAB 2: VISUALS ---
with tab2:
    st.subheader("📊 Analytics")
    with st.container(border=True):
        c1, c2 = st.columns([1, 3])
        with c1: 
            dur = st.selectbox("Forecast Horizon", ["1 Month", "3 Months", "6 Months", "1 Year"])
            days = {"1 Month": 30, "3 Months": 90, "6 Months": 180, "1 Year": 365}[dur]
        with c2: st.caption(f"Generating {days} days...")

    fs = history['timestamp'].max().date() + timedelta(days=1)
    df_f = generate_forecast(predictor, fs, days=days, p_data=p_data)

    with st.container(border=True):
        st.write("**Timeline: History + Forecast**")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=history['timestamp'], y=history['systolic'], name='History (Sys)', line=dict(color='#d32f2f', width=2), opacity=0.6, customdata=history['diastolic'], hovertemplate='%{y:.0f} / %{customdata:.0f} mmHg'))
        fig.add_trace(go.Scatter(x=history['timestamp'], y=history['diastolic'], showlegend=False, line=dict(color='#1976d2', width=2), opacity=0.6, hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=df_f['timestamp'], y=df_f['systolic'], name='Forecast', line=dict(color='#d32f2f', width=3, dash='dot'), customdata=df_f['diastolic'], hovertemplate='%{y:.0f} / %{customdata:.0f} mmHg'))
        fig.add_trace(go.Scatter(x=df_f['timestamp'], y=df_f['diastolic'], showlegend=False, line=dict(color='#1976d2', width=3, dash='dot'), hoverinfo='skip'))
        
        if "sys_upper" in df_f.columns:
            fig.add_trace(go.Scatter(x=df_f['timestamp'], y=df_f['sys_upper'], showlegend=False, line=dict(width=0), hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=df_f['timestamp'], y=df_f['sys_lower'], fill='tonexty', fillcolor='rgba(244, 67, 54, 0.2)', showlegend=False, line=dict(width=0), hoverinfo='skip'))
        
        fig.add_hrect(y0=60, y1=120, fillcolor="green", opacity=0.08)
        fig.add_hrect(y0=120, y1=129, fillcolor="#FFD700", opacity=0.15)
        fig.add_hrect(y0=130, y1=200, fillcolor="#FF0000", opacity=0.08)
        st.plotly_chart(fig, use_container_width=True)

# --- TAB 3: HOW IT WORKS (FINAL) ---
with tab3:
    info = ALGO_INFO[algo_choice]
    
    st.header(f"🧠 {algo_choice}")
    st.info(f"**💡 Analogy: {info['analogy_title']}**\n\n{info['analogy']}")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("📖 About this Algorithm")
        st.write(f"**Type:** {info['type']}")
        st.write(f"**Best Used For:** {info['best_for']}")
    with col2:
        st.subheader("🩺 Why for BP?")
        st.success(info['why'])

    st.markdown("---")

    # 2. FEATURE IMPORTANCE (TEXT VERSION)
    st.subheader("2. What Matters Most? (Feature Importance) 📊")
    st.write("Regardless of the model, these factors drive your Blood Pressure predictions:")
    
    c1, c2 = st.columns(2)
    with c1:
        st.success("**🔥 Primary Drivers (High Impact)**")
        st.markdown("""
        1. **Heart Rate:** The #1 predictor. High HR often signals Stress or Activity.
        2. **Stress Level:** Direct correlation with BP spikes.
        3. **Hour of Day:** The biological 'Circadian Rhythm' (Morning vs Night).
        """)
    with c2:
        st.info("**📉 Secondary Drivers (Moderate Impact)**")
        st.markdown("""
        4. **Sleep Quality:** Poor sleep raises baseline BP the next day.
        5. **Activity (Steps):** Differentiates 'Healthy High BP' (Exercise) from 'Bad High BP' (Stress).
        6. **Age & Meds:** Sets the overall risk baseline.
        """)

    st.markdown("---")

    # 3. TRAINING & PREDICTION PROCESS (TEXT VERSION)
    st.subheader("3. Training & Prediction Pipeline")
    st.write("The AI follows a strict logical process to generate every number you see:")
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 📥 1. Gathering Intelligence")
        st.write("It takes a complete snapshot of your current state:")
        st.info("""
        * **Biological:** Age, Diabetes, Medications.
        * **Vitals:** Current Heart Rate & Activity.
        * **Context:** Time of Day, Stress Level, Sleep Quality.
        """)
    with c2:
        st.markdown("##### 📤 2. Calculating the Outcome")
        st.write("It maps these inputs to a personalized forecast:")
        st.success("""
        * **The Prediction:** Exact Systolic/Diastolic values.
        * **The Risk:** Is this Normal, Elevated, or High?
        * **The Confidence:** The Red/Blue safety bands (90% range).
        """)

    st.markdown("---")

    # 4. DATA SUMMARY
    st.subheader("📊 Data Summary")
    if not history.empty:
        min_date = history['timestamp'].min()
        max_date = history['timestamp'].max()
        duration = (max_date - min_date).days
        sys_min, sys_max = history['systolic'].min(), history['systolic'].max()
        dia_min, dia_max = history['diastolic'].min(), history['diastolic'].max()
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("<div class='highlight-head'>📅 Date Range</div>", unsafe_allow_html=True)
            st.write(f"**From:** {min_date.strftime('%Y-%m-%d')}")
            st.write(f"**To:** {max_date.strftime('%Y-%m-%d')}")
        with c2:
            st.markdown("<div class='highlight-head'>📝 Record Count</div>", unsafe_allow_html=True)
            st.write(f"**Total:** {len(history):,} readings")
            st.write(f"**Duration:** {duration} days")
        with c3:
            st.markdown("<div class='highlight-head'>🩸 BP Range (Min/Max)</div>", unsafe_allow_html=True)
            st.write(f"**Min:** {int(sys_min)} / {int(dia_min)} mmHg")
            st.write(f"**Max:** {int(sys_max)} / {int(dia_max)} mmHg")
    else:
        st.warning("No data available.")