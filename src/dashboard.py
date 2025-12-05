import streamlit as st
import pandas as pd
import joblib
import os
import json
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta, time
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
HISTORY_PATH = 'data/cleaned_history.csv'
ANOMALY_PATH = 'data/anomalies.csv'
LOOKUP_PATH = '../data/patient_lookup.csv'
METRICS_PATH = 'data/model_metrics.json'

# ==========================================
# 2. ALGORITHM KNOWLEDGE BASE (Story Mode)
# ==========================================
ALGO_INFO = {
    "Facebook Prophet": {
        "type": "Additive Regression (Time Series)",
        "analogy_title": "The Weather Forecaster",
        "analogy": "Think of it like a weather forecaster for your Blood Pressure! It analyzes your history like a meteorologist studies weather patterns.",
        "best_for": "Capturing daily cycles (Morning Surge/Night Dipping).",
        "why": "It was built by Meta specifically for human-driven data. It handles 'Daily Seasonality' (like sleep cycles) better than almost any other model.",
        "how_it_works": """
        **How Does This Algorithm Work?**
        
        **Step 1: Finding the Trend**
        Looks at your BP over days/weeks to see if it's generally going up, down, or staying stable.
        * *Example:* "Your average was 130 last month and 128 this month → Downward Trend."
        
        **Step 2: Discovering Daily Patterns**
        Identifies what happens at different times of day.
        * *Example:* "Every morning around 8 AM, BP rises to ~135 (Morning Surge)."
        * *Example:* "Every night around 3 AM, BP drops to ~110 (Sleep Dip)."
        
        **Step 3: Finding Weekly Patterns**
        Notices differences between weekdays and weekends.
        * *Example:* "Saturday mornings show lower stress (~120) than Monday mornings (~140)."
        
        **Step 4: Making the Prediction**
        It combines **Trend + Daily Pattern + Weekly Pattern**.
        
        **Real Example with Your Data:**
        * **Input:** It is Tuesday at 8 AM.
        * **Prophet Sees:** Base (120) + Morning Spike (+10) - Improving Trend (-2).
        * **Prediction:** "Tomorrow at 8 AM will be **128 mmHg** (Confidence: 125-135)."
        """,
        "description": "Prophet decomposes time series data into trend, seasonality, and holidays. It is robust to missing data and shifts in the trend.",
        "prediction_usage": "We use it to capture your biological clock. It predicts that your BP will naturally rise when you wake up and fall when you sleep, regardless of stress."
    },
    
    "Quantile LightGBM": {
        "type": "Gradient Boosting (Tree)",
        "analogy_title": "The Safety Inspector",
        "analogy": "Think of it like a Safety Officer who doesn't just guess the 'Average', but strictly calculates the **Best Case** and **Worst Case** scenarios.",
        "best_for": "Medical forecasting where 'Safety Ranges' are critical.",
        "why": "It is the only model that draws the **Red & Blue Safety Bands** on the chart.",
        "how_it_works": """
        **How Does This Algorithm Work?**
        
        **Step 1: Assessing Variability**
        Instead of asking "What is the number?", it asks "How unstable is this patient?"
        
        **Step 2: Learning Extremes**
        It looks at your history of sudden spikes.
        * *Example:* "Most days you are 120, but when Stress > 80, you hit 150."
        
        **Step 3: Drawing the Zone**
        It calculates three separate lines: The Likely Value, The Safe Low, and The Safe High.
        
        **Real Example with Your Data:**
        * **Input:** Stress is high (80/100).
        * **LightGBM Sees:** High stress creates unpredictability.
        * **Prediction:** "Your BP will likely be **135**, but be careful—it could spike as high as **145** (Upper Safety Limit)."
        """,
        "description": "LightGBM is a gradient boosting framework that uses tree-based learning algorithms. It is designed to be distributed and efficient.",
        "prediction_usage": "We use it to predict the 'Safety Bands' on your chart, helping you visualize risk ranges."
    },

    "XGBoost": {
        "type": "Gradient Boosting (Tree)",
        "analogy_title": "The Correction Team",
        "analogy": "Think of it like a Pit Crew working sequentially. One mechanic fixes the biggest problem, the next fixes smaller errors, and so on.",
        "best_for": "Maximum speed and catching sudden, sharp spikes.",
        "why": "Blood pressure changes fast. XGBoost is excellent at learning 'Sudden Spikes' (like morning surges).",
        "how_it_works": """
        **How Does This Algorithm Work?**
        
        **Step 1: The Rough Draft**
        It makes a quick initial guess based on your age (e.g., 120).
        
        **Step 2: Finding the Error**
        It checks how wrong it was in similar past situations.
        * *Reality:* 130. *Error:* Missed by +10.
        
        **Step 3: The Fixer**
        It builds a specific "Mini-Model" just to fix that +10 error.
        
        **Real Example with Your Data:**
        * **Input:** Sudden Morning Spike.
        * **XGBoost Sees:** "My base guess (120) is too low for 8 AM. I need to add the 'Morning Corrector' (+10)."
        * **Prediction:** "Corrected prediction is **130 mmHg**."
        """,
        "description": "XGBoost is an optimized distributed gradient boosting library designed to be highly efficient, flexible and portable.",
        "prediction_usage": "We use it to catch sudden changes. If your BP spikes rapidly in 10 minutes, XGBoost is the best model to react to that speed."
    },

    "Random Forest": {
        "type": "Bagging Ensemble",
        "analogy_title": "The Council of Doctors",
        "analogy": "Think of it like asking 500 different doctors for their opinion, and then taking the average of all their answers.",
        "best_for": "Stability and reliability. It rarely makes wild guesses.",
        "why": "BP readings have 'noise' (random errors). Averaging 500 decisions filters out that noise.",
        "how_it_works": """
        **How Does This Algorithm Work?**
        
        **Step 1: Creating the Council**
        It creates 500 separate "Digital Doctors" (Decision Trees).
        
        **Step 2: Independent Analysis**
        Each doctor looks at a different part of your medical history.
        * *Dr. 1* focuses only on Sleep.
        * *Dr. 2* focuses only on Stress.
        
        **Step 3: The Vote**
        It asks all 500 doctors for a prediction and averages them.
        
        **Real Example with Your Data:**
        * **Input:** Sleep = Low, Stress = High.
        * **The Council Votes:** 200 trees say 120, 300 trees say 126.
        * **Prediction:** "The consensus average is **123.6 mmHg**."
        """,
        "description": "Random Forest is an ensemble learning method that operates by constructing a multitude of decision trees at training time.",
        "prediction_usage": "We use it for stability. If one sensor reading is glitchy, the other 499 trees will overrule it, giving you a smooth, reliable line."
    },

    "Ridge Regression": {
        "type": "Linear Model",
        "analogy_title": "The Accountant",
        "analogy": "Think of it like a strict Accountant who assigns a specific 'Price Tag' to every lifestyle choice you make.",
        "best_for": "Establishing a baseline linear trend.",
        "why": "It provides the most interpretable math. It shows exactly how much 'Cost' stress adds to your BP.",
        "how_it_works": """
        **How Does This Algorithm Work?**
        
        **Step 1: Assigning Prices**
        It calculates a weight for every factor based on your history.
        * *Stress:* Costs +0.5 BP per point.
        * *Sleep:* Saves -1.0 BP per hour.
        * *Age:* Adds +0.2 BP per year.
        
        **Step 2: Calculating the Bill**
        It creates a simple equation: Base + (Stress × 0.5) - (Sleep × 1.0).
        
        **Real Example with Your Data:**
        * **Input:** Stress 50, Sleep 6 hours.
        * **Calculation:** 110 (Base) + 25 (Stress) - 6 (Sleep) = 129.
        * **Prediction:** "Your calculated total is **129 mmHg**."
        """,
        "description": "Ridge Regression is a linear least squares with l2 regularization.",
        "prediction_usage": "We use it to find your 'Base Trend'. It ignores daily noise and tells us the general direction your health is moving."
    },

    "KNN (k-Nearest Neighbors)": {
        "type": "Instance Based",
        "analogy_title": "The Historian",
        "analogy": "Think of it like a Historian looking through your old diaries. It asks: **'When was the last time you felt exactly like this?'**",
        "best_for": "Personalized patterns and repeating habits.",
        "why": "Great for unique quirks. If 'Monday Mornings' always spike your BP, KNN finds those Mondays.",
        "how_it_works": """
        **How Does This Algorithm Work?**
        
        **Step 1: Plotting the Present**
        It looks at your current situation (Stress=50, HR=72).
        
        **Step 2: Searching the Archives**
        It scans your entire history to find the **5 past days** that look most similar to today.
        
        **Step 3: Repeating History**
        It averages the BP from those 5 past days.
        
        **Real Example with Your Data:**
        * **Input:** It's 3 PM and you are stressed.
        * **KNN Finds:** "On Jan 5th and Feb 12th, you were also stressed at 3 PM. Your BP was 135 then."
        * **Prediction:** "History is repeating. Prediction: **135 mmHg**."
        """,
        "description": "k-Nearest Neighbors is a non-parametric method used for regression.",
        "prediction_usage": "We use it for personalization. It doesn't use generic medical rules; it only uses *your* personal reactions from the past."
    },

    "SVR (Support Vector)": {
        "type": "Kernel Method",
        "analogy_title": "The Road Builder",
        "analogy": "Think of it like drawing a 'Road' through your data points. It tries to build a smooth highway that ignores the small bumps.",
        "best_for": "Complex curves and non-linear relationships.",
        "why": "Biological reactions aren't straight lines. SVR captures the curves.",
        "how_it_works": """
        **How Does This Algorithm Work?**
        
        **Step 1: The Tunnel**
        It fits a flexible "Tube" around your data points.
        
        **Step 2: Ignoring the Noise**
        If a reading is inside the tube, it ignores it as "normal fluctuation." It only cares about the main direction.
        
        **Step 3: The Curve**
        It draws the smoothest possible line through the center of that tube.
        
        **Real Example with Your Data:**
        * **Input:** Your BP is fluctuating wildly (120, 125, 118, 122).
        * **SVR Sees:** "These are just bumps in the road. The main highway is straight."
        * **Prediction:** "Smoothing out the bumps, the value is **121 mmHg**."
        """,
        "description": "Support Vector Regression (SVR) uses kernel tricks to map data into higher dimensions.",
        "prediction_usage": "We use it to model the 'Elasticity' of your arteries. It fits a smooth biological curve to your data rather than a robotic straight line."
    },

    "CatBoost": {
        "type": "Gradient Boosting (Categorical)",
        "analogy_title": "The Specialized Surgeon",
        "analogy": "Think of it like a Surgeon with specialized tools. It handles complicated labels (like 'Diabetic: Yes/No') perfectly without getting confused.",
        "best_for": "Mixed Data Types & Stability.",
        "why": "It creates very balanced, symmetric trees that are less likely to make mistakes on small datasets.",
        "how_it_works": """
        **How Does This Algorithm Work?**
        
        **Step 1: Organizing the Patient**
        It sorts your history in strict time order (Yesterday -> Today) to learn cause-and-effect.
        
        **Step 2: Understanding Labels**
        It natively understands categories. It knows "Diabetic" is a condition, not a number.
        
        **Step 3: Balanced Decisions**
        It makes symmetric decisions (if Yes do X, if No do Y), leading to a very stable prediction.
        
        **Real Example with Your Data:**
        * **Input:** Diabetic=Yes, Meds=No.
        * **CatBoost Sees:** "Patients with this specific profile usually trend higher."
        * **Prediction:** "Stable prediction based on profile: **138 mmHg**."
        """,
        "description": "CatBoost is a high-performance library for gradient boosting on decision trees.",
        "prediction_usage": "We use it for high-fidelity predictions involving your medical profile (Age, Diabetes status) alongside your vitals."
    },

    "Deep Learning (LSTM)": {
        "type": "Recurrent Neural Network (RNN)",
        "analogy_title": "The Human Brain",
        "analogy": "Think of it like a Human Brain watching a movie. It remembers what happened 10 minutes ago to understand what is happening now.",
        "best_for": "Complex Time-Sequences.",
        "why": "It models the 'State' of your body. If your BP was high yesterday, LSTM remembers that 'State' and carries it forward.",
        "how_it_works": """
        **How Does This Algorithm Work?**
        
        **Step 1: Watching the Movie**
        It doesn't just look at *now*. It looks at the sequence: Morning -> Noon -> Night.
        
        **Step 2: Short-Term Memory**
        It stores recent events (e.g., "You didn't sleep well last night") in a memory cell.
        
        **Step 3: Predicting the Next Scene**
        It uses that memory to predict where the "story" goes next.
        
        **Real Example with Your Data:**
        * **Input:** BP has been slowly rising all afternoon.
        * **LSTM Sees:** "The momentum is upwards. Even though it's evening, the trend hasn't broken yet."
        * **Prediction:** "It will continue to rise to **135 mmHg** before dropping."
        """,
        "description": "Long Short-Term Memory (LSTM) is a type of Recurrent Neural Network capable of learning order dependence.",
        "prediction_usage": "We use it to model your body's bio-rhythms. It captures how your BP 'flows' from one hour to the next."
    }
}

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
@st.cache_resource
def load_resources(algo_name):
    file_map = {
        "Quantile LightGBM": "lightgbm", 
        "XGBoost": "xgboost", 
        "Random Forest": "random_forest",
        "Ridge Regression": "ridge", 
        "KNN (k-Nearest Neighbors)": "knn", 
        "SVR (Support Vector)": "svr",
        "Facebook Prophet": "prophet",
        "CatBoost": "catboost",
        "Deep Learning (LSTM)": "lstm"
    }
    key = file_map.get(algo_name, "lightgbm")
    path = f"{MODEL_DIR}{key}_predictor.pkl"
    
    # Load Metrics
    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            metrics = json.load(f)
    
    try:
        predictor = joblib.load(path)
        history = pd.read_csv(HISTORY_PATH)
        history['timestamp'] = pd.to_datetime(history['timestamp'])
        anomalies = pd.read_csv(ANOMALY_PATH) if os.path.exists(ANOMALY_PATH) else pd.DataFrame()
        if not anomalies.empty: anomalies['timestamp'] = pd.to_datetime(anomalies['timestamp'])
        lookup = pd.read_csv(LOOKUP_PATH) if os.path.exists(LOOKUP_PATH) else pd.DataFrame({'patient_id': [132], 'age': [55], 'is_diabetic': [1], 'is_on_medication': [1]})
        
        # Return metrics for this specific algorithm
        current_metrics = metrics.get(key, {})
        
        return predictor, history, anomalies, lookup, current_metrics
    except FileNotFoundError: return None, None, None, None, {}

def generate_forecast(predictor, start_date, days=1, p_data=None, recent_bp=120, current_inputs=None):
    start_dt = datetime.combine(start_date, datetime.min.time())
    
    # Use real inputs if available, else defaults
    inputs = current_inputs or {}
    
    context = {
        'age': p_data.get('age', 55), 
        'is_diabetic': p_data.get('is_diabetic', 0), 
        'is_on_medication': p_data.get('is_on_medication', 0), 
        'stress_level': inputs.get('stress', 50), 
        'sleep_minutes': inputs.get('sleep', 420), 
        'heart_rate': inputs.get('hr', 72), 
        'steps': 0, 
        'bp_last_24h_avg': recent_bp
    }
    return predictor.predict_future(hours=24*days, patient_context=context, start_date=start_dt)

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
predictor, history, anomalies, patient_db, algo_metrics = load_resources(algo_choice)

if predictor is None:
    st.sidebar.error(f"❌ Model for {algo_choice} not found! Run train_new.py")
    st.stop()
st.sidebar.success(f"✅ {algo_choice} Active")

# # --- DISPLAY METRICS (MAE) ---
# if algo_metrics:
#     st.sidebar.markdown("---")
#     st.sidebar.markdown("### 🎯 Model Accuracy")
#     st.sidebar.metric("MAE (Avg Error)", f"±{algo_metrics.get('mae', 0):.1f} mmHg")
#     st.sidebar.caption("Average difference between prediction and reality.")

st.title("🩺 Blood Pressure Prediction")

# --- 1. PATIENT SELECTION ---
with st.container(border=True):
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        patient_ids = patient_db['patient_id'].unique()
        selected_id = st.selectbox("Select Patient", patient_ids, label_visibility="collapsed")
    
    p_data = patient_db[patient_db['patient_id'] == selected_id].iloc[0]
    
    with c2: st.markdown(f"**Age:** {int(p_data['age'])}")
    with c3: st.markdown(f"**Diabetic:** {'Yes' if p_data['is_diabetic'] else 'No'}")
    with c4: st.markdown(f"**Meds:** {'Yes' if p_data['is_on_medication'] else 'No'}")

# --- 2. CALCULATE REAL BASELINE (STRICT) ---
last_24h_avg = 120 # Fallback default
current_inputs = {'hr': 72, 'stress': 50, 'sleep': 420} # Defaults

if history is not None and not history.empty:
    if 'patient_id' in history.columns:
        pat_history = history[history['patient_id'] == selected_id].sort_values('timestamp')
        if not pat_history.empty:
            last_24h_avg = pat_history.tail(24)['systolic'].mean()
            # st.caption(f"✅ Baseline calculated from {len(pat_history.tail(24))} database readings: **{int(last_24h_avg)} mmHg**")
            
            # Get latest vitals for context
            last_row = pat_history.iloc[-1]
            current_inputs['hr'] = int(last_row.get('heart_rate', 72))
            current_inputs['stress'] = int(last_row.get('stress_level', 50))
            current_inputs['sleep'] = int(last_row.get('sleep_minutes', 420))
        # else:
            # st.warning(f"⚠️ No history found for Patient {selected_id}.")
    else:
        last_24h_avg = history.tail(24)['systolic'].mean()

# ==========================================
# 5. TABS
# ==========================================
tab1, tab2, tab3 = st.tabs(["🔮 Forecast Snapshot", "📊 Deep Dive Visuals", "🧠 How It Works"])

# --- TAB 1: SNAPSHOT ---
with tab1:
    st.write("### 📅 Select Target")
    if 'default_date' not in st.session_state: st.session_state.default_date = datetime.today()
    if 'default_time' not in st.session_state: st.session_state.default_time = (datetime.now() + timedelta(hours=1)).replace(minute=0, second=0).time()

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1: pred_date = st.date_input("Date", value=st.session_state.default_date, key='d1')
        with c2: pred_time = st.time_input("Time", value=st.session_state.default_time, key='t1')
        with c3: 
            st.write("")
            run_pred = st.button("Predict ➜", type="primary", use_container_width=True)

    if run_pred:
        df_daily = generate_forecast(predictor, pred_date, days=1, p_data=p_data, recent_bp=last_24h_avg, current_inputs=current_inputs)
        
        target_dt = datetime.combine(pred_date, time(pred_time.hour, 0))
        matches = df_daily[df_daily['timestamp'] == target_dt]
        row = matches.iloc[0] if not matches.empty else df_daily.iloc[0]
        
        sys_now, dia_now = int(row['systolic']), int(row['diastolic'])
        status_text, status_color = classify_bp(sys_now, dia_now)

        st.write(f"### 🩺 Result ({algo_choice})")
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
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
        
        st.markdown("---")
        # st.write("### 📝 Current Context (Input Data)")
        # st.caption("The model used these real values from your last record:")
        # with st.container(border=True):
        #     i1, i2, i3, i4 = st.columns(4)
        #     i1.metric("❤️ Heart Rate", f"{current_inputs['hr']} bpm")
        #     i2.metric("😰 Stress Level", f"{current_inputs['stress']} / 100")
        #     i3.metric("📉 Recent Trend", f"{int(last_24h_avg)} mmHg")
        #     i4.metric("📊 Algorithm", algo_choice)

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
    df_f = generate_forecast(predictor, fs, days=days, p_data=p_data, recent_bp=last_24h_avg, current_inputs=current_inputs)

    with st.container(border=True):
        st.write("**Timeline: History + Forecast**")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=history['timestamp'], y=history['systolic'], name='History (Sys)', line=dict(color='#d32f2f', width=2), opacity=0.6, customdata=history['diastolic'], hovertemplate='<b>%{x|%d %b, %I:%M %p}</b><br>BP: %{y:.0f} / %{customdata:.0f} mmHg<extra></extra>'))
        fig.add_trace(go.Scatter(x=history['timestamp'], y=history['diastolic'], showlegend=False, line=dict(color='#1976d2', width=2), opacity=0.6, hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=df_f['timestamp'], y=df_f['systolic'], name='Forecast', line=dict(color='#d32f2f', width=3, dash='dot'), customdata=df_f['diastolic'], hovertemplate='<b>%{x|%d %b, %I:%M %p}</b><br>BP: %{y:.0f} / %{customdata:.0f} mmHg<extra></extra>'))
        fig.add_trace(go.Scatter(x=df_f['timestamp'], y=df_f['diastolic'], showlegend=False, line=dict(color='#1976d2', width=3, dash='dot'), hoverinfo='skip'))
        
        if "sys_upper" in df_f.columns:
            fig.add_trace(go.Scatter(x=df_f['timestamp'], y=df_f['sys_upper'], showlegend=False, line=dict(width=0), hoverinfo='skip'))
            fig.add_trace(go.Scatter(x=df_f['timestamp'], y=df_f['sys_lower'], fill='tonexty', fillcolor='rgba(244, 67, 54, 0.2)', showlegend=False, line=dict(width=0), hoverinfo='skip'))
        
        fig.add_hrect(y0=60, y1=120, fillcolor="green", opacity=0.08)
        fig.add_hrect(y0=120, y1=129, fillcolor="#FFD700", opacity=0.15)
        fig.add_hrect(y0=130, y1=200, fillcolor="#FF0000", opacity=0.08)
        
        try: st.plotly_chart(fig, use_container_width=True)
        except: st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("⚠️ Detected Anomalies")
    
    if not anomalies.empty:
        if 'patient_id' in anomalies.columns:
            pat_anomalies = anomalies[anomalies['patient_id'] == selected_id].sort_values('timestamp', ascending=False)
        else:
            pat_anomalies = anomalies.sort_values('timestamp', ascending=False)
            
        if not pat_anomalies.empty:
            st.write(f"Found **{len(pat_anomalies)}** irregular readings in history.")
            st.dataframe(
                pat_anomalies[['timestamp', 'systolic', 'diastolic', 'type']],
                column_config={
                    "timestamp": st.column_config.DatetimeColumn("Time", format="D MMM, HH:mm"),
                    "systolic": "Sys (mmHg)",
                    "diastolic": "Dia (mmHg)",
                    "type": "Issue Type"
                },
                use_container_width=True,
                hide_index=True
            )
        else: st.success("No anomalies detected for this patient.")
    else: st.info("No anomalies recorded in the system.")

# --- TAB 3: HOW IT WORKS ---
with tab3:
    info = ALGO_INFO[algo_choice]
    st.header(f"🧠 {algo_choice}")
    st.info(f"**💡 Analogy: {info['analogy_title']}**\n\n{info['analogy']}")
    
    if algo_metrics:
        with st.container(border=True):
            st.subheader("📈 Performance Report")
            c1, c2 = st.columns(2)
            c1.metric("MAE (Avg Error)", f"±{algo_metrics.get('mae', 0):.1f} mmHg", help="On average, how far off the prediction is.")
            st.caption("Calculated by testing the model on your most recent 20% of data.")

    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("📖 Algorithm Explained")
        st.write(f"**Type:** {info['type']}")
        st.write(f"**Best Used For:** {info['best_for']}")
        st.markdown(f"**What is it?**\n{info['description']}")
    with col2:
        st.subheader("🩺 Why for BP?")
        st.success(info['why'])
        st.markdown(f"**How do we use it?**\n{info['prediction_usage']}")

    st.markdown("---")

    # 3. TRAINING & PREDICTION PROCESS
    st.subheader("Training & Prediction")
    
    with st.container(border=True):
        st.markdown(info['how_it_works'])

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