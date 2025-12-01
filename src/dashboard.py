import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import mysql.connector
from dotenv import load_dotenv


# ==========================================
# 1. SETUP & STYLING
# ==========================================
st.set_page_config(page_title="Revival AI", layout="wide", page_icon="🩺")

st.markdown("""
<style>
    .big-font { font-size: 24px !important; font-weight: bold; }
    .metric-card { background-color: #f0f2f6; padding: 20px; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ⚠️ UPDATE PASSWORD

# 1. Load the secrets from the .env file
load_dotenv()

# 2. Get the variables
db_user = os.getenv("DB_USER")
db_password = os.getenv("DB_PASSWORD")
db_host = os.getenv("DB_HOST")
db_name = os.getenv("DB_NAME")

MODEL_DIR = '../models/'
DATA_PATH = '../data/patient_lookup.csv'

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def load_specific_model(algo_name):
    """Loads the specific algorithm selected by the user"""
    try:
        sys = joblib.load(f'{MODEL_DIR}systolic_{algo_name}.pkl')
        dia = joblib.load(f'{MODEL_DIR}diastolic_{algo_name}.pkl')
        return sys, dia
    except FileNotFoundError:
        return None, None

@st.cache_resource
def load_lookup_db():
    return pd.read_csv(DATA_PATH)

def get_patient_history(patient_id):
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        query = f"""
            SELECT timestamp, systolic, diastolic 
            FROM blood_pressure_readings 
            WHERE patient_id = {patient_id}
            ORDER BY timestamp DESC LIMIT 100
        """
        df = pd.read_sql(query, conn)
        conn.close()
        return df.sort_values('timestamp')
    except:
        return pd.DataFrame()

def generate_future_predictions(model_sys, model_dia, p_data, start_date):
    future_hours = list(range(24))
    future_timestamps = [start_date + timedelta(hours=h) for h in future_hours]
    
    base_features = [
        p_data['age'], p_data['is_diabetic'], p_data['is_on_medication'],
        p_data['recent_sys'], p_data['recent_dia']
    ]
    
    # Create input DataFrame with correct column names
    cols = ['age', 'is_diabetic', 'is_on_medication', 'recent_sys', 'recent_dia', 'hour', 'day_of_week', 'month']
    data = []
    
    for ts in future_timestamps:
        row = base_features + [ts.hour, ts.weekday(), ts.month]
        data.append(row)
    
    input_df = pd.DataFrame(data, columns=cols)
        
    pred_sys = model_sys.predict(input_df)
    pred_dia = model_dia.predict(input_df)
    
    return pd.DataFrame({
        'timestamp': future_timestamps,
        'systolic': pred_sys,
        'diastolic': pred_dia
    })

# ==========================================
# 3. SIDEBAR CONTROLS
# ==========================================
st.sidebar.title("⚙️ Model Settings")
st.sidebar.write("Select the AI Brain to use:")

algo_choice = st.sidebar.selectbox(
    "Algorithm", 
    ("lightgbm", "xgboost", "random_forest"),
    format_func=lambda x: x.replace("_", " ").title()
)

# Load the chosen brain
model_sys, model_dia = load_specific_model(algo_choice)

if model_sys is None:
    st.sidebar.error(f"❌ '{algo_choice}' not found! Run train.py again.")
    st.stop()
else:
    st.sidebar.success(f"✅ {algo_choice.replace('_',' ').title()} Active")

# ==========================================
# 4. MAIN HEADER & PATIENT SELECTOR
# ==========================================
st.title("🩺 Revival AI")
patient_db = load_lookup_db()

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
tab1, tab2 = st.tabs(["🔮 Forecast Snapshot", "📊 Deep Dive Visuals"])

# --- TAB 1: FORECAST ---
with tab1:
    st.write("### 📅 Select Target")
    
    # ---------------------------------------------
    # FIXED TIME INPUT LOGIC IS HERE vvv
    # ---------------------------------------------
    if 'default_date' not in st.session_state:
        st.session_state.default_date = datetime.today()
    if 'default_time' not in st.session_state:
        st.session_state.default_time = datetime.now().time()

    with st.container(border=True):
        col_in1, col_in2, col_btn = st.columns([2, 2, 1])
        
        with col_in1: 
            # We use key='selected_date' to auto-save to session_state
            pred_date = st.date_input("Date", value=st.session_state.default_date, key='selected_date')
            
        with col_in2: 
            # We use key='selected_time' to auto-save to session_state
            pred_time = st.time_input("Time", value=st.session_state.default_time, key='selected_time')
            
        with col_btn: 
            st.write("")
            run_pred = st.button("Predict ➜", type="primary", use_container_width=True)

    if run_pred:
        # Update session state defaults so they stick next time
        st.session_state.default_date = pred_date
        st.session_state.default_time = pred_time

        start_of_day = datetime.combine(pred_date, datetime.min.time())
        df_daily = generate_future_predictions(model_sys, model_dia, p_data, start_of_day)
        
        target_hour = pred_time.hour
        row = df_daily.iloc[target_hour]
        sys_now, dia_now = row['systolic'], row['diastolic']

        st.write(f"### 🩺 Result ({algo_choice.replace('_',' ').title()})")
        
        with st.container(border=True):
            res_col1, res_col2 = st.columns([3, 1])
            with res_col1:
                st.metric("Expected Blood Pressure", f"{int(sys_now)} / {int(dia_now)} mmHg")
            with res_col2:
                if sys_now > 140 or dia_now > 90:
                    st.error("⚠️ HIGH RISK")
                else:
                    st.success("✅ STABLE")

        peak_idx = df_daily['systolic'].idxmax()
        low_idx = df_daily['systolic'].idxmin()
        
        st.write("#### 24-Hour Outlook")
        r_col1, r_col2 = st.columns(2)
        
        with r_col1:
            with st.container(border=True):
                st.warning(f"**Daily Peak**")
                st.write(f"**{int(df_daily.iloc[peak_idx]['systolic'])} / {int(df_daily.iloc[peak_idx]['diastolic'])}**")
                st.caption(f"At {df_daily.iloc[peak_idx]['timestamp'].strftime('%I:%M %p')}")

        with r_col2:
            with st.container(border=True):
                st.info(f"**Daily Low**")
                st.write(f"**{int(df_daily.iloc[low_idx]['systolic'])} / {int(df_daily.iloc[low_idx]['diastolic'])}**")
                st.caption(f"At {df_daily.iloc[low_idx]['timestamp'].strftime('%I:%M %p')}")

# --- TAB 2: VISUALS ---
with tab2:
    st.subheader(f"📊 Analytics (Using {algo_choice.replace('_',' ').title()})")
    
    df_hist = get_patient_history(selected_id)
    now = datetime.now()
    df_future = generate_future_predictions(model_sys, model_dia, p_data, now)
    
    # CHART 1: MERGED TIMELINE
    with st.container(border=True):
        st.write("**Timeline: Patient History + AI Forecast**")
        fig_merged = go.Figure()
        
        if not df_hist.empty:
            fig_merged.add_trace(go.Scatter(x=df_hist['timestamp'], y=df_hist['systolic'], name='History (Sys)', line=dict(color='darkred', width=2)))
            fig_merged.add_trace(go.Scatter(x=df_hist['timestamp'], y=df_hist['diastolic'], name='History (Dia)', line=dict(color='darkblue', width=2)))
            fig_merged.add_vline(x=df_hist['timestamp'].iloc[-1].timestamp() * 1000, line_dash="dash", line_color="gray", annotation_text="Now")

        fig_merged.add_trace(go.Scatter(x=df_future['timestamp'], y=df_future['systolic'], name='Forecast (Sys)', line=dict(color='red', width=2, dash='dot')))
        fig_merged.add_trace(go.Scatter(x=df_future['timestamp'], y=df_future['diastolic'], name='Forecast (Dia)', line=dict(color='blue', width=2, dash='dot')))
        
        fig_merged.update_layout(hovermode="x unified", height=400)
        st.plotly_chart(fig_merged, use_container_width=True)

    # CHART 2: ISOLATED 24-HOUR CYCLE
    with st.container(border=True):
        st.write("**Predicted 24-Hour Cycle (Daily Rhythm)**")
        
        # Safe handling of target_date
        if 'selected_date' in st.session_state:
            target_date = st.session_state.selected_date
        else:
            target_date = datetime.today()
            
        start_of_day = datetime.combine(target_date, datetime.min.time())
        df_cycle = generate_future_predictions(model_sys, model_dia, p_data, start_of_day)
        
        fig_cycle = go.Figure()
        fig_cycle.add_trace(go.Scatter(x=df_cycle['timestamp'], y=df_cycle['systolic'], name='Systolic', line=dict(color='red', width=3)))
        fig_cycle.add_trace(go.Scatter(x=df_cycle['timestamp'], y=df_cycle['diastolic'], name='Diastolic', line=dict(color='blue', width=3)))
        
        fig_cycle.update_layout(title=f"Cycle for {target_date.strftime('%b %d')}", height=350)
        st.plotly_chart(fig_cycle, use_container_width=True)