import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.graph_objects as go
import time

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & ADVANCED STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AutoPricer Pro",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Advanced Custom CSS for a dashboard feel
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #FF4B4B, #FF904B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .sub-header {
        color: #888888;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3.5em;
        background: linear-gradient(135deg, #FF4B4B 0%, #FF2B2B 100%);
        color: white;
        font-weight: 600;
        border: none;
        box-shadow: 0 4px 14px 0 rgba(255, 75, 75, 0.39);
        transition: all 0.3s ease 0s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px 0 rgba(255, 75, 75, 0.5);
    }
    .metric-card {
        background-color: #1E1E1E;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. MODEL LOADING
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    try:
        # Loading the scaler [cite: 1] and the Ridge model [cite: 5]
        scaler = joblib.load("scaler.pkl")
        model = joblib.load("ridge_model.pkl")
        return scaler, model
    except FileNotFoundError:
        st.error("⚠️ Models not found. Ensure `scaler.pkl` and `ridge_model.pkl` are in the directory.")
        st.stop()

scaler, model = load_models()

EXPECTED_COLUMNS = [
    'symboling', 'wheelbase', 'carlength', 'carwidth', 'curbweight', 
    'enginesize', 'horsepower', 'citympg', 'carbody_hardtop', 'carbody_hatchback', 
    'carbody_sedan', 'carbody_wagon', 'drivewheel_fwd', 'drivewheel_rwd', 
    'enginelocation_rear', 'enginetype_dohcv', 'enginetype_l', 'enginetype_ohc', 
    'enginetype_ohcf', 'enginetype_ohcv', 'enginetype_rotor', 'cylindernumber_five', 
    'cylindernumber_four', 'cylindernumber_six', 'cylindernumber_three', 
    'cylindernumber_twelve', 'cylindernumber_two'
]

# -----------------------------------------------------------------------------
# 3. HELPER FUNCTIONS FOR VISUALS
# -----------------------------------------------------------------------------
def create_gauge_chart(price):
    """Creates a sleek Plotly gauge chart for the price."""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = price,
        number = {'prefix': "$", 'valueformat': ",.0f", 'font': {'size': 50, 'color': '#FF4B4B'}},
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Estimated Market Value", 'font': {'size': 24}},
        gauge = {
            'axis': {'range': [None, 50000], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "#FF4B4B"},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 15000], 'color': 'rgba(255, 75, 75, 0.1)'},
                {'range': [15000, 30000], 'color': 'rgba(255, 75, 75, 0.2)'},
                {'range': [30000, 50000], 'color': 'rgba(255, 75, 75, 0.3)'}],
        }
    ))
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)", font={'color': "white" if st.get_option("theme.base") == "dark" else "black"})
    return fig

def create_radar_chart(hp, mpg, size, weight):
    """Creates a radar chart to visualize the vehicle's DNA."""
    # Normalize values roughly to a 0-100 scale for visual comparison
    categories = ['Power (HP)', 'Efficiency (MPG)', 'Size (Length)', 'Heaviness']
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=[min((hp/300)*100, 100), min((mpg/50)*100, 100), min((size/210)*100, 100), min((weight/4000)*100, 100)],
        theta=categories,
        fill='toself',
        fillcolor='rgba(255, 75, 75, 0.4)',
        line=dict(color='#FF4B4B'),
        name='Vehicle DNA'
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=False, range=[0, 100])),
        showlegend=False,
        height=300,
        margin=dict(l=40, r=40, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig

# -----------------------------------------------------------------------------
# 4. MAIN DASHBOARD UI
# -----------------------------------------------------------------------------
st.markdown('<p class="main-header">AutoPricer Pro</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-Powered Vehicle Valuation Engine</p>', unsafe_allow_html=True)

# The Input Control Panel
with st.expander("🛠️ CONFIGURE VEHICLE SPECIFICATIONS", expanded=True):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**📏 Dimensions & Weight**")
        wheelbase = st.number_input("Wheelbase (in)", 80.0, 130.0, 98.0)
        carlength = st.number_input("Length (in)", 140.0, 210.0, 174.0)
        carwidth = st.number_input("Width (in)", 60.0, 80.0, 65.9)
        curbweight = st.number_input("Curb Weight (lbs)", 1400, 4100, 2500)
        
    with col2:
        st.markdown("**⚙️ Engine & Performance**")
        enginesize = st.number_input("Engine Size (cc)", 60, 350, 120)
        horsepower = st.number_input("Horsepower", 40, 300, 100)
        citympg = st.number_input("City MPG", 10, 60, 25)
        symboling = st.selectbox("Insurance Risk (Symboling)", [-3, -2, -1, 0, 1, 2, 3], index=3)

    with col3:
        st.markdown("**🎨 Style & Layout**")
        carbody = st.selectbox("Body Style", ["convertible", "hardtop", "hatchback", "sedan", "wagon"], index=3)
        drivewheel = st.selectbox("Drive Train", ["4wd", "fwd", "rwd"], index=1)
        enginetype = st.selectbox("Engine Type", ["dohc", "dohcv", "l", "ohc", "ohcf", "ohcv", "rotor"], index=3)
        cylindernumber = st.selectbox("Cylinders", ["eight", "two", "three", "four", "five", "six", "twelve"], index=3)
        enginelocation = st.radio("Engine Location", ["front", "rear"], horizontal=True)

st.write("") # Spacer

# -----------------------------------------------------------------------------
# 5. PREDICTION & RESULTS RENDERING
# -----------------------------------------------------------------------------
if st.button("RUN VALUATION ANALYSIS"):
    
    # Progress bar for advanced feel
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    status_text.text("Normalizing features...")
    time.sleep(0.3)
    progress_bar.progress(33)
    
    status_text.text("Applying Ridge Regression Matrix...")
    time.sleep(0.3)
    progress_bar.progress(66)
    
    status_text.text("Finalizing valuation...")
    time.sleep(0.3)
    progress_bar.progress(100)
    status_text.empty()
    progress_bar.empty()

    # Dictionary prep
    input_dict = {col: 0.0 for col in EXPECTED_COLUMNS}
    input_dict['symboling'] = float(symboling)
    input_dict['wheelbase'] = float(wheelbase)
    input_dict['carlength'] = float(carlength)
    input_dict['carwidth'] = float(carwidth)
    input_dict['curbweight'] = float(curbweight)
    input_dict['enginesize'] = float(enginesize)
    input_dict['horsepower'] = float(horsepower)
    input_dict['citympg'] = float(citympg)
    
    if carbody != "convertible": input_dict[f'carbody_{carbody}'] = 1.0
    if drivewheel != "4wd": input_dict[f'drivewheel_{drivewheel}'] = 1.0
    if enginelocation != "front": input_dict[f'enginelocation_{enginelocation}'] = 1.0
    if enginetype != "dohc": input_dict[f'enginetype_{enginetype}'] = 1.0
    if cylindernumber != "eight": input_dict[f'cylindernumber_{cylindernumber}'] = 1.0

    input_df = pd.DataFrame([input_dict])
    
    try:
        scaled_features = scaler.transform(input_df) # [cite: 1]
        prediction = model.predict(scaled_features)[0] # [cite: 5]
        final_price = max(0, prediction)
        
        st.toast("Valuation Successful!", icon="✅")
        
        st.divider()
        st.subheader("📊 Market Valuation Results")
        
        res_col1, res_col2 = st.columns([1.5, 1])
        
        with res_col1:
            st.plotly_chart(create_gauge_chart(final_price), use_container_width=True)
            
        with res_col2:
            st.markdown("**Vehicle DNA Profile**")
            st.plotly_chart(create_radar_chart(horsepower, citympg, carlength, curbweight), use_container_width=True)
            st.caption("This radar chart visualizes how this specific vehicle leans toward Performance, Economy, or Size relative to general market averages.")

    except Exception as e:
        st.error(f"An error occurred: {e}")