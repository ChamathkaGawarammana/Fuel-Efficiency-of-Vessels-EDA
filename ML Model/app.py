"""
Streamlit demo for the vessel fuel prediction model.

Run with: python -m streamlit run app.py

Must be in the same folder as Vessel_Fuel_XGBoost.json
(fuel_model_feature_order.joblib is optional - if missing,
the feature names are read from the model itself).
"""

from pathlib import Path
import base64

import streamlit as st
import joblib
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

st.set_page_config(page_title="Vessel Fuel Consumption Predictor", layout="wide")

BASE_DIR = Path(__file__).resolve().parent


# ============================================================
# Load model (cached so it only loads once, not on every click)
# ============================================================
@st.cache_resource
def load_model():
    xgb_model = XGBRegressor()
    xgb_model.load_model(str(BASE_DIR / 'Vessel_Fuel_XGBoost.json'))

    feature_file = BASE_DIR / 'fuel_model_feature_order.joblib'
    if feature_file.exists():
        feature_order = list(joblib.load(feature_file))
    else:
        # Fallback: read the feature names saved inside the model
        feature_order = xgb_model.get_booster().feature_names
        if feature_order is not None:
            feature_order = list(feature_order)

    return xgb_model, feature_order


xgb_model, feature_order = load_model()

if not feature_order:
    st.error(
        "Feature order not found. The model has no feature names saved in it. "
        "Please save the feature list from your training notebook with:\n\n"
        "joblib.dump(list(X_train.columns), 'fuel_model_feature_order.joblib')\n\n"
        "and put the file in the same folder as app.py."
    )
    st.stop()

DESIGN_SPEED = 14.0  # keep in sync with what you used in step 4

# From your step 5 test-set evaluation - UPDATE these if you retrain
MODEL_TEST_RMSE = 0.023998
MODEL_TEST_R2 = 0.997090

# Fuel consumption zone boundaries for the gauge
FUEL_LOW_MAX = 0.6     # below this = "Low" zone
FUEL_HIGH_MIN = 1.2    # above this = "High" zone
FUEL_GAUGE_MAX = 2.0   # top of the gauge bar


# ============================================================
# Same feature engineering used in training
# ============================================================
def engineer_features(d):
    wind_speed_knots = d['Weather_WindSpeed10M'] * 1.94384
    wind_gust_knots = d['Weather_WindGusts10M'] * 1.94384

    stw = d['Ship_SpeedThroughWater']
    sog = d['Ship_SpeedOverGround']
    heading = d['Ship_Heading']

    speed_loss = DESIGN_SPEED - stw
    slip_ratio = 0 if stw == 0 else (stw - sog) / stw
    stw_squared = stw ** 2
    stw_cubed = stw ** 3
    stw_rolling_avg_6 = stw

    relative_wind_angle = (d['Weather_WindDirection10M'] - heading) % 360
    headwind_component = wind_speed_knots * np.cos(np.radians(relative_wind_angle))
    gust_factor = wind_gust_knots - wind_speed_knots

    relative_wave_angle = (d['Weather_WaveDirection'] - heading) % 360
    head_wave_component = d['Weather_WaveHeight'] * np.cos(np.radians(relative_wave_angle))

    relative_swell_angle = (d['Weather_SwellWaveDirection'] - heading) % 360
    head_swell_component = d['Weather_SwellWaveHeight'] * np.cos(np.radians(relative_swell_angle))

    relative_current_angle = (d['Weather_OceanCurrentDirection'] - heading) % 360
    current_along_heading = d['Weather_OceanCurrentVelocity'] * np.cos(np.radians(relative_current_angle))

    bins = [0, 1, 3, 6, 10, 16, 21, 27, 33, 40, 47, 55, 63, np.inf]
    beaufort = next(i for i in range(len(bins) - 1) if bins[i] <= wind_speed_knots < bins[i + 1])

    sea_state_index = d['Weather_WaveHeight'] * 0.7 + d['Weather_SwellWaveHeight'] * 0.3
    power_speed_ratio = 0 if stw == 0 else d['Consumer_Total_ShaftPower'] / stw
    is_shallow_water = int(d['Environment_SeaFloorDepth'] < 30)
    speed_x_wave = stw * d['Weather_WaveHeight']
    speed_x_headwind = stw * headwind_component

    return {
        **d,
        'Weather_WindSpeed10M': wind_speed_knots,
        'Weather_WindGusts10M': wind_gust_knots,
        'speed_loss': speed_loss,
        'slip_ratio': slip_ratio,
        'stw_squared': stw_squared,
        'stw_cubed': stw_cubed,
        'stw_rolling_avg_6': stw_rolling_avg_6,
        'relative_wind_angle': relative_wind_angle,
        'headwind_component': headwind_component,
        'gust_factor': gust_factor,
        'relative_wave_angle': relative_wave_angle,
        'head_wave_component': head_wave_component,
        'relative_swell_angle': relative_swell_angle,
        'head_swell_component': head_swell_component,
        'relative_current_angle': relative_current_angle,
        'current_along_heading': current_along_heading,
        'beaufort': beaufort,
        'sea_state_index': sea_state_index,
        'power_speed_ratio': power_speed_ratio,
        'is_shallow_water': is_shallow_water,
        'speed_x_wave': speed_x_wave,
        'speed_x_headwind': speed_x_headwind,
    }


def predict_fuel(raw_row):
    engineered = engineer_features(raw_row)
    df_new = pd.DataFrame([engineered])

    missing = [c for c in feature_order if c not in df_new.columns]
    if missing:
        st.error(f"These features are needed by the model but are not created in app.py: {missing}")
        st.stop()

    X_new = df_new[feature_order]
    return float(xgb_model.predict(X_new)[0])


# ============================================================
# Background image (local file -> base64 -> CSS)
# ============================================================
def set_background(image_path):
    image_path = Path(image_path)
    if not image_path.exists():
        return  # no background if the file is missing, app still works
    with open(image_path, 'rb') as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        [data-testid="stVerticalBlock"] {{
            background-color: rgba(0, 0, 0, 0.55);
            padding: 1.2rem;
            border-radius: 12px;
        }}
        [data-testid="stSidebar"] {{
            background-color: rgba(14, 17, 23, 0.45);
            backdrop-filter: blur(6px);
        }}
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
            background-color: transparent;
            padding: 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


set_background(BASE_DIR / "Background.jpg")


# ============================================================
# PRESET SCENARIOS
# ============================================================
PRESETS = {
    "Calm": {
        'stw': 5.092999935,
        'sog': 4.959244442,
        'heading': 93.44000092,
        'bearing': 88.632568,
        'shaft_power': 7351400,
        'port_power': 313547.4,
        'sea_floor_depth': 31.8554181,
        'wind_speed': 3.8002072,
        'wind_gusts': 7.872552,
        'wind_dir': 85.5,
        'wave_height': 0.27,
        'wave_period': 7.6375,
        'wave_dir': 265.75,
        'swell_height': 0.27,
        'swell_period': 7.6875,
        'swell_peak_period': 13.8,
        'swell_dir': 265.75,
        'current_speed': 0.0375,
        'current_dir': 0
    },
    "Typical": {
        'stw': 8.406022263,
        'sog': 8.333999634,
        'heading': 333.8799988,
        'bearing': 334.0561921,
        'shaft_power': 16264600,
        'port_power': 4957189.8,
        'sea_floor_depth': 31.75375187,
        'wind_speed': 5.643615466,
        'wind_gusts': 9.265637334,
        'wind_dir': 182.6666667,
        'wave_height': 0.453333333,
        'wave_period': 4.183333333,
        'wave_dir': 152.3333333,
        'swell_height': 0.453333333,
        'swell_period': 4.216666667,
        'swell_peak_period': 4.733333333,
        'swell_dir': 152.3333333,
        'current_speed': 0.24,
        'current_dir': 107
    },
    "Rough": {
        'stw': 11.61615543,
        'sog': 10.78275547,
        'heading': 338.1,
        'bearing': 336.2795726,
        'shaft_power': 31715000,
        'port_power': 11627105.6,
        'sea_floor_depth': 41.8357497,
        'wind_speed': 8.692204534,
        'wind_gusts': 12.63496,
        'wind_dir': 126.8333333,
        'wave_height': 0.653333333,
        'wave_period': 3.925,
        'wave_dir': 111,
        'swell_height': 0.57,
        'swell_period': 4.208333333,
        'swell_peak_period': 4.416666667,
        'swell_dir': 111.6666667,
        'current_speed': 0.143333333,
        'current_dir': 175.5
    }
}

# Make every preset value a float (sliders are float, mixing int + float gives errors)
for _name in PRESETS:
    PRESETS[_name] = {k: float(v) for k, v in PRESETS[_name].items()}

# Set initial defaults once - won't override user/preset changes on reruns
for key, value in PRESETS["Typical"].items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault('active_preset', 'Typical')


def apply_preset(name):
    for key, value in PRESETS[name].items():
        st.session_state[key] = value
    st.session_state['active_preset'] = name


# ============================================================
# SIDEBAR: model info + presets + inputs
# ============================================================
st.markdown(
    """
    <style>
    .info-label {
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #c3c7cc;
        margin-bottom: 0.15rem;
    }
    .info-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 1rem;
    }
    div[data-testid="stSidebar"] h2 {
        font-size: 1.6rem !important;
    }
    div[data-testid="stSidebar"] label {
        font-size: 1.05rem !important;
    }
    div[data-testid="stSidebar"] button[kind="secondary"] {
        border-radius: 999px !important;
        border: none !important;
        background-color: #f5f5f5 !important;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.35);
        transition: background-color 0.15s ease, transform 0.1s ease;
    }
    div[data-testid="stSidebar"] button[kind="secondary"] * {
        font-weight: 700 !important;
        letter-spacing: 0.02em;
        color: #e74c3c !important;
    }
    div[data-testid="stSidebar"] button[kind="secondary"]:hover {
        background-color: #ffffff !important;
    }
    div[data-testid="stSidebar"] button[kind="primary"] {
        border-radius: 999px !important;
        border: none !important;
        background-color: #e74c3c !important;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.35);
        transition: background-color 0.15s ease, transform 0.1s ease;
    }
    div[data-testid="stSidebar"] button[kind="primary"] * {
        font-weight: 700 !important;
        letter-spacing: 0.02em;
        color: #ffffff !important;
    }
    div[data-testid="stSidebar"] button[kind="primary"]:hover {
        background-color: #c0392b !important;
    }
    div[data-testid="stSidebar"] .stButton button:active {
        transform: scale(0.97);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Model Info")
    st.markdown('<div class="info-label">Model type</div><div class="info-value">XGBoost</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="info-label">Test R²</div><div class="info-value">{MODEL_TEST_R2:.3f}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="info-label">Test RMSE</div><div class="info-value">{MODEL_TEST_RMSE:.4f}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="info-label">Input features</div><div class="info-value">{len(feature_order)}</div>', unsafe_allow_html=True)

    st.divider()

    st.header("Scenario presets")
    p1, p2, p3 = st.columns(3)
    active = st.session_state['active_preset']
    p1.button("Calm", on_click=apply_preset, args=("Calm",), use_container_width=True,
              type="primary" if active == "Calm" else "secondary")
    p2.button("Typical", on_click=apply_preset, args=("Typical",), use_container_width=True,
              type="primary" if active == "Typical" else "secondary")
    p3.button("Rough", on_click=apply_preset, args=("Rough",), use_container_width=True,
              type="primary" if active == "Rough" else "secondary")

    st.divider()

    st.header("Ship state")
    st.slider("Speed through water (knots)", 0.0, 30.0, key="stw")
    st.slider("Speed over ground (knots)", 0.0, 30.0, key="sog")
    st.slider("Heading (degrees)", 0.0, 360.0, key="heading")
    st.slider("Bearing (degrees)", 0.0, 360.0, key="bearing")
    st.slider("Total shaft power (W)", 0.0, 60_000_000.0, key="shaft_power", step=100_000.0)
    st.slider("Port shaft power (W)", 0.0, 30_000_000.0, key="port_power", step=100_000.0)
    st.slider("Sea floor depth (m)", 0.0, 6000.0, key="sea_floor_depth")

    st.header("Weather")
    st.slider("Wind speed (m/s)", 0.0, 40.0, key="wind_speed")
    st.slider("Wind gusts (m/s)", 0.0, 45.0, key="wind_gusts")
    st.slider("Wind direction (degrees)", 0.0, 360.0, key="wind_dir")
    st.slider("Wave height (m)", 0.0, 15.0, key="wave_height")
    st.slider("Wave period (s)", 0.0, 20.0, key="wave_period")
    st.slider("Wave direction (degrees)", 0.0, 360.0, key="wave_dir")
    st.slider("Swell height (m)", 0.0, 15.0, key="swell_height")
    st.slider("Swell period (s)", 0.0, 20.0, key="swell_period")
    st.slider("Swell peak period (s)", 0.0, 20.0, key="swell_peak_period")
    st.slider("Swell direction (degrees)", 0.0, 360.0, key="swell_dir")
    st.slider("Ocean current speed (knots)", 0.0, 8.0, key="current_speed")
    st.slider("Ocean current direction (degrees)", 0.0, 360.0, key="current_dir")


# ============================================================
# MAIN AREA
# ============================================================
st.title("Vessel Fuel Consumption Predictor")
st.write("Adjust conditions in the sidebar (or pick a preset), then predict.")

if st.button("Predict fuel consumption", type="primary"):
    s = st.session_state
    raw_row = {
        'Consumer_Total_ShaftPower': s.shaft_power,
        'Environment_SeaFloorDepth': s.sea_floor_depth,
        'Propeller_Port_ShaftPower': s.port_power,
        'Propeller_Total_ShaftPower': s.shaft_power,
        'Ship_Bearing': s.bearing,
        'Ship_Heading': s.heading,
        'Ship_SpeedOverGround': s.sog,
        'Ship_SpeedThroughWater': s.stw,
        'Weather_OceanCurrentDirection': s.current_dir,
        'Weather_OceanCurrentVelocity': s.current_speed,
        'Weather_SwellWaveDirection': s.swell_dir,
        'Weather_SwellWaveHeight': s.swell_height,
        'Weather_SwellWavePeakPeriod': s.swell_peak_period,
        'Weather_SwellWavePeriod': s.swell_period,
        'Weather_WaveDirection': s.wave_dir,
        'Weather_WaveHeight': s.wave_height,
        'Weather_WavePeriod': s.wave_period,
        'Weather_WindDirection10M': s.wind_dir,
        'Weather_WindGusts10M': s.wind_gusts,
        'Weather_WindSpeed10M': s.wind_speed,
    }

    prediction = predict_fuel(raw_row)

    col_result, col_gauge = st.columns([1, 2])

    with col_result:
        st.success("Predicted fuel consumption")
        st.markdown(
            f"<div style='display:flex; align-items:baseline; gap:0.4rem;'>"
            f"<span style='font-size:2rem; font-weight:800; color:#ffffff;'>"
            f"{prediction:.4f}</span>"
            f"<span style='font-size:0.9rem; color:#cccccc;'>"
            f"metric tons/hour</span></div>",
            unsafe_allow_html=True,
        )

    with col_gauge:
        percentage = min(100.0, max(0.0, (prediction / FUEL_GAUGE_MAX) * 100))

        preset_colors = {
            "Calm": "#2ecc71",
            "Typical": "#f1c40f",
            "Rough": "#e74c3c",
        }
        zone_color = preset_colors.get(st.session_state.get('active_preset'), "#2ecc71")

        st.markdown(
            f'<div style="width:100%; height:10px; background-color:rgba(255,255,255,0.15); '
            f'border-radius:999px; overflow:hidden; margin-top:15px; margin-bottom:8px;">'
            f'<div style="width:{percentage:.2f}%; height:100%; '
            f'background-color:{zone_color}; border-radius:999px;"></div></div>',
            unsafe_allow_html=True,
        )

        st.caption("This bar shows how this prediction compares to typical fuel use — from very low on the left to very high on the right.")