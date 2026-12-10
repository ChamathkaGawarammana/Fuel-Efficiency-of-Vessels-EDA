import joblib
import pandas as pd

# Load model artifacts
model = joblib.load('fuel_prediction_model.joblib')
feature_order = joblib.load('fuel_model_feature_order.joblib')

def predict_fuel(input_data):
    if isinstance(input_data, dict):
        df_input = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        df_input = input_data.copy()
    else:
        raise TypeError("Input data must be a dictionary or a pandas DataFrame.")
    
    # Reorder columns to match the trained model's feature order
    df_input = df_input[feature_order]
    return model.predict(df_input)[0]

# Exact 40 values extracted from your real telemetry row
real_vessel_input = {
    'Consumer_Total_ShaftPower': 20505451.0,
    'Environment_SeaFloorDepth': 278.9996,
    'Propeller_Port_ShaftPower': 10178324.0,
    'Propeller_Total_ShaftPower': 20505451.0,
    'Ship_Bearing': 358.4031,
    'Ship_Heading': 287.22,
    'Ship_SpeedOverGround': 9.5378,
    'Ship_SpeedThroughWater': 10.04196,
    'Weather_OceanCurrentDirection': 189.1667,
    'Weather_OceanCurrentVelocity': 0.241667,
    'Weather_SwellWaveDirection': 335.5,
    'Weather_SwellWaveHeight': 1.87,
    'Weather_SwellWavePeakPeriod': 11.10833,
    'Weather_SwellWavePeriod': 10.575,
    'Weather_WaveDirection': 348.5,
    'Weather_WaveHeight': 2.256667,
    'Weather_WavePeriod': 8.391667,
    'Weather_WindDirection10M': 5.0,
    'Weather_WindGusts10M': 24.42759,
    'Weather_WindSpeed10M': 18.49564,
    'speed_loss': 3.958045,
    'slip_ratio': 0.050205,
    'stw_squared': 100.8409,
    'stw_cubed': 1012.639,
    'stw_rolling_avg_6': 10.03681,
    'relative_wind_angle': 77.78,
    'headwind_component': 3.914895,
    'gust_factor': 5.931952,
    'relative_wave_angle': 61.28,
    'head_wave_component': 1.084395,
    'relative_swell_angle': 48.28,
    'head_swell_component': 1.244468,
    'relative_current_angle': 261.9467,
    'current_along_heading': -0.03386,
    'beaufort': 5.0,
    'sea_state_index': 2.140667,
    'power_speed_ratio': 2041978.0,  # Adjusted to match ratio (Power / Speed)
    'is_shallow_water': 0,
    'speed_x_wave': 22.66135,
    'speed_x_headwind': 39.31321
}

actual_fuel = 1.512655

prediction = predict_fuel(real_vessel_input)

print("====================================")
print("       VESSEL FUEL PREDICTION       ")
print("====================================")
print(f"Actual Fuel Consumption   : {actual_fuel:.6f}")
print(f"Predicted Fuel Consumption: {prediction:.6f}")
print(f"Absolute Error            : {abs(actual_fuel - prediction):.6f}")
print(f"Error %                   : {(abs(actual_fuel - prediction) / actual_fuel) * 100:.2f}%")