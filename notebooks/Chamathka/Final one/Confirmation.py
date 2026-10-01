"""
Feature engineering for the vessel fuel consumption model
Source: engine_propulsion_weather_dataset.csv

Rewritten using your dataset's REAL column names (confirmed, not guessed):
Consumer_Total_MomentaryFuel, Consumer_Total_ShaftPower,
Propeller_Port_ShaftPower, Propeller_Starboard_ShaftPower,
Propeller_Total_ShaftPower, Environment_SeaFloorDepth, Ship_Bearing,
Ship_Heading, Ship_SpeedOverGround, Ship_SpeedThroughWater,
Weather_OceanCurrentDirection, Weather_OceanCurrentVelocity,
Weather_SwellWaveDirection, Weather_SwellWaveHeight,
Weather_SwellWavePeakPeriod, Weather_SwellWavePeriod,
Weather_WaveDirection, Weather_WaveHeight, Weather_WavePeriod,
Weather_WindDirection10M, Weather_WindGusts10M, Weather_WindSpeed10M

NOTE: there is no engine RPM, shaft torque, or draft column in this
dataset, so those features have been removed entirely (they can't be
built from data that doesn't exist).

IMPORTANT - CHECK UNITS FIRST: columns named like "...10M" (10 meters)
usually come from a weather model (e.g. ERA5), where wind speed is
often in m/s, not knots. Run this before trusting the beaufort feature:
    print(df["Weather_WindSpeed10M"].describe())
If the max is around 60+, it's likely already knots. If the max is
closer to 25-30, it's likely m/s - uncomment the conversion line below.
"""

import pandas as pd
import numpy as np
import os

# Your confirmed data folder
DATA_FOLDER = r"D:\Chama\3rd year project dataset\Fuel Efficiency of Vessels EDA\datasets\cleaned"

df = pd.read_csv(os.path.join(DATA_FOLDER, "engine_propulsion_weather_dataset.csv"))

# STEP 2 CHECK: wind speed units - look at this printout before trusting
# the beaufort feature below. Max ~25-30 => m/s (uncomment conversion).
# Max ~50+ => already knots (leave as is).
print("--- Wind speed unit check ---")
print(df["Weather_WindSpeed10M"].describe())
print("------------------------------")

# Set this from your Vessel Particulars dataset (MSS Graphene)
DESIGN_SPEED = 14.0  # knots — replace with the actual design speed

# CONFIRMED: Weather_WindSpeed10M / WindGusts10M are in m/s - converting to knots:
df["Weather_WindSpeed10M"] = df["Weather_WindSpeed10M"] * 1.94384
df["Weather_WindGusts10M"] = df["Weather_WindGusts10M"] * 1.94384

# ============================================================
# 1. SPEED-BASED FEATURES
# ============================================================
df["speed_loss"] = DESIGN_SPEED - df["Ship_SpeedThroughWater"]
df["slip_ratio"] = (df["Ship_SpeedThroughWater"] - df["Ship_SpeedOverGround"]) / df["Ship_SpeedThroughWater"]
df["stw_squared"] = df["Ship_SpeedThroughWater"] ** 2
df["stw_cubed"] = df["Ship_SpeedThroughWater"] ** 3          # fuel-power ~ speed^3
df["stw_rolling_avg_6"] = df["Ship_SpeedThroughWater"].rolling(window=6, min_periods=1).mean()

# ============================================================
# 2. WEATHER / SEA-STATE FEATURES — relative to Ship_Heading
# (you DO have direction columns for wind, wave, swell, and
# current, so all of these can be built properly)
# ============================================================
def relative_angle(source_direction, heading):
    return (source_direction - heading) % 360

df["relative_wind_angle"] = relative_angle(df["Weather_WindDirection10M"], df["Ship_Heading"])
df["headwind_component"] = df["Weather_WindSpeed10M"] * np.cos(np.radians(df["relative_wind_angle"]))
df["gust_factor"] = df["Weather_WindGusts10M"] - df["Weather_WindSpeed10M"]  # gustiness

df["relative_wave_angle"] = relative_angle(df["Weather_WaveDirection"], df["Ship_Heading"])
df["head_wave_component"] = df["Weather_WaveHeight"] * np.cos(np.radians(df["relative_wave_angle"]))

df["relative_swell_angle"] = relative_angle(df["Weather_SwellWaveDirection"], df["Ship_Heading"])
df["head_swell_component"] = df["Weather_SwellWaveHeight"] * np.cos(np.radians(df["relative_swell_angle"]))

df["relative_current_angle"] = relative_angle(df["Weather_OceanCurrentDirection"], df["Ship_Heading"])
df["current_along_heading"] = df["Weather_OceanCurrentVelocity"] * np.cos(np.radians(df["relative_current_angle"]))
# positive = current pushing the ship forward, negative = holding it back

# Beaufort scale bucket from wind speed — assumes KNOTS (see unit note above)
def beaufort_scale(wind_speed_knots):
    wind_speed_knots = wind_speed_knots.clip(lower=0)  # guard against stray negative values
    bins = [0, 1, 3, 6, 10, 16, 21, 27, 33, 40, 47, 55, 63, np.inf]
    labels = list(range(13))
    # "Int64" (capital I, pandas nullable integer) lets missing wind-speed
    # rows stay as <NA> instead of crashing on NaN -> int conversion
    return pd.cut(wind_speed_knots, bins=bins, labels=labels, right=False).astype("Int64")

df["beaufort"] = beaufort_scale(df["Weather_WindSpeed10M"])

# One combined roughness number
df["sea_state_index"] = df["Weather_WaveHeight"] * 0.7 + df["Weather_SwellWaveHeight"] * 0.3

# ============================================================
# 3. ENGINE / PROPULSION FEATURES
# (no RPM or torque available — these use shaft power instead)
# ============================================================
df["power_speed_ratio"] = df["Consumer_Total_ShaftPower"] / df["Ship_SpeedThroughWater"]

# Port vs starboard imbalance - can indicate uneven engine load or steering drag
df["port_starboard_power_diff"] = df["Propeller_Port_ShaftPower"] - df["Propeller_Starboard_ShaftPower"]

# ============================================================
# 4. WATER DEPTH FEATURE
# Shallow water increases hull resistance ("squat effect") -
# adjust the threshold below to whatever counts as "shallow" for
# this vessel's draft (a common rule of thumb is depth < ~3x draft)
# ============================================================
SHALLOW_WATER_THRESHOLD_M = 30
df["is_shallow_water"] = (df["Environment_SeaFloorDepth"] < SHALLOW_WATER_THRESHOLD_M).astype(int)

# ============================================================
# 5. INTERACTION TERMS
# ============================================================
df["speed_x_wave"] = df["Ship_SpeedThroughWater"] * df["Weather_WaveHeight"]
df["speed_x_headwind"] = df["Ship_SpeedThroughWater"] * df["headwind_component"]

# ============================================================
# 6. TARGET VARIABLE SHAPING — NOT for use as X (data leakage)
# ============================================================
df["specific_fuel_consumption"] = df["Consumer_Total_MomentaryFuel"] / df["Consumer_Total_ShaftPower"]
df["fuel_per_nm"] = df["Consumer_Total_MomentaryFuel"] / df["Ship_SpeedThroughWater"]

# ============================================================
# Save engineered dataset
# ============================================================
output_path = os.path.join(DATA_FOLDER, "engine_propulsion_weather_features.csv")
df.to_csv(output_path, index=False)

# STEP 6 CHECK: confirm every new column is there
print(f"Done. Shape: {df.shape}")
print(df.columns.tolist())

# STEP 6 CHECK: which columns have missing values (handle these in step 5)
print("--- Missing values per column ---")
print(df.isna().sum()[df.isna().sum() > 0])
print("------------------------------")

# STEP 7 CHECK: confirm the output file actually saved
print(f"Output file exists: {os.path.exists(output_path)} -> {output_path}")