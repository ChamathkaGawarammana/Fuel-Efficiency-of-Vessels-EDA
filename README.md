<h1 align="center">
  Fuel Prediction and Voyage Optimization with Machine Learning
</h1>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=22&duration=3000&pause=1000&color=36BCF7&center=true&vCenter=true&width=720&lines=Predicting+vessel+fuel+consumption+with+ML;Tuned+XGBoost+%7C+Feature+Engineering+%7C+Streamlit;Fuel-aware+route+optimization+with+Dijkstra+and+A%2A;Test+R%C2%B2%3A+0.997+%7C+RMSE%3A+0.024" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-189AB4?style=for-the-badge" />
  <img src="https://img.shields.io/badge/NetworkX-2E8B57?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Folium-77B829?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter%20Notebook-F37626?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" />
  <img src="https://img.shields.io/badge/VS%20Code-007ACC?style=for-the-badge&logo=visualstudiocode&logoColor=white" />
</p>

## 🚢 About this project

**Data-Driven Fuel Consumption Prediction and Voyage Optimization for Marine Vessels** is a third-year university research project with two connected layers:

- **Layer 1 – Fuel prediction:** a machine learning model (tuned XGBoost) that predicts a vessel's fuel consumption from real engine, propulsion and weather data.
- **Layer 2 – Route optimization:** a route network built from real AIS ship-tracking data, where every route segment gets a time, a distance and an estimated fuel cost. Dijkstra and A* then find the lowest-cost routes between ports, shown in an interactive Streamlit app with a map.



```mermaid
flowchart TD
    A[Engine and Weather Data] --> B[Data Cleaning]
    B --> C[Feature Engineering]
    C --> D[Tuned XGBoost Model]

    E[AIS Ship Tracking Data] --> F[Voyage Segmentation]
    F --> G[Route Network Graph]

    D --> G
    G --> H[Dijkstra and A Star]
    H --> I[Route Finder Application]
```



## ✨ Key results

| Item | Result |
|---|---|
| Fuel dataset | 105,422 rows × 22 columns (82,263 rows × 40 features after cleaning) |
| Models compared | 6 (Linear Regression, Random Forest, Decision Tree, XGBoost, SVR, KNN) |
| Final model | Tuned XGBoost |
| Test R² | **0.99709** |
| Test RMSE | **0.023998** |
| Test MAE | **0.017220** |
| AIS voyage segments | 91,315 |
| Route network | 28,643 nodes, 102,960 edges |

## 📂 Datasets

**1. Fuel, engine and weather data** (`engine_propulsion_weather_dataset.csv`) – 105,422 rows × 22 columns, provided with the support of Marine Shipping Services Lanka (Pvt) Ltd. The target is `Consumer_Total_MomentaryFuel`. Inputs cover shaft power, ship speed and heading, sea floor depth, wind, waves, swell and ocean current.

**2. AIS ship-tracking data** – the Hugging Face dataset [`eyesofworld/AIS_Dataset`](https://huggingface.co/datasets/eyesofworld/AIS_Dataset), based on the US Coast Guard / NOAA Marine Cadastre AIS archive (2021). One CSV per cargo vessel, about 5,000 files used. Columns used: `MMSI`, `BaseDateTime`, `LAT`, `LON`, `SOG`.

> The two datasets come from **different ships**. AIS has no fuel, engine power or weather data, which is why route-level fuel is *estimated* (see Limitations).

---

# Part A – Fuel Prediction Model

## 🔍 Pipeline

### 1. Exploratory data analysis and cleaning

- No RPM, torque or draft columns exist in the data.
- Most columns are missing about 2–2.5% of values; these rows were removed (no imputation, so no imputation leakage).
- `Propeller_Starboard_ShaftPower` is missing about 19%. In every row where both values exist, Total power equals Port power, so this is genuine **single-engine operation**, not a sensor fault. The column was dropped.
- Wind speed is recorded in m/s and was converted to knots.
- Infinite values (division by zero when speed is 0) are fixed at the source with a zero-guard.
- `slip_ratio` is set to 0 when the ship is stationary (0/0).

### 2. Feature engineering (22 → 40 features)

Feature engineering **adds** variables by design. Feature selection, which can reduce them, is a separate later step.

| Step | Count |
|---|---|
| Raw columns | 22 |
| Minus the target and the starboard column | 20 raw inputs |
| Plus engineered features | + 20 |
| **Total input features** | **40** |

<details>
<summary><b>The 20 engineered features</b></summary>

| Feature | Formula |
|---|---|
| `speed_loss` | design speed − speed through water |
| `slip_ratio` | (STW − SOG) ÷ STW |
| `stw_squared`, `stw_cubed` | STW², STW³ |
| `stw_rolling_avg_6` | mean of the last 6 speed readings |
| `relative_wind_angle` | (wind direction − heading) mod 360 |
| `headwind_component` | wind speed × cos(relative wind angle) |
| `gust_factor` | gusts − wind speed |
| `relative_wave_angle`, `head_wave_component` | wave height × cos(relative wave angle) |
| `relative_swell_angle`, `head_swell_component` | swell height × cos(relative swell angle) |
| `relative_current_angle`, `current_along_heading` | current velocity × cos(relative current angle) |
| `beaufort` | wind speed in knots → 13 Beaufort classes |
| `sea_state_index` | 0.7 × wave height + 0.3 × swell height |
| `power_speed_ratio` | shaft power ÷ STW (0 if STW = 0) |
| `is_shallow_water` | 1 if sea floor depth < 30 m |
| `speed_x_wave`, `speed_x_headwind` | STW × wave height, STW × headwind |

Two more columns, `specific_fuel_consumption` and `fuel_per_nm`, are built from the target itself. They are kept in the dataset but **never used as model inputs** (target leakage).

</details>

### 3. Multicollinearity Check & SHAP Feature Selection

Correlation between pairs of features was checked (threshold `0.90`). **31 pairs** were flagged, for example `speed ↔ speed²`, `speed ↔ speed_loss`, and `wave height ↔ sea-state index`. 

Following the multicollinearity analysis, **SHAP (SHapley Additive exPlanations)** feature importance ranking was applied to identify the most impactful predictors, reducing the feature set from **40 variables down to the top 12 variables**:

* **Selected Top 12 Features:** `Propeller_Port_ShaftPower`, `Consumer_Total_ShaftPower`, `Propeller_Total_ShaftPower`, `speed_loss`, `Weather_WindSpeed10M`, `speed_x_wave`, `speed_x_headwind`, `Weather_SwellWaveDirection`, `slip_ratio`, `power_speed_ratio`, `port_starboard_power_diff`, and `Weather_WavePeriod`[cite: 7].

| Feature Set | Test RMSE (XGBoost) | Test R² (XGBoost) |
|---|---|---|
| All 40 features | 0.037902 | 0.993353 |
| **Top 12 features (SHAP-selected)** | **0.038721** | **0.993091** |

Reducing the input dimensionality by 70% (40 → 12 features) preserved over **99.3% explained variance** while significantly lowering train–test RMSE gaps and improving inference efficiency[cite: 4, 5].

---

### 4. Model Comparison and Tuning

Six model types were evaluated on the **top 12 SHAP-selected features** using an 80/20 train–test split (`random_state = 42`):

| Model | Idea | Training RMSE | Training R² | Test RMSE | Test R² | RMSE Gap |
|---|---|---|---|---|---|---|
| **Random Forest** | Many trees, averaged (bagging) | 0.028893 | 0.995065 | **0.036818** | **0.993753** | **0.007925** |
| **XGBoost** | Trees built sequentially, each fixing prior errors (boosting) | 0.024686 | 0.996397 | 0.038721 | 0.993091 | 0.014035 |
| **Decision Tree** | A single decision tree | 0.000000 | 1.000000 | 0.050012 | 0.988474 | 0.050012 |
| **Linear Regression** | Straight-line baseline (standardized inputs) | 0.040336 | 0.990382 | 0.052164 | 0.987461 | 0.011828 |
| **KNN** | Predicts from the most similar past rows | 0.025272 | 0.996224 | 0.062782 | 0.981837 | 0.037510 |
| **SVR** | Margin-based kernel regressor | 0.046763 | 0.987072 | 0.079432 | 0.970925 | 0.032669 |[cite: 26]

XGBoost was further tuned on the 12-feature dataset using `RandomizedSearchCV` (5-fold cross-validation, 30 parameter combinations, 150 fits):

| Metric | Tuned XGBoost Value |
|---|---|
| **Test R²** | **0.993031** |
| **Test RMSE** | **0.038888** |
| **Test MAE** | **0.026309** |
| **Training R²** | **0.997128** |
| **Training RMSE** | **0.022042** |
| **Train–test RMSE gap** | **0.016846** |[cite: 25]

### 5. Validation

To ensure the model's predictive accuracy is genuine and free from evaluation artifacts, the following validation checks were enforced across the 12-feature pipeline:

- **Target Leakage Prevention:** Target-derived variables (`specific_fuel_consumption` and `fuel_per_nm`) were strictly excluded from the input features for all models[cite: 3, 15].
- **No Imputation Leakage:** Incomplete rows were dropped rather than filled with whole-dataset statistics (such as global medians), preventing test-set distribution leakage[cite: 11, 15].
- **Duplicate & Overlap Leakage Check:** Reducing the dataset from 40 features to 12 caused distinct rows with identical values across the top 12 predictors (e.g., stationary/moored states) to collapse into identical feature vectors (13 duplicate rows in training, 2 in testing, and 3 overlapping rows across sets)[cite: 6]. Deduplicating prior to splitting ensures 0 overlapping feature rows between train and test.
- **Temporal-Leakage Test (Random Forest):** Because marine sensor logs are continuous time-series readings, a random split can place adjacent, near-identical timestamps in both train and test[cite: 15]. Comparing a shuffled 80/20 split against a sequential split (training on the first 80% of records and testing on the final 20%) confirms strong generalization[cite: 15]:

| Split | R² | RMSE |
|---|---|---|
| Random (shuffled, 12 features) | 0.9938 | 0.0368 |
| Sequential (train on first 80%, test on last 20%) | 0.9936 | 0.0371 |[cite: 15, 26]

$R^2$ remains consistently above **0.993** across both splitting strategies, confirming that the model's accuracy is not an evaluation artifact[cite: 15, 26]. The sequential split serves as the more conservative estimate for forecasting unseen future voyages[cite: 15].

The high $R^2$ is physically expected: marine fuel consumption is directly governed by propulsion physics, and engine shaft power and speed-loss dynamics are among the primary inputs[cite: 7, 15].

## 💻 Fuel prediction dashboard

`app.py` is a Streamlit app that loads the tuned XGBoost model and applies the same feature engineering as training.

- Sidebar with model info (type, test R², test RMSE, number of features)
- **Calm / Typical / Rough** presets built from real rows of the dataset
- 19 sliders for ship state and weather
- Predicted fuel in metric tons/hour, with a gauge bar coloured green, yellow or red

---

# Part B – Route Optimization

## 🗺️ Pipeline

### 1. AIS voyage segmentation

Raw AIS points from each vessel file are turned into voyage segments:

1. Clean and sort the points by time.
2. Remove GPS "teleport" glitches (implied speed above 30 knots).
3. Compute distances between consecutive points with the **haversine formula**.
4. Treat movement below 0.5 knots as GPS jitter (distance set to 0).
5. Split into a new segment wherever the time gap exceeds 6 hours.
6. Zero the first point of each segment, which was otherwise measured from the previous segment's last point.
7. Summarize each segment: start/end time and position, duration, distance, average and maximum speed.

Result: **91,315 segments**. Checking each segment's implied average speed against its own maximum recorded speed found only 259 minor overshoots (0.28%), caused by normal AIS sampling.

### 2. Route graph

- **Nodes:** coordinates snapped to a 0.1° grid (about 11 km), so ships passing the same port share one node → 28,643 nodes.
- **Edges:** each real segment becomes an edge from its start node to its end node (the fastest segment is kept when several join the same two nodes) → 55,970 edges.
- **Reverse edges:** sea lanes can be sailed both ways, so mirror edges were added → 102,960 edges.

### 3. Edge weights

| Weight | Type | How |
|---|---|---|
| `distance_km` | Measured | Haversine distance between AIS positions |
| `duration_hours` | Measured | End time − start time |
| `fuel_cost_calm` / `fuel_cost_typical` / `fuel_cost_rough` | **Estimated** | Model prediction × duration |

**How the fuel model becomes an edge weight.** AIS has no weather or engine power, so for each edge:

1. **Heading** is calculated from the segment's start and end coordinates.
2. **Shaft power** is estimated from speed using a lookup built from the real training data, then scaled per scenario (ships need more power to hold the same speed in rough seas; the scale is measured from the data).
3. **Weather** comes from three scenarios based on real percentiles of the training data: Calm = 10th, Typical = 50th, Rough = 90th percentile.
4. The same 40 features are engineered and the **tuned XGBoost model** predicts a fuel rate (metric tons/hour), in one batch for all edges.
5. Fuel rate × segment duration = **estimated fuel for that edge**, stored on the edge.

Dijkstra and A* never run the model. The model runs once in advance, and the algorithm simply reads the stored number (for example `weight="fuel_cost_typical"`).

### 4. Dijkstra and A*

- **Dijkstra** finds the path with the smallest total weight.
- **A\*** uses a zero heuristic, which never overestimates, so it returns the same optimal path as Dijkstra.
- The app uses NetworkX `shortest_simple_paths` to return the **top 3 lowest-cost routes**.

### 5. Port names

AIS contains only coordinates, so port names were derived:

1. **Hubs** are the nodes with the most connections (many voyages start or end there) and are chosen only from the largest connected part of the network.
2. An offline **reverse geocoder** (GeoNames data, no API key) gives the nearest place name.
3. Nodes with the same place name are **merged**, keeping the one with the most connections.

Names are the nearest populated place, so they are approximate (for example "Long Beach" for the Los Angeles port area, "Bayonne" for the New York / New Jersey port).

### 6. Route finder dashboard

`precompute_network.py` does the slow work once (graph, hubs, names, three scenario fuel costs) and saves `precomputed_network.pkl`. `route_finder_app.py` loads it instantly.

- Choose **departure**, **destination** and **sea conditions** (Calm / Typical / Rough)
- **Find routes** returns the top 3 lowest estimated-fuel routes with fuel (metric tons), time (hours), distance (km) and stops
- **Show on map** draws the routes on a free Esri Ocean basemap (no API key). Sea-following paths come from `searoute`, so lines do not cut across land. Routes are green (best), yellow and red, and the map zooms to fit them.

## ⚠️ Limitations

- **Route fuel is estimated, not measured.** The AIS and engine/weather data come from different ships, so route weather and shaft power are assumed (percentile scenarios and a speed-to-power lookup). Distance and time are measured.
- Scenario weather is not the real weather of each historical voyage.
- The fuel unit (metric tons/hour) was inferred with a physics check.
- Only about 36% of network nodes form one connected piece, so dropdown ports are limited to that part.
- Edges store each segment's start and end, so map paths are sea-route approximations, not the exact tracks sailed.
- Port names are approximate nearest-place labels.

## 🚀 How to run

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn xgboost joblib streamlit networkx folium streamlit-folium searoute reverse_geocoder

# 2. Fuel prediction dashboard (needs Vessel_Fuel_XGBoost.json, fuel_model_feature_order.joblib and Background.jpg next to app.py)
python -m streamlit run app.py

# 3. Build the route network (slow, run once)
python precompute_network.py

# 4. Route finder dashboard
python -m streamlit run route_finder_app.py
```

Paths default to `datasets/cleaned` inside the project and an `ML Model` folder next to the project folder. Override them with the environment variables `VESSEL_DATA_FOLDER` and `VESSEL_MODEL_FOLDER`.

## 📁 Repository structure

```
Fuel-Efficiency-of-Vessels-EDA/
├── datasets/
│   ├── raw/        # original engine, propulsion and weather data
│   └── cleaned/    # engineered features and AIS voyage segments
├── notebooks/      # EDA, feature engineering, model training
├── reports/        # figures and written reports
├── src/            # route optimization and app scripts
├── requirements.txt
└── README.md
```

## 🧰 Tech stack

| Category | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Graph and routing | NetworkX, searoute |
| Mapping | Folium, Esri Ocean basemap |
| Place names | reverse_geocoder |
| Dashboards | Streamlit |
| Environment | VS Code, Jupyter, Google Colab, Git |

## 🙏 Acknowledgements

- **Team:** Chamathka Gawarammana, Omesha Nethmini, Atheesha Shanthakumar, Lisandi Himara
- **Industry data support:** Marine Shipping Services Lanka (Pvt) Ltd
- **AIS data:** Hugging Face `eyesofworld/AIS_Dataset`, derived from the NOAA / US Coast Guard Marine Cadastre AIS archive

---

<p align="center">
  <a href="https://www.linkedin.com/in/YOUR-HANDLE"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" /></a>
  <a href="mailto:YOUR-EMAIL"><img src="https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white" /></a>
</p>
