<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=220&section=header&text=Vessel%20Fuel%20Prediction&fontSize=50&fontColor=ffffff&animation=fadeIn&fontAlignY=35&desc=Predicting%20Fuel%20Consumption%20with%20Machine%20Learning&descAlignY=55&descSize=18" />
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=22&duration=3000&pause=1000&color=36BCF7&center=true&vCenter=true&width=720&lines=Predicting+vessel+fuel+consumption+with+ML;Random+Forest+%7C+Feature+Engineering+%7C+Streamlit+Demo;Test+R%C2%B2%3A+0.997+%7C+RMSE%3A+0.0241" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" />
  <img src="https://img.shields.io/badge/VS%20Code-007ACC?style=for-the-badge&logo=visualstudiocode&logoColor=white" />
</p>

<p align="center">
  <img src="https://komarev.com/ghpvc/?username=ChamathkaGawarammana&repo=Fuel-Efficiency-of-Vessels-EDA&style=for-the-badge&color=blueviolet" />
</p>

---

## 🚢 About this project

This project predicts a vessel's fuel consumption (`Consumer_Total_MomentaryFuel`, in metric tons/hour) from real engine, propulsion, and weather data, using a trained Random Forest Regressor. It's the first layer of a larger fuel-and-route-optimization system, and is also wrapped in a Streamlit app for interactive testing.

## 🔍 Pipeline

1. **Exploratory Data Analysis (EDA)**
   105,422 rows × 22 columns of real engine, propulsion, and weather data. Identified available fields (ship speed, heading/bearing, shaft power, sea floor depth, wind/wave/swell/current conditions), confirmed missing-value patterns, and investigated the ~19% missing `Propeller_Starboard_ShaftPower` — confirmed it reflects genuine single-engine operation (Port == Total whenever Starboard is missing), not sensor failure.

2. **Feature Engineering**
   Built new variables from the raw data: speed-based features (slip ratio, speed², speed³), relative wind/wave/swell/current angles and headwind components, Beaufort wind category, sea-state index, engine efficiency ratios, and interaction terms — while explicitly excluding features that would leak the target (e.g. values derived from fuel consumption itself).

3. **Model Training**
   Trained and compared **Linear Regression** and **Random Forest Regressor**, selecting Random Forest for its stronger test performance. Standardization was intentionally omitted for Random Forest (scale-invariant by design) but applied for Linear Regression (for numerical stability and interpretable coefficients).

4. **Evaluation**
   - **Test RMSE:** 0.0241
   - **Test R²:** 0.997

5. **Interactive Demo**
   A Streamlit app with scenario presets (Calm / Typical / Rough), live sliders for ship and weather conditions, a fuel-consumption gauge, and model performance info — letting anyone test the model without writing code.

## 🛠️ Key Fixes Along the Way

- Corrected wind speed/gust units (recorded in m/s, converted to knots)
- Resolved missing-value edge cases (e.g. `slip_ratio`'s 0/0 division when a ship is stationary)
- Removed target-leakage features from the model's inputs
- Handled infinite values from divide-by-zero before training
- Verified the target's real-world unit (metric tons/hour) via a physics-based sanity check

## 🧰 Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn (Random Forest, Linear Regression, StandardScaler) |
| Model persistence | Joblib |
| Demo / UI | Streamlit |
| Development environment | VS Code, Jupyter Notebooks, Google Colab |

---

*Part of a larger project extending into AIS-based route optimization (graph-based pathfinding with Dijkstra/A*, interactive map visualization).*

<p align="center">
  <a href="https://www.linkedin.com/in/YOUR-HANDLE"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" /></a>
  <a href="mailto:YOUR-EMAIL"><img src="https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white" /></a>
</p>
