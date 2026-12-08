import os
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. EXACT PATHS
DATA_PATH = r"D:\Chama\3rd year project dataset\Fuel Efficiency of Vessels EDA\datasets\cleaned\engine_propulsion_weather_features.csv"
RANKING_PATH = r"D:\Chama\3rd year project dataset\Fuel Efficiency of Vessels EDA\src\reduction_output\shap_ranking_all.csv"
OUTPUT_PATH = r"D:\Chama\3rd year project dataset\Fuel Efficiency of Vessels EDA\datasets\cleaned\reduced_dataset_top12.csv"
TARGET = "Consumer_Total_MomentaryFuel"

# 2. LOAD & CLEAN INFINITIES
df = pd.read_csv(DATA_PATH).dropna(subset=[TARGET]).reset_index(drop=True)
shap_df = pd.read_csv(RANKING_PATH, index_col=0)

# Replace inf/-inf from zero-speed divisions with NaN
df = df.replace([np.inf, -np.inf], np.nan)

X_full = df.drop(columns=[TARGET]).select_dtypes(include=[np.number])
y = df[TARGET]

# 3. REMOVE TARGET LEAKAGE COLUMNS
LEAKAGE_COLS = [
    c
    for c in ["specific_fuel_consumption", "fuel_per_nm"]
    if c in X_full.columns
]
print(f"Dropped target-leakage columns: {LEAKAGE_COLS}")

ranked_features = [
    f
    for f in shap_df.index
    if f in X_full.columns and f not in LEAKAGE_COLS
]

# 4. REMOVE NEAR-DUPLICATE COLLINEAR FEATURES (|r| > 0.98)
corr_matrix = X_full[ranked_features].corr().abs()
kept_uncorrelated = []
dropped_corr = []

for feat in ranked_features:
    if any(corr_matrix.loc[feat, kept] > 0.98 for kept in kept_uncorrelated):
        dropped_corr.append(feat)
    else:
        kept_uncorrelated.append(feat)

print(
    f"Dropped {len(dropped_corr)} collinear duplicate features (|r| > 0.98):"
    f" {dropped_corr}"
)

# 5. SELECT TOP 12 FEATURES (Reduces 44 -> 12, well below original 22)
TOP_K = 12
final_features = kept_uncorrelated[:TOP_K]

print(f"\nFinal Selected {len(final_features)} Features:")
for i, f in enumerate(final_features, 1):
    print(f"  {i:2d}. {f}")

# Save reduced dataset into datasets\cleaned
df_reduced = df[final_features + [TARGET]]
df_reduced.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved cleaned dataset ({df_reduced.shape}) to:\n  {OUTPUT_PATH}")


# 6. EVALUATE FULL (LEAKAGE-FREE) VS REDUCED ON BOTH SPLITS
def evaluate_splits(X_data, y_data, label):
    # A) Random Split
    X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(
        X_data, y_data, test_size=0.2, random_state=42
    )
    model_r = lgb.LGBMRegressor(random_state=42, verbose=-1)
    model_r.fit(X_tr_r, y_tr_r)
    pred_r = model_r.predict(X_te_r)
    rmse_r = np.sqrt(mean_squared_error(y_te_r, pred_r))
    r2_r = r2_score(y_te_r, pred_r)

    # B) Time-Ordered Split (First 80% train, Last 20% test)
    n = int(len(X_data) * 0.8)
    X_tr_t, X_te_t = X_data.iloc[:n], X_data.iloc[n:]
    y_tr_t, y_te_t = y_data.iloc[:n], y_data.iloc[n:]
    model_t = lgb.LGBMRegressor(random_state=42, verbose=-1)
    model_t.fit(X_tr_t, y_tr_t)
    pred_t = model_t.predict(X_te_t)
    rmse_t = np.sqrt(mean_squared_error(y_te_t, pred_t))
    r2_t = r2_score(y_te_t, pred_t)

    return {
        "Feature Set": label,
        "Features": X_data.shape[1],
        "Random RMSE": round(rmse_r, 5),
        "Random R2": round(r2_r, 5),
        "Time-Split RMSE": round(rmse_t, 5),
        "Time-Split R2": round(r2_t, 5),
    }


results = [
    evaluate_splits(X_full[ranked_features], y, "All Engineered (Leakage-Free)"),
    evaluate_splits(X_full[final_features], y, f"Reduced Top {TOP_K}"),
]

print("\n=== VIVA COMPARISON TABLE ===")
print(pd.DataFrame(results).to_string(index=False))