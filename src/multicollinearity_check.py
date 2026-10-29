"""
Feature selection step (AFTER feature engineering): check correlation
BETWEEN features (multicollinearity), not between features and the
target - that's a different, correct check than feature-vs-target
correlation, which is misleading for tree models.

Standalone script - loads everything itself. Run from the src folder:
    python multicollinearity_check.py
"""

import os
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ============================================================
# Paths - same conventions as route_graph.py
# ============================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_FOLDER = os.environ.get("VESSEL_DATA_FOLDER", os.path.join(PROJECT_ROOT, "datasets", "cleaned"))
MODEL_FOLDER = os.environ.get("VESSEL_MODEL_FOLDER", os.path.join(os.path.dirname(PROJECT_ROOT), "ML Model"))

FEATURES_FILE = os.path.join(DATA_FOLDER, "engine_propulsion_weather_features.csv")
MODEL_PATH = os.path.join(MODEL_FOLDER, "Vessel_Fuel_XGBoost.json")

TARGET = "Consumer_Total_MomentaryFuel"
LEAKAGE_COLS = ["specific_fuel_consumption", "fuel_per_nm"]
HIGH_MISSING_COLS = ["Propeller_Starboard_ShaftPower", "port_starboard_power_diff"]

CORRELATION_THRESHOLD = 0.90  # feature pairs above this are considered redundant

# ============================================================
# 1. Load the engineered dataset and rebuild X/y (same logic as training)
# ============================================================
df = pd.read_csv(FEATURES_FILE)
df["slip_ratio"] = df["slip_ratio"].fillna(0)

drop_cols = [TARGET] + LEAKAGE_COLS + HIGH_MISSING_COLS
X = df.drop(columns=[c for c in drop_cols if c in df.columns])
y = df[TARGET]

X = X.replace([np.inf, -np.inf], np.nan)
combined = pd.concat([X, y], axis=1).dropna()
X = combined.drop(columns=[TARGET])
y = combined[TARGET]

print(f"X shape after cleaning: {X.shape}")

# ============================================================
# 2. Load your already-trained tuned model, for feature importances
# ============================================================
xgb_model = XGBRegressor()
xgb_model.load_model(MODEL_PATH)
print(f"Loaded model from {MODEL_PATH}")

# ============================================================
# 3. Feature-to-feature correlation matrix
# ============================================================
corr_matrix = X.corr().abs()
upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

high_corr_pairs = []
for col in upper_triangle.columns:
    for row in upper_triangle.index:
        value = upper_triangle.loc[row, col]
        if pd.notna(value) and value >= CORRELATION_THRESHOLD:
            high_corr_pairs.append((row, col, value))

high_corr_pairs.sort(key=lambda x: -x[2])

print(f"\nFound {len(high_corr_pairs)} feature pairs with correlation >= {CORRELATION_THRESHOLD}:\n")
for f1, f2, val in high_corr_pairs:
    print(f"  {f1}  <->  {f2}   (correlation: {val:.3f})")

# ============================================================
# 4. For each redundant pair, drop whichever feature the model relies
# on LESS (keep the stronger one)
# ============================================================
importances = pd.Series(xgb_model.feature_importances_, index=X.columns)

features_to_drop = set()
for f1, f2, val in high_corr_pairs:
    if f1 in features_to_drop or f2 in features_to_drop:
        continue
    if importances[f1] >= importances[f2]:
        features_to_drop.add(f2)
    else:
        features_to_drop.add(f1)

print(f"\n{len(features_to_drop)} features recommended for removal (redundant with a stronger feature):")
for f in sorted(features_to_drop):
    print(f"  {f}  (importance: {importances[f]:.4f})")

final_features = [c for c in X.columns if c not in features_to_drop]
print(f"\nFinal feature count: {len(X.columns)} -> {len(final_features)}")

# ============================================================
# 5. Empirically validate: train on full features vs reduced features,
# compare accuracy directly
# ============================================================
X_train_full, X_test_full, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_full = XGBRegressor(n_estimators=200, random_state=42)
model_full.fit(X_train_full, y_train)
pred_full = model_full.predict(X_test_full)
rmse_full = np.sqrt(mean_squared_error(y_test, pred_full))
r2_full = r2_score(y_test, pred_full)

X_train_reduced = X_train_full[final_features]
X_test_reduced = X_test_full[final_features]
model_reduced = XGBRegressor(n_estimators=200, random_state=42)
model_reduced.fit(X_train_reduced, y_train)
pred_reduced = model_reduced.predict(X_test_reduced)
rmse_reduced = np.sqrt(mean_squared_error(y_test, pred_reduced))
r2_reduced = r2_score(y_test, pred_reduced)

print(f"\n--- Full features ({X.shape[1]}) ---")
print(f"RMSE: {rmse_full:.5f}   R2: {r2_full:.5f}")
print(f"\n--- Reduced features ({len(final_features)}) ---")
print(f"RMSE: {rmse_reduced:.5f}   R2: {r2_reduced:.5f}")
print(f"\nDifference: RMSE {rmse_reduced - rmse_full:+.5f}   R2 {r2_reduced - r2_full:+.5f}")