"""
SHAP feature analysis for the vessel fuel project.

What this script does:
  STEP 1  SHAP on the raw data WITHOUT the power columns
  STEP 2  SHAP on your engineered features (40) and drop the useless ones
  STEP 3  Compare RMSE: all raw vs no-power vs engineered vs reduced

Install first (once):
    pip install pandas numpy shap lightgbm scikit-learn matplotlib
"""

import os
import numpy as np
import pandas as pd
import shap
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")                      # saves plots to files
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------------------------------------------------
# SETTINGS  (change these)
# ----------------------------------------------------------------------
RAW_PATH = "../datasets/cleaned/engine_propulsion_weather_dataset.csv"

# Put the path of your engineered file (the one with 40 features).
# It must contain the target column. Leave as None to skip STEP 2.
ENGINEERED_PATH = None        # e.g. "engineered_features.csv"

TARGET = "Consumer_Total_MomentaryFuel"

POWER_COLS = [
    "Consumer_Total_ShaftPower",
    "Propeller_Port_ShaftPower",
    "Propeller_Starboard_ShaftPower",
    "Propeller_Total_ShaftPower",
]

KEEP_SHARE = 0.95      # keep features that make up 95% of total SHAP
SHAP_ROWS = 3000       # rows used to calculate SHAP (more = slower)
TEST_SIZE = 0.20       # last 20% of rows = test set (time order)
OUT_DIR = "shap_output"
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------------------------------------
def split_xy(df, target):
    """Drop rows with no target, return X and y."""
    df = df.dropna(subset=[target])
    return df.drop(columns=[target]), df[target]


def time_split(X, y, test_size):
    """Split by time order (no shuffling), because rows are a time series."""
    n = int(len(X) * (1 - test_size))
    return X.iloc[:n], X.iloc[n:], y.iloc[:n], y.iloc[n:]


def fit_model(X_train, y_train):
    model = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        random_state=42, verbose=-1,
    )
    model.fit(X_train, y_train)
    return model


def shap_importance(model, X_train, name):
    """Calculate SHAP, save plots, return importance table."""
    sample = X_train.sample(min(SHAP_ROWS, len(X_train)), random_state=1)
    shap_values = shap.TreeExplainer(model).shap_values(sample)

    imp = (pd.Series(np.abs(shap_values).mean(axis=0), index=X_train.columns)
           .sort_values(ascending=False))
    imp.to_csv(f"{OUT_DIR}/{name}_shap_importance.csv", header=["mean_abs_shap"])

    n_show = min(25, X_train.shape[1])
    plt.figure()
    shap.summary_plot(shap_values, sample, plot_type="bar",
                      show=False, max_display=n_show)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{name}_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_values, sample, show=False, max_display=n_show)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{name}_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    return imp


def run_scenario(X, y, name):
    """Train, score on test set, run SHAP (on train data). Returns results."""
    X_tr, X_te, y_tr, y_te = time_split(X, y, TEST_SIZE)
    model = fit_model(X_tr, y_tr)
    pred = model.predict(X_te)
    rmse = mean_squared_error(y_te, pred) ** 0.5
    r2 = r2_score(y_te, pred)
    imp = shap_importance(model, X_tr, name)
    print(f"{name:<28} features={X.shape[1]:<3} RMSE={rmse:.4f}  R2={r2:.4f}")
    return {"name": name, "n_features": X.shape[1], "rmse": rmse, "r2": r2,
            "importance": imp}


def pick_features(imp, share=KEEP_SHARE):
    """Keep the top features that together make up `share` of total SHAP."""
    cum = imp.cumsum() / imp.sum()
    n_keep = int((cum < share).sum()) + 1
    return list(imp.index[:n_keep])


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
results = []

# ---- Raw data ----
X_raw, y_raw = split_xy(pd.read_csv(RAW_PATH), TARGET)

# Baseline: all raw features
results.append(run_scenario(X_raw, y_raw, "1_raw_all"))

# STEP 1: remove power columns
X_nopower = X_raw.drop(columns=[c for c in POWER_COLS if c in X_raw.columns])
res_nopower = run_scenario(X_nopower, y_raw, "2_raw_no_power")
results.append(res_nopower)
print("\nTop 10 features WITHOUT power columns:")
print(res_nopower["importance"].head(10).round(5).to_string(), "\n")

# STEP 2: engineered features
if ENGINEERED_PATH:
    X_eng, y_eng = split_xy(pd.read_csv(ENGINEERED_PATH), TARGET)
    res_eng = run_scenario(X_eng, y_eng, "3_engineered_all")
    results.append(res_eng)

    keep = pick_features(res_eng["importance"])
    dropped = [c for c in X_eng.columns if c not in keep]
    print(f"\nKeeping {len(keep)} of {X_eng.shape[1]} engineered features")
    print("Dropped:", dropped, "\n")
    pd.Series(keep).to_csv(f"{OUT_DIR}/kept_features.csv", index=False,
                           header=["feature"])

    results.append(run_scenario(X_eng[keep], y_eng, "4_engineered_reduced"))
else:
    print("ENGINEERED_PATH is None -> STEP 2 skipped.\n")

# STEP 3: comparison table
summary = pd.DataFrame([{k: r[k] for k in ("name", "n_features", "rmse", "r2")}
                        for r in results])
summary.to_csv(f"{OUT_DIR}/rmse_comparison.csv", index=False)
print("\n=== RMSE comparison ===")
print(summary.round(4).to_string(index=False))
print(f"\nAll plots and tables saved in the '{OUT_DIR}' folder.")