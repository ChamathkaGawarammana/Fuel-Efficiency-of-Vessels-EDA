"""
Feature reduction for the vessel fuel project (40 engineered features).

Steps:
  1. Train a model on ALL features  -> baseline RMSE and R2
  2. Rank features with SHAP
  3. Remove redundant (highly correlated) features, keep the higher SHAP one
  4. Remove low-SHAP features (number to keep is chosen on a VALIDATION set)
  5. Report final RMSE and R2 on the untouched TEST set

Install first (once):
    pip install pandas numpy shap lightgbm scikit-learn matplotlib
"""

import os
import numpy as np
import pandas as pd
import shap
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------------------------------------------------
# SETTINGS  (change these)
# ----------------------------------------------------------------------
ENGINEERED_PATH = "../datasets/cleaned/engine_propulsion_weather_features.csv"   # your file with 40 features
TARGET = "Consumer_Total_MomentaryFuel"

# True  = also remove every column that has "ShaftPower" in its name
# False = keep them
DROP_POWER_FEATURES = False

CORR_LIMIT = 0.95      # two features with |correlation| above this = redundant
TOLERANCE = 0.01       # accept a smaller model if val RMSE is within 1% of best
SHAP_ROWS = 3000
OUT_DIR = "reduction_output"
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------
def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred) ** 0.5


def fit(X, y):
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          random_state=42, verbose=-1)
    m.fit(X, y)
    return m


def score(cols, name, data):
    """Train on train set, return RMSE and R2 on validation and test sets."""
    m = fit(data["Xtr"][cols], data["ytr"])
    pv = m.predict(data["Xva"][cols])
    pt = m.predict(data["Xte"][cols])
    return {"name": name, "n_features": len(cols),
            "val_rmse": rmse(data["yva"], pv), "val_r2": r2_score(data["yva"], pv),
            "test_rmse": rmse(data["yte"], pt), "test_r2": r2_score(data["yte"], pt)}


def shap_rank(cols, data):
    """Mean |SHAP| per feature, calculated on TRAIN rows only."""
    m = fit(data["Xtr"][cols], data["ytr"])
    sample = data["Xtr"][cols].sample(min(SHAP_ROWS, len(data["Xtr"])), random_state=1)
    sv = shap.TreeExplainer(m).shap_values(sample)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
    return imp, sv, sample


def save_plots(sv, sample, name):
    n_show = min(25, sample.shape[1])
    for kind, fname in (("bar", "bar"), (None, "beeswarm")):
        plt.figure()
        shap.summary_plot(sv, sample, plot_type=kind, show=False, max_display=n_show)
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/{name}_{fname}.png", dpi=150, bbox_inches="tight")
        plt.close()


# ----------------------------------------------------------------------
# LOAD AND SPLIT  (time order: 60% train, 20% validation, 20% test)
# ----------------------------------------------------------------------
df = pd.read_csv(ENGINEERED_PATH).dropna(subset=[TARGET]).reset_index(drop=True)
X, y = df.drop(columns=[TARGET]), df[TARGET]

if DROP_POWER_FEATURES:
    power = [c for c in X.columns if "ShaftPower" in c]
    X = X.drop(columns=power)
    print(f"Removed {len(power)} power features: {power}\n")

n = len(X)
a, b = int(n * 0.6), int(n * 0.8)
data = {"Xtr": X.iloc[:a], "ytr": y.iloc[:a],
        "Xva": X.iloc[a:b], "yva": y.iloc[a:b],
        "Xte": X.iloc[b:], "yte": y.iloc[b:]}

all_cols = list(X.columns)
results = []

# ----------------------------------------------------------------------
# STEP 1: baseline with all features
# ----------------------------------------------------------------------
results.append(score(all_cols, f"all_{len(all_cols)}_features", data))

# ----------------------------------------------------------------------
# STEP 2: SHAP ranking of all features
# ----------------------------------------------------------------------
imp_all, sv, sample = shap_rank(all_cols, data)
imp_all.to_csv(f"{OUT_DIR}/shap_ranking_all.csv", header=["mean_abs_shap"])
save_plots(sv, sample, "all_features")
print("Top 10 by SHAP:\n", imp_all.head(10).round(5).to_string(), "\n")

# ----------------------------------------------------------------------
# STEP 3: remove redundant features (multicollinearity check)
#         For each highly correlated pair, drop the one with lower SHAP.
# ----------------------------------------------------------------------
corr = data["Xtr"][all_cols].corr().abs()
dropped_corr = []
for f in imp_all.index:                       # go from best SHAP to worst
    if f in dropped_corr:
        continue
    for other in imp_all.index:
        if other != f and other not in dropped_corr and corr.loc[f, other] > CORR_LIMIT:
            dropped_corr.append(other)        # 'other' has lower SHAP than f
keep_corr = [c for c in imp_all.index if c not in dropped_corr]
print(f"Correlation step: dropped {len(dropped_corr)}, kept {len(keep_corr)}")
pd.Series(dropped_corr, name="dropped_for_correlation").to_csv(
    f"{OUT_DIR}/dropped_for_correlation.csv", index=False)
results.append(score(keep_corr, f"after_corr_{len(keep_corr)}_features", data))

# ----------------------------------------------------------------------
# STEP 4: remove low-SHAP features
#         Try keeping top-k features; choose k using VALIDATION RMSE.
# ----------------------------------------------------------------------
imp2, sv2, sample2 = shap_rank(keep_corr, data)       # re-rank after removal
ks = sorted({k for k in [3, 5, 8, 10, 12, 15, 20, 25, 30, 35, len(keep_corr)]
             if k <= len(keep_corr)})
sweep = [score(list(imp2.index[:k]), f"top_{k}", data) for k in ks]
sweep_df = pd.DataFrame(sweep)
sweep_df.to_csv(f"{OUT_DIR}/topk_sweep.csv", index=False)

best_val = sweep_df["val_rmse"].min()
ok = sweep_df[sweep_df["val_rmse"] <= best_val * (1 + TOLERANCE)]
best_k = int(ok["n_features"].min())                  # smallest good model
final_cols = list(imp2.index[:best_k])
print(f"\nChosen k = {best_k} features (smallest model within "
      f"{TOLERANCE:.0%} of best validation RMSE)")
pd.Series(final_cols, name="feature").to_csv(f"{OUT_DIR}/final_features.csv", index=False)
results.append(score(final_cols, f"final_{best_k}_features", data))

# Plot: RMSE vs number of features
plt.figure(figsize=(6, 4))
plt.plot(sweep_df["n_features"], sweep_df["val_rmse"], "o-", label="validation")
plt.plot(sweep_df["n_features"], sweep_df["test_rmse"], "s--", label="test")
plt.axvline(best_k, color="gray", ls=":")
plt.xlabel("Number of features (top by SHAP)")
plt.ylabel("RMSE")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/rmse_vs_features.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------
# STEP 5: final comparison
# ----------------------------------------------------------------------
final = pd.DataFrame(results)
final.to_csv(f"{OUT_DIR}/final_comparison.csv", index=False)
print("\n=== FINAL COMPARISON (test set is the one to report) ===")
print(final[["name", "n_features", "test_rmse", "test_r2",
             "val_rmse", "val_r2"]].round(4).to_string(index=False))
print(f"\nFiles saved in '{OUT_DIR}'.")