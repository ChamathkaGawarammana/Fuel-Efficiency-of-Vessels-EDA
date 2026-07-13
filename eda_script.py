"""
Complete Exploratory Data Analysis
Combined Sea Weather Dataset - Colombo Port
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats

sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.dpi": 130,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "font.size": 10,
    "figure.facecolor": "white",
})

COLORS = {"wave_height (m)": "#1f77b4", "wave_period (s)": "#2ca02c",
          "wind_speed_10m (m/s)": "#d62728", "ocean_current_velocity (m/s)": "#9467bd"}
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../reports/Figures"))
os.makedirs(OUT, exist_ok=True)

# # 1. LOAD & PREP
# # -----------------------------------------------------------------
df = pd.read_csv(os.path.join(SCRIPT_DIR, "../../datasets/raw/final_sea_weather_data_combined.csv"))

OUT = "/home/claude/eda_plots"

# ---------------------------------------------------------------
# 1. LOAD & PREP
# ---------------------------------------------------------------
df = pd.read_csv('/mnt/user-data/outputs/final_sea_weather_data_combined.csv')
df['time'] = pd.to_datetime(df['time'])
df['year'] = df['time'].dt.year
df['month'] = df['time'].dt.month
df['month_name'] = df['time'].dt.strftime('%b')
df['hour'] = df['time'].dt.hour
df['dayofweek'] = df['time'].dt.day_name()
df['date'] = df['time'].dt.date

numcols = ['wave_height (m)', 'wave_period (s)', 'wind_speed_10m (m/s)', 'ocean_current_velocity (m/s)']

print("="*70)
print("1. STRUCTURE")
print("="*70)
print(df.shape)
print(df.dtypes)

# ---------------------------------------------------------------
# 2. MISSING VALUE HEATMAP / MATRIX
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1.3, 1]})

miss = df[numcols].isna()
sample = miss.iloc[::20]  # downsample for visibility
ax = axes[0]
im = ax.imshow(sample.T.astype(int), aspect='auto', cmap='Reds', interpolation='nearest')
ax.set_yticks(range(len(numcols)))
ax.set_yticklabels([LABELS[c] for c in numcols], fontsize=9)
ax.set_xlabel("Record index (downsampled)")
ax.set_title("Missing Value Map (red = missing)")

ax = axes[1]
misspct = (df[numcols].isna().sum() / len(df) * 100)
bars = ax.barh([LABELS[c] for c in numcols], misspct.values, color=[COLORS[c] for c in numcols])
ax.set_xlabel("% Missing")
ax.set_title("Missing Value % by Variable")
ax.set_xlim(0, max(1, misspct.max() * 1.4))
for b, v in zip(bars, misspct.values):
    ax.text(b.get_width() + 0.01, b.get_y() + b.get_height()/2, f"{v:.2f}%", va='center', fontsize=9)

plt.tight_layout()
plt.savefig(f"{OUT}/01_missing_values.png", bbox_inches='tight')
plt.close()
print("Saved 01_missing_values.png")

# ---------------------------------------------------------------
# 3. UNIVARIATE: HISTOGRAM + KDE + BOXPLOT for each variable
# ---------------------------------------------------------------
fig, axes = plt.subplots(4, 2, figsize=(12, 16))
for i, c in enumerate(numcols):
    data = df[c].dropna()
    ax_h = axes[i, 0]
    ax_h.hist(data, bins=50, color=COLORS[c], alpha=0.75, edgecolor='white', linewidth=0.3, density=True)
    kde = stats.gaussian_kde(data)
    xs = np.linspace(data.min(), data.max(), 300)
    ax_h.plot(xs, kde(xs), color='black', linewidth=1.5, label='KDE')
    ax_h.axvline(data.mean(), color='darkorange', linestyle='--', linewidth=1.3, label=f'Mean={data.mean():.2f}')
    ax_h.axvline(data.median(), color='green', linestyle='--', linewidth=1.3, label=f'Median={data.median():.2f}')
    ax_h.set_title(f"{LABELS[c]} — Distribution")
    ax_h.set_xlabel(LABELS[c])
    ax_h.set_ylabel("Density")
    ax_h.legend(fontsize=8)

    ax_b = axes[i, 1]
    bp = ax_b.boxplot(data, vert=False, patch_artist=True, widths=0.5,
                       flierprops=dict(marker='o', markersize=2.5, markerfacecolor='red', alpha=0.4, markeredgewidth=0))
    for patch in bp['boxes']:
        patch.set_facecolor(COLORS[c])
        patch.set_alpha(0.6)
    ax_b.set_title(f"{LABELS[c]} — Boxplot (Outlier View)")
    ax_b.set_xlabel(LABELS[c])
    ax_b.set_yticks([])
    skew = stats.skew(data)
    kurt = stats.kurtosis(data)
    ax_b.text(0.98, 0.9, f"Skew={skew:.2f}\nKurt={kurt:.2f}", transform=ax_b.transAxes,
              ha='right', va='top', fontsize=8.5, bbox=dict(boxstyle='round', fc='white', alpha=0.8))

plt.tight_layout()
plt.savefig(f"{OUT}/02_univariate_distributions.png", bbox_inches='tight')
plt.close()
print("Saved 02_univariate_distributions.png")

# ---------------------------------------------------------------
# 4. TIME SERIES: full series + 30-day rolling mean
# ---------------------------------------------------------------
fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)
for i, c in enumerate(numcols):
    ax = axes[i]
    ax.plot(df['time'], df[c], color=COLORS[c], alpha=0.25, linewidth=0.4, label='Hourly')
    roll = df.set_index('time')[c].rolling('30D', min_periods=24).mean()
    ax.plot(roll.index, roll.values, color='black', linewidth=1.4, label='30-day rolling mean')
    ax.set_ylabel(LABELS[c], fontsize=9.5)
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title(LABELS[c] + " — Full Time Series (2023–2025)", fontsize=11)
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{OUT}/03_time_series.png", bbox_inches='tight')
plt.close()
print("Saved 03_time_series.png")

# ---------------------------------------------------------------
# 5. SEASONALITY: monthly boxplots
# ---------------------------------------------------------------
month_order = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for ax, c in zip(axes.flat, numcols):
    data = [df.loc[df['month_name'] == m, c].dropna() for m in month_order]
    bp = ax.boxplot(data, labels=month_order, patch_artist=True, showfliers=True,
                     flierprops=dict(marker='o', markersize=2, alpha=0.3))
    for patch in bp['boxes']:
        patch.set_facecolor(COLORS[c])
        patch.set_alpha(0.6)
    ax.set_title(f"{LABELS[c]} by Month (Seasonality)")
    ax.set_ylabel(LABELS[c])
    ax.tick_params(axis='x', rotation=0, labelsize=8.5)
plt.tight_layout()
plt.savefig(f"{OUT}/04_seasonality_monthly.png", bbox_inches='tight')
plt.close()
print("Saved 04_seasonality_monthly.png")

# ---------------------------------------------------------------
# 6. CORRELATION HEATMAP
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 5.5))
corr = df[numcols].corr()
sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            xticklabels=[LABELS[c] for c in numcols], yticklabels=[LABELS[c] for c in numcols],
            linewidths=0.5, linecolor='white', cbar_kws={'label': "Pearson's r"}, ax=ax)
ax.set_title("Correlation Matrix (Pearson)")
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig(f"{OUT}/05_correlation_heatmap.png", bbox_inches='tight')
plt.close()
print("Saved 05_correlation_heatmap.png")

# ---------------------------------------------------------------
# 7. PAIRWISE SCATTER MATRIX (sampled for readability)
# ---------------------------------------------------------------
sample_df = df[numcols].dropna().sample(3000, random_state=42)
g = sns.PairGrid(sample_df, diag_sharey=False, height=2.4)
g.map_lower(sns.scatterplot, s=6, alpha=0.25, color="#1f77b4")
g.map_diag(sns.histplot, kde=True, color="#1f77b4")
g.map_upper(lambda x, y, **kws: plt.gca().annotate(f"r={np.corrcoef(x,y)[0,1]:.2f}",
            xy=(0.5, 0.5), xycoords='axes fraction', ha='center', va='center', fontsize=13, fontweight='bold'))
for ax, lab in zip(g.axes[-1, :], [LABELS[c] for c in numcols]):
    ax.set_xlabel(lab, fontsize=9)
for ax, lab in zip(g.axes[:, 0], [LABELS[c] for c in numcols]):
    ax.set_ylabel(lab, fontsize=9)
g.fig.suptitle("Pairwise Relationships (n=3,000 sampled points)", y=1.02, fontweight='bold')
g.savefig(f"{OUT}/06_pairwise_scatter.png", bbox_inches='tight')
plt.close()
print("Saved 06_pairwise_scatter.png")

# ---------------------------------------------------------------
# 8. HOURLY (DIURNAL) PATTERN
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for ax, c in zip(axes.flat, numcols):
    hourly_mean = df.groupby('hour')[c].mean()
    hourly_std = df.groupby('hour')[c].std()
    ax.plot(hourly_mean.index, hourly_mean.values, color=COLORS[c], marker='o', markersize=4, linewidth=1.8)
    ax.fill_between(hourly_mean.index, hourly_mean - hourly_std, hourly_mean + hourly_std, color=COLORS[c], alpha=0.15)
    ax.set_title(f"{LABELS[c]} — Diurnal (Hourly) Pattern")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel(LABELS[c])
    ax.set_xticks(range(0, 24, 3))
plt.tight_layout()
plt.savefig(f"{OUT}/07_diurnal_pattern.png", bbox_inches='tight')
plt.close()
print("Saved 07_diurnal_pattern.png")

# ---------------------------------------------------------------
# 9. OUTLIER SUMMARY VISUAL (IQR bounds vs data)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
for ax, c in zip(axes, numcols):
    data = df[c].dropna()
    q1, q3 = data.quantile(.25), data.quantile(.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5*iqr, q3 + 1.5*iqr
    ax.scatter(range(len(data)), data.values, s=2, alpha=0.15, color=COLORS[c])
    ax.axhline(upper, color='red', linestyle='--', linewidth=1, label=f'Upper fence={upper:.2f}')
    ax.axhline(lower, color='red', linestyle='--', linewidth=1, label=f'Lower fence={lower:.2f}')
    n_out = ((data < lower) | (data > upper)).sum()
    ax.set_title(f"{LABELS[c]}\nOutliers: {n_out} ({n_out/len(data)*100:.2f}%)", fontsize=10)
    ax.set_xlabel("Record index")
    ax.legend(fontsize=7, loc='upper left')
plt.tight_layout()
plt.savefig(f"{OUT}/08_outlier_scatter.png", bbox_inches='tight')
plt.close()
print("Saved 08_outlier_scatter.png")

# ---------------------------------------------------------------
# 10. NORMALITY TESTS (D'Agostino K^2 - robust for large n)
# ---------------------------------------------------------------
print("\n" + "="*70)
print("NORMALITY TESTS (D'Agostino-Pearson)")
print("="*70)
for c in numcols:
    data = df[c].dropna()
    stat, p = stats.normaltest(data)
    print(f"{c}: statistic={stat:.2f}, p-value={p:.6f} -> {'NOT normal' if p<0.05 else 'Normal'} (alpha=0.05)")

# ---------------------------------------------------------------
# 11. YEARLY / MONTHLY TABLES (for cross-check, already have but recompute)
# ---------------------------------------------------------------
print("\n" + "="*70)
print("YEARLY SUMMARY")
print("="*70)
print(df.groupby('year')[numcols].agg(['mean','std','min','max']).round(3))

print("\nDone.")
