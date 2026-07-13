"""
Complete Exploratory Data Analysis
Combined Sea Weather Dataset - Colombo Port

Usage:
    python eda_script.py
    python eda_script.py --data path/to/data.csv --out path/to/figures

Defaults (no arguments needed) assume this repo layout:
    <repo_root>/
        data/final_sea_weather_data_combined.csv
        scripts/eda_script.py   <- this file
        outputs/figures/        <- created automatically
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")  # headless-safe backend; does not require a display

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "final_sea_weather_data_combined.csv")
DEFAULT_OUT_DIR = os.path.join(SCRIPT_DIR, "..", "outputs", "figures")

NUMERIC_COLUMNS = [
    "wave_height (m)",
    "wave_period (s)",
    "wind_speed_10m (m/s)",
    "ocean_current_velocity (m/s)",
]

COLORS = {
    "wave_height (m)": "#1f77b4",
    "wave_period (s)": "#2ca02c",
    "wind_speed_10m (m/s)": "#d62728",
    "ocean_current_velocity (m/s)": "#9467bd",
}

LABELS = {
    "wave_height (m)": "Wave Height (m)",
    "wave_period (s)": "Wave Period (s)",
    "wind_speed_10m (m/s)": "Wind Speed 10m (m/s)",
    "ocean_current_velocity (m/s)": "Ocean Current Velocity (m/s)",
}

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def parse_args():
    parser = argparse.ArgumentParser(description="Run the sea weather EDA pipeline.")
    parser.add_argument(
        "--data",
        default=DEFAULT_DATA_PATH,
        help=f"Path to the combined CSV dataset (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT_DIR,
        help=f"Directory to save output figures (default: {DEFAULT_OUT_DIR})",
    )
    return parser.parse_args()


def set_plot_style():
    sns.set_style("whitegrid")
    plt.rcParams.update({
        "figure.dpi": 130,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "font.size": 10,
        "figure.facecolor": "white",
    })


def load_data(data_path):
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Could not find dataset at '{data_path}'.\n"
            f"Pass the correct location with --data, e.g.:\n"
            f"  python {os.path.basename(__file__)} --data path/to/final_sea_weather_data_combined.csv"
        )

    df = pd.read_csv(data_path)
    df["time"] = pd.to_datetime(df["time"])
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    df["month_name"] = df["time"].dt.strftime("%b")
    df["hour"] = df["time"].dt.hour
    df["dayofweek"] = df["time"].dt.day_name()
    df["date"] = df["time"].dt.date
    return df


def print_structure(df):
    print("=" * 70)
    print("1. STRUCTURE")
    print("=" * 70)
    print(df.shape)
    print(df.dtypes)


def plot_missing_values(df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})

    miss = df[NUMERIC_COLUMNS].isna()
    sample = miss.iloc[::20]  # downsample for visibility
    ax = axes[0]
    ax.imshow(sample.T.astype(int), aspect="auto", cmap="Reds", interpolation="nearest")
    ax.set_yticks(range(len(NUMERIC_COLUMNS)))
    ax.set_yticklabels([LABELS[c] for c in NUMERIC_COLUMNS], fontsize=9)
    ax.set_xlabel("Record index (downsampled)")
    ax.set_title("Missing Value Map (red = missing)")

    ax = axes[1]
    misspct = df[NUMERIC_COLUMNS].isna().sum() / len(df) * 100
    bars = ax.barh([LABELS[c] for c in NUMERIC_COLUMNS], misspct.values,
                    color=[COLORS[c] for c in NUMERIC_COLUMNS])
    ax.set_xlabel("% Missing")
    ax.set_title("Missing Value % by Variable")
    ax.set_xlim(0, max(1, misspct.max() * 1.4))
    for b, v in zip(bars, misspct.values):
        ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "01_missing_values.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved 01_missing_values.png")


def plot_univariate_distributions(df, out_dir):
    fig, axes = plt.subplots(4, 2, figsize=(12, 16))
    for i, c in enumerate(NUMERIC_COLUMNS):
        data = df[c].dropna()

        ax_h = axes[i, 0]
        ax_h.hist(data, bins=50, color=COLORS[c], alpha=0.75, edgecolor="white", linewidth=0.3, density=True)
        kde = stats.gaussian_kde(data)
        xs = np.linspace(data.min(), data.max(), 300)
        ax_h.plot(xs, kde(xs), color="black", linewidth=1.5, label="KDE")
        ax_h.axvline(data.mean(), color="darkorange", linestyle="--", linewidth=1.3, label=f"Mean={data.mean():.2f}")
        ax_h.axvline(data.median(), color="green", linestyle="--", linewidth=1.3, label=f"Median={data.median():.2f}")
        ax_h.set_title(f"{LABELS[c]} — Distribution")
        ax_h.set_xlabel(LABELS[c])
        ax_h.set_ylabel("Density")
        ax_h.legend(fontsize=8)

        ax_b = axes[i, 1]
        bp = ax_b.boxplot(
            data, vert=False, patch_artist=True, widths=0.5,
            flierprops=dict(marker="o", markersize=2.5, markerfacecolor="red", alpha=0.4, markeredgewidth=0),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(COLORS[c])
            patch.set_alpha(0.6)
        ax_b.set_title(f"{LABELS[c]} — Boxplot (Outlier View)")
        ax_b.set_xlabel(LABELS[c])
        ax_b.set_yticks([])
        skew = stats.skew(data)
        kurt = stats.kurtosis(data)
        ax_b.text(
            0.98, 0.9, f"Skew={skew:.2f}\nKurt={kurt:.2f}", transform=ax_b.transAxes,
            ha="right", va="top", fontsize=8.5, bbox=dict(boxstyle="round", fc="white", alpha=0.8),
        )

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "02_univariate_distributions.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved 02_univariate_distributions.png")


def plot_time_series(df, out_dir):
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)
    for i, c in enumerate(NUMERIC_COLUMNS):
        ax = axes[i]
        ax.plot(df["time"], df[c], color=COLORS[c], alpha=0.25, linewidth=0.4, label="Hourly")
        roll = df.set_index("time")[c].rolling("30D", min_periods=24).mean()
        ax.plot(roll.index, roll.values, color="black", linewidth=1.4, label="30-day rolling mean")
        ax.set_ylabel(LABELS[c], fontsize=9.5)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_title(LABELS[c] + " — Full Time Series", fontsize=11)

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "03_time_series.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved 03_time_series.png")


def plot_seasonality(df, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, c in zip(axes.flat, NUMERIC_COLUMNS):
        data = [df.loc[df["month_name"] == m, c].dropna() for m in MONTH_ORDER]
        bp = ax.boxplot(
            data, labels=MONTH_ORDER, patch_artist=True, showfliers=True,
            flierprops=dict(marker="o", markersize=2, alpha=0.3),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(COLORS[c])
            patch.set_alpha(0.6)
        ax.set_title(f"{LABELS[c]} by Month (Seasonality)")
        ax.set_ylabel(LABELS[c])
        ax.tick_params(axis="x", rotation=0, labelsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "04_seasonality_monthly.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved 04_seasonality_monthly.png")


def plot_correlation_heatmap(df, out_dir):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    corr = df[NUMERIC_COLUMNS].corr()
    sns.heatmap(
        corr, annot=True, fmt=".3f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        xticklabels=[LABELS[c] for c in NUMERIC_COLUMNS],
        yticklabels=[LABELS[c] for c in NUMERIC_COLUMNS],
        linewidths=0.5, linecolor="white", cbar_kws={"label": "Pearson's r"}, ax=ax,
    )
    ax.set_title("Correlation Matrix (Pearson)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "05_correlation_heatmap.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved 05_correlation_heatmap.png")


def plot_pairwise_scatter(df, out_dir, sample_size=3000, random_state=42):
    clean = df[NUMERIC_COLUMNS].dropna()
    sample_df = clean.sample(min(sample_size, len(clean)), random_state=random_state)

    g = sns.PairGrid(sample_df, diag_sharey=False, height=2.4)
    g.map_lower(sns.scatterplot, s=6, alpha=0.25, color="#1f77b4")
    g.map_diag(sns.histplot, kde=True, color="#1f77b4")
    g.map_upper(
        lambda x, y, **kws: plt.gca().annotate(
            f"r={np.corrcoef(x, y)[0, 1]:.2f}",
            xy=(0.5, 0.5), xycoords="axes fraction",
            ha="center", va="center", fontsize=13, fontweight="bold",
        )
    )
    for ax, lab in zip(g.axes[-1, :], [LABELS[c] for c in NUMERIC_COLUMNS]):
        ax.set_xlabel(lab, fontsize=9)
    for ax, lab in zip(g.axes[:, 0], [LABELS[c] for c in NUMERIC_COLUMNS]):
        ax.set_ylabel(lab, fontsize=9)

    g.fig.suptitle(f"Pairwise Relationships (n={len(sample_df):,} sampled points)", y=1.02, fontweight="bold")
    g.savefig(os.path.join(out_dir, "06_pairwise_scatter.png"), bbox_inches="tight")
    plt.close(g.fig)
    print("Saved 06_pairwise_scatter.png")


def plot_diurnal_pattern(df, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, c in zip(axes.flat, NUMERIC_COLUMNS):
        hourly_mean = df.groupby("hour")[c].mean()
        hourly_std = df.groupby("hour")[c].std()
        ax.plot(hourly_mean.index, hourly_mean.values, color=COLORS[c], marker="o", markersize=4, linewidth=1.8)
        ax.fill_between(hourly_mean.index, hourly_mean - hourly_std, hourly_mean + hourly_std,
                         color=COLORS[c], alpha=0.15)
        ax.set_title(f"{LABELS[c]} — Diurnal (Hourly) Pattern")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel(LABELS[c])
        ax.set_xticks(range(0, 24, 3))

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "07_diurnal_pattern.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved 07_diurnal_pattern.png")


def plot_outlier_scatter(df, out_dir):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, c in zip(axes, NUMERIC_COLUMNS):
        data = df[c].dropna()
        q1, q3 = data.quantile(0.25), data.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

        ax.scatter(range(len(data)), data.values, s=2, alpha=0.15, color=COLORS[c])
        ax.axhline(upper, color="red", linestyle="--", linewidth=1, label=f"Upper fence={upper:.2f}")
        ax.axhline(lower, color="red", linestyle="--", linewidth=1, label=f"Lower fence={lower:.2f}")

        n_out = ((data < lower) | (data > upper)).sum()
        ax.set_title(f"{LABELS[c]}\nOutliers: {n_out} ({n_out / len(data) * 100:.2f}%)", fontsize=10)
        ax.set_xlabel("Record index")
        ax.legend(fontsize=7, loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "08_outlier_scatter.png"), bbox_inches="tight")
    plt.close(fig)
    print("Saved 08_outlier_scatter.png")


def run_normality_tests(df):
    print("\n" + "=" * 70)
    print("NORMALITY TESTS (D'Agostino-Pearson)")
    print("=" * 70)
    for c in NUMERIC_COLUMNS:
        data = df[c].dropna()
        stat, p = stats.normaltest(data)
        verdict = "NOT normal" if p < 0.05 else "Normal"
        print(f"{c}: statistic={stat:.2f}, p-value={p:.6f} -> {verdict} (alpha=0.05)")


def print_yearly_summary(df):
    print("\n" + "=" * 70)
    print("YEARLY SUMMARY")
    print("=" * 70)
    print(df.groupby("year")[NUMERIC_COLUMNS].agg(["mean", "std", "min", "max"]).round(3))


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    set_plot_style()
    df = load_data(args.data)

    print_structure(df)
    plot_missing_values(df, args.out)
    plot_univariate_distributions(df, args.out)
    plot_time_series(df, args.out)
    plot_seasonality(df, args.out)
    plot_correlation_heatmap(df, args.out)
    plot_pairwise_scatter(df, args.out)
    plot_diurnal_pattern(df, args.out)
    plot_outlier_scatter(df, args.out)
    run_normality_tests(df)
    print_yearly_summary(df)

    print(f"\nDone. Figures saved to: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
