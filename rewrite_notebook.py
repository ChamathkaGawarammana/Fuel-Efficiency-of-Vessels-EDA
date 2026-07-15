import json
from pathlib import Path

root = Path(r"c:\Users\ASUS\OneDrive\Desktop\3rd year project dataset\Fuel Efficiency of Vessels EDA")
notebook_path = root / "notebooks" / "member1_omesha" / "01_EDA_Fuel.ipynb"

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# EDA — Fuel Efficiency of Vessels (Member: omesha)\n",
            "This notebook performs exploratory data analysis on the cleaned vessel dataset, summarizing descriptive statistics, missing values, outliers, skewness, and simple visualizations."
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Imports\n",
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "from pathlib import Path\n",
            "\n",
            "sns.set(style=\"whitegrid\")\n"
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Project configuration and path setup\n",
            "def find_project_root(start_path=None):\n",
            "    \"\"\"Find the project root by looking for .git or walking up from the notebook folder.\"\"\"\n",
            "    current = Path(start_path or Path.cwd()).resolve()\n",
            "    for parent in [current, *current.parents]:\n",
            "        if (parent / '.git').exists():\n",
            "            return parent\n",
            "    if 'notebooks' in current.parts:\n",
            "        return current.parents[current.parts.index('notebooks')]\n",
            "    return current\n",
            "\n",
            "PROJECT_ROOT = find_project_root()\n",
            "DATA_RAW_DIR = PROJECT_ROOT / 'datasets' / 'raw'\n",
            "DATA_CLEAN_DIR = PROJECT_ROOT / 'notebooks' / 'member1_omesha'\n",
            "OUTPUT_DIR = PROJECT_ROOT / 'notebooks' / 'member1_omesha' / 'EDA_Output'\n",
            "\n",
            "print(f'Project Root: {PROJECT_ROOT}')\n",
            "print(f'Raw Data Dir: {DATA_RAW_DIR}')\n",
            "print(f'Output Dir: {OUTPUT_DIR}')\n"
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Load the dataset with robust fallbacks\n",
            "candidate_paths = [\n",
            "    DATA_CLEAN_DIR / 'cleaned_vessel_dataset.csv',\n",
            "    PROJECT_ROOT / 'outputs' / 'company_cleaned.csv',\n",
            "    DATA_RAW_DIR / 'ship_fuel_efficiency.csv',\n",
            "]\n",
            "\n",
            "df = None\n",
            "for path in candidate_paths:\n",
            "    if path.exists():\n",
            "        df = pd.read_csv(path)\n",
            "        print(f'Loaded data from: {path}')\n",
            "        break\n",
            "\n",
            "if df is None:\n",
            "    raise FileNotFoundError('No vessel dataset found in the expected locations.')\n",
            "\n",
            "df.columns = [str(c).strip() for c in df.columns]\n",
            "print(f'Dataset shape: {df.shape}')\n",
            "print(f'Columns: {list(df.columns)}')\n"
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Quick preview\n",
            "df.head()\n"
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Descriptive statistics\n",
            "desc_all = df.describe(include='all').T\n",
            "desc_all.head(20)\n"
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Missing values summary\n",
            "missing_count = df.isna().sum().sort_values(ascending=False)\n",
            "missing_pct = (df.isna().mean() * 100).round(2).sort_values(ascending=False)\n",
            "missing_summary = pd.concat([missing_count, missing_pct], axis=1)\n",
            "missing_summary.columns = ['Missing Count', 'Missing %']\n",
            "missing_summary.head(20)\n"
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Identify numeric columns\n",
            "numeric = df.select_dtypes(include=[np.number]).columns.tolist()\n",
            "for col in df.columns:\n",
            "    if col in numeric:\n",
            "        continue\n",
            "    try:\n",
            "        converted = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')\n",
            "        if converted.notna().sum() / len(df) > 0.6:\n",
            "            df[col] = converted\n",
            "            numeric.append(col)\n",
            "    except Exception:\n",
            "        pass\n",
            "numeric = sorted(set(numeric))\n",
            "print(f'Numeric columns: {len(numeric)}')\n",
            "numeric[:20]\n"
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Outlier detection using IQR\n",
            "def iqr_outliers(series):\n",
            "    q1 = series.quantile(0.25)\n",
            "    q3 = series.quantile(0.75)\n",
            "    iqr = q3 - q1\n",
            "    if pd.isna(iqr) or iqr == 0:\n",
            "        return 0, None, None\n",
            "    lower = q1 - 1.5 * iqr\n",
            "    upper = q3 + 1.5 * iqr\n",
            "    mask = (series < lower) | (series > upper)\n",
            "    return int(mask.sum()), lower, upper\n",
            "\n",
            "outlier_rows = {}\n",
            "for col in numeric:\n",
            "    try:\n",
            "        cnt, lo, hi = iqr_outliers(df[col].dropna())\n",
            "        outlier_rows[col] = {'outliers': cnt, 'lower': lo, 'upper': hi}\n",
            "    except Exception:\n",
            "        outlier_rows[col] = {'outliers': 0, 'lower': None, 'upper': None}\n",
            "\n",
            "outlier_df = pd.DataFrame.from_dict(outlier_rows, orient='index')\n",
            "outlier_df.sort_values('outliers', ascending=False).head(15)\n"
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Skewness and kurtosis\n",
            "skew_kurt = []\n",
            "for col in numeric:\n",
            "    series = df[col].dropna()\n",
            "    if len(series) == 0:\n",
            "        continue\n",
            "    try:\n",
            "        s = float(series.skew())\n",
            "        k = float(series.kurtosis())\n",
            "    except Exception:\n",
            "        s = float('nan')\n",
            "        k = float('nan')\n",
            "    skew_kurt.append({'Variable': col, 'Skewness': s, 'Kurtosis': k})\n",
            "\n",
            "skew_df = pd.DataFrame(skew_kurt).sort_values('Skewness', key=lambda x: x.abs(), ascending=False).reset_index(drop=True)\n",
            "skew_df.head(20)\n"
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Example plots for the most skewed variables\n",
            "top_vars = skew_df['Variable'].dropna().head(6).tolist()\n",
            "for col in top_vars:\n",
            "    plt.figure(figsize=(12, 4))\n",
            "    plt.subplot(1, 2, 1)\n",
            "    sns.histplot(df[col].dropna(), kde=True, bins=30)\n",
            "    plt.title(f'Histogram: {col}')\n",
            "    plt.subplot(1, 2, 2)\n",
            "    sns.boxplot(x=df[col].dropna())\n",
            "    plt.title(f'Boxplot: {col}')\n",
            "    plt.tight_layout()\n",
            "    plt.show()\n"
        ],
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Save summary outputs to the notebook output directory\n",
            "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n",
            "desc_all.to_excel(OUTPUT_DIR / 'descriptive_statistics_all.xlsx', index=True)\n",
            "missing_summary.to_excel(OUTPUT_DIR / 'missing_values_summary.xlsx', index=True)\n",
            "outlier_df.to_excel(OUTPUT_DIR / 'outlier_summary.xlsx', index=True)\n",
            "skew_df.to_excel(OUTPUT_DIR / 'skewness_kurtosis.xlsx', index=True)\n",
            "print(f'Saved summary files to {OUTPUT_DIR}')\n"
        ],
    },
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

notebook_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Rewrote {notebook_path}")
