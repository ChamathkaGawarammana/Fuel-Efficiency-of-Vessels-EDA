import pandas as pd
import numpy as np
import os

def clean_dataset():
    # 1. Define paths relative to the script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # FIX: Changed os.path.combine to os.path.join
    raw_dataset_path = os.path.abspath(os.path.join(script_dir, "../../datasets/raw/ship_fuel_efficiency.csv"))
    output_excel_path = os.path.join(script_dir, "cleaned_ship_fuel_efficiency.xlsx")
    
    print(f"📋 Loading raw dataset from: {raw_dataset_path}")
    
    try:
        df = pd.read_csv(raw_dataset_path)
    except FileNotFoundError:
        print("❌ Error: Could not find 'ship_fuel_efficiency.csv' in datasets/raw/. Please check your folder structure.")
        return

    print(f"📊 Initial Shape: {df.shape[0]} rows, {df.shape[1]} columns")

    # ==========================================
    # 🛠️ DATA CLEANING PIPELINE
    # ==========================================

    # Step A: Remove Duplicate Rows
    initial_rows = len(df)
    df = df.drop_duplicates()
    print(f"✔️ Removed {initial_rows - len(df)} duplicate rows.")

    # Step B: Handle Missing Values
    # Fill numerical missing values with the median
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # Fill categorical missing values with the mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
    print("✔️ Missing values handled successfully.")

    # Step C: Data Standardization
    # Strip accidental whitespace from categorical entries
    for col in categorical_cols:
        df[col] = df[col].astype(str).str.strip()
    print("✔️ Text fields standardized and stripped.")

    # ==========================================
    # 💾 EXPORT CLEANED DATASET
    # ==========================================
    print(f"💾 Saving cleaned dataset to Excel...")
    df.to_excel(output_excel_path, index=False, engine='openpyxl')
    print(f"🎉 Success! File generated at: {output_excel_path}")
    print(f"📊 Final Cleaned Shape: {df.shape[0]} rows, {df.shape[1]} columns")

if __name__ == "__main__":
    clean_dataset()