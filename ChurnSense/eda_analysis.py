"""ChurnSense EDA Analysis Script.

Performs exploratory data analysis on the IBM Telco Customer Churn dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("viridis")

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw"
FIGURES_PATH = BASE_DIR / "reports" / "figures"

# Create figures directory
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CHURSENSE EDA ANALYSIS")
print("=" * 60)

# 1. Load the dataset
print("\n1. Loading dataset...")
csv_files = list(DATA_PATH.glob("*.csv"))

if len(csv_files) == 0:
    print(f"No CSV files found in {DATA_PATH}")
    print("Please place the Telco Customer Churn dataset in data/raw/")
    exit(1)

df = pd.read_csv(csv_files[0])
print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"File: {csv_files[0].name}")

# 2. Basic dataset info
print("\n2. Dataset Information:")
print(f"   - Shape: {df.shape}")
print(f"   - Columns: {df.columns.tolist()}")
print(f"   - Index: {df.index.tolist()[:5]}...")

# 3. Data types
print("\n3. Data Types:")
dtypes = df.dtypes.value_counts()
for dtype, count in dtypes.items():
    print(f"   {dtype}: {count} columns")

# 4. Missing values
print("\n4. Missing Values:")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
for col, pct in missing_pct.items():
    if pct > 0:
        print(f"   {col}: {missing[col]} missing values ({pct}%)")

# 5. Duplicate rows
print("\n5. Duplicate Rows:")
dupes = df.duplicated().sum()
print(f"   {dupes} duplicate rows")

# 6. Target variable analysis
print("\n6. Target Variable (Churn):")
if "Churn" in df.columns:
    churn_counts = df["Churn"].value_counts()
    churn_pct = df["Churn"].value_counts(normalize=True) * 100
    print(f"   Distribution: {churn_counts.to_dict()}")
    print(f"   Percentages: {churn_pct.round(2).to_dict()}")
    print(f"   Churn rate: {churn_pct['Yes']:.2f}%")

# 7. Numerical features
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print("\n7. Numerical Columns:")
print(f"   {numeric_cols}")

# 8. Categorical features
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
print("\n8. Categorical Columns:")
print(f"   {cat_cols}")

# 9. Key analyses
if "Churn" in df.columns:
    # Churn by contract type
    print("\n9. Churn by Contract Type:")
    if "Contract" in df.columns:
        churn_contract = df.groupby("Contract")["Churn"].value_counts(normalize=True).unstack()
        print(churn_contract.round(3))
    
    # Churn by internet service
    if "InternetService" in df.columns:
        print("\n10. Churn by Internet Service:")
        churn_internet = df.groupby("InternetService")["Churn"].value_counts(normalize=True).unstack()
        print(churn_internet.round(3))
    
    # Churn by payment method
    if "PaymentMethod" in df.columns:
        print("\n11. Churn by Payment Method (top 5):")
        churn_payment = df.groupby("PaymentMethod")["Churn"].value_counts(normalize=True).unstack()
        print(churn_payment.round(3).head())

# 10. Summary statistics
print("\n12. Statistical Summary:")
numeric_df = df.select_dtypes(include=[np.number])
if not numeric_df.empty:
    print(numeric_df.describe().round(2))

# Save figures function
def save_figure(filename):
    """Save figure to reports/figures/"""
    path = FIGURES_PATH / filename
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved: {path}")
    return path

print("\n" + "=" * 60)
print("EDA ANALYSIS COMPLETE")
print("=" * 60)