"""ChurnSense feature engineering module.

Creates engineered features from raw data for improved model performance.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Project base directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Processed data path
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed"


def create_tenure_category(tenure: float) -> str:
    """Create tenure category feature.
    
    Args:
        tenure: Customer tenure in months
        
    Returns:
        Category label
    """
    if tenure < 12:
        return "0-12 months"
    elif tenure < 24:
        return "12-24 months"
    elif tenure < 48:
        return "24-48 months"
    elif tenure < 72:
        return "48-72 months"
    else:
        return "72+ months"


def add_tenure_category_column(df: pd.DataFrame, tenure_column: str = "tenure") -> pd.DataFrame:
    """Add tenure category column to dataframe.
    
    Args:
        df: Input DataFrame
        tenure_column: Name of the tenure column
        
    Returns:
        DataFrame with tenure_category column added
    """
    if tenure_column not in df.columns:
        raise ValueError(f"Column '{tenure_column}' not found in DataFrame")
    
    df = df.copy()
    df["tenure_category"] = df[tenure_column].apply(create_tenure_category)
    return df


def add_charge_frequency_ratio(df: pd.DataFrame, charge_column: str = "monthly_charges") -> pd.DataFrame:
    """Add charge-to-tenure ratio feature.
    
    Args:
        df: Input DataFrame
        charge_column: Name of the monthly charges column
        
    Returns:
        DataFrame with charge_frequency_ratio column added
    """
    df = df.copy()
    
    # Avoid division by zero
    tenure = df[charge_column] / df["tenure"].replace(0, np.nan)
    df["charge_frequency_ratio"] = tenure.round(4)
    
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features for the churn prediction model.
    
    Applies a series of feature engineering transformations to improve
    model performance.
    
    Args:
        df: Input DataFrame with raw features
        
    Returns:
        DataFrame with engineered features
    """
    df = df.copy()
    
    # Add tenure category
    df = add_tenure_category_column(df)
    
    # Add charge frequency ratio
    df = add_charge_frequency_ratio(df)
    
    # Add total charges column (if not present)
    if "total_charges" not in df.columns and "tenure" in df.columns and "monthly_charges" in df.columns:
        df["total_charges"] = df["tenure"] * df["monthly_charges"]
    
    return df