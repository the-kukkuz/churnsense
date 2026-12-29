"""Tests for ChurnSense data preprocessing module."""

import pandas as pd
import numpy as np
from pathlib import Path
from src.data.load_data import load_telco_churn
from src.data.preprocess import preprocess, handle_missing_values, encode_categorical_features, split_data

# Sample data
DATA = pd.DataFrame({
    "customerID": [1, 2, 3, 4, 5, 6, 7, 8],
    "tenure": [12.0, 24.0, 36.0, 48.0, 60.0, 5.0, 18.0, 30.0],
    "MonthlyCharges": [70.0, 80.0, 90.0, 100.0, 120.0, 65.0, 75.0, 95.0],
    "Contract": ["Month-to-month", "One year", "Two year", "Month-to-month", 
                 "One year", "Month-to-month", "Two year", "Month-to-month"],
    "Churn": [1, 0, 0, 1, 0, 1, 0, 1],
})


def test_handle_missing_values():
    """Test missing value handling."""
    df_with_nan = DATA.copy()
    df_with_nan.loc[0, "tenure"] = np.nan
    df_with_nan.loc[1, "MonthlyCharges"] = np.nan
    
    result = handle_missing_values(df_with_nan)
    
    # No NaN should remain
    assert result.isnull().sum().sum() == 0, "Missing values not handled correctly"
    print("✓ test_handle_missing_values passed")


def test_encode_categorical_features():
    """Test categorical feature encoding."""
    df_encoded, le_dict = encode_categorical_features(DATA.copy())
    
    # Categorical columns should be encoded (no object dtypes remaining)
    categorical_cols = ["Contract"]
    assert df_encoded["Contract"].dtype != object, "Categorical not encoded"
    print("✓ test_encode_categorical_features passed")


def test_split_data():
    """Test data splitting."""
    X_train, X_test, y_train, y_test = split_data(DATA, target_column="Churn")
    
    # Check shapes
    assert len(X_train) + len(X_test) == len(DATA), "Train + test doesn't equal original"
    assert len(y_train) == len(X_train), "y_train shape mismatch"
    assert len(y_test) == len(X_test), "y_test shape mismatch"
    
    # Check that target is binary
    assert set(y_train.unique()).issubset({0, 1}), "Training target not binary"
    assert set(y_test.unique()).issubset({0, 1}), "Test target not binary"
    
    print("✓ test_split_data passed")


def test_preprocess_pipeline():
    """Test the full preprocessing pipeline."""
    X_train, X_test, y_train, y_test, scaler, le_dict = preprocess(
        DATA, target_column="Churn", test_size=0.25, random_state=42
    )
    
    # Check that data was split
    assert len(X_train) > 0 and len(X_test) > 0, "Empty train/test split"
    
    # Check that features are numeric
    assert X_train.select_dtypes(include=[np.number]).shape[1] > 0, "No numeric features after preprocessing"
    
    print("✓ test_preprocess_pipeline passed")


def test_load_telco_churn():
    """Test loading the Telco Customer Churn CSV with expected headers."""
    df = load_telco_churn()
    assert not df.empty, "Loaded DataFrame is empty"
    assert "Churn" in df.columns, "Expected 'Churn' column in loaded DataFrame"
    assert set(df["Churn"].dropna().unique()).issubset({0, 1}), "Churn target not binary"
    print("✓ test_load_telco_churn passed")


if __name__ == "__main__":
    test_handle_missing_values()
    test_encode_categorical_features()
    test_split_data()
    test_preprocess_pipeline()
    test_load_telco_churn()
    print("\nAll preprocessing tests passed!")