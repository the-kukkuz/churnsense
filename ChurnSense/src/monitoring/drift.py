"""ChurnSense model drift monitoring module.

Detects and tracks data drift and concept drift in production models.
"""

import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# Project base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Drift monitoring output path
DRIFT_REPORTS_PATH = BASE_DIR / "reports"


def calculate_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index (PSI) calculation.
    
    PSI measures how much a population distribution has shifted between
    expected (reference) and actual (current) datasets.
    
    Args:
        expected: Expected (reference) category proportions or values
        actual: Actual (current) category proportions or values
        n_bins: Number of bins for continuous variables
        
    Returns:
        PSI value (interpretation: <0.1=no change, 0.1-0.25=moderate, >0.25=significant)
    """
    if len(expected) != len(actual):
        raise ValueError("Expected and actual arrays must have the same length")
    
    # Create bins
    break_points = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    break_points = np.unique(break_points)
    
    # Bin the data
    actual_binned = np.digitize(actual, break_points) - 1
    expected_binned = np.digitize(expected, break_points) - 1
    
    # Calculate proportions in each bin
    actual_props = np.zeros(n_bins)
    expected_props = np.zeros(n_bins)
    
    for i in range(n_bins):
        actual_mask = actual_binned == i
        expected_mask = expected_binned == i
        
        actual_props[i] = np.mean(actual_mask) if np.any(actual_mask) else 0
        expected_props[i] = np.mean(expected_mask) if np.any(expected_mask) else 0
    
    # Avoid log(0) by adding small epsilon
    eps = 1e-6
    actual_props = np.clip(actual_props, eps, 1.0)
    expected_props = np.clip(expected_props, eps, 1.0)
    
    # Calculate PSI
    psi = np.sum((actual_props - expected_props) * np.log(actual_props / expected_props))
    
    return float(psi)


def detect_dataset_drift(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    numeric_columns: list = None,
    threshold: float = 0.2,
) -> dict:
    """Detect dataset drift between reference and current data.
    
    Uses Population Stability Index (PSI) for numeric columns.
    
    Args:
        reference_data: Reference (baseline) dataset
        current_data: Current dataset to compare against reference
        numeric_columns: List of numeric columns to check. If None, auto-detect.
        threshold: PSI threshold for drift detection (default: 0.2)
        
    Returns:
        Dictionary with drift detection results
    """
    if numeric_columns is None:
        numeric_columns = reference_data.select_dtypes(include=[np.number]).columns.tolist()
    
    results = {
        "overall_drift_detected": False,
        "overall_psi": 0.0,
        "drifted_columns": [],
        "column_psis": {},
    }
    
    total_psi = 0.0
    drifted_count = 0
    
    for col in numeric_columns:
        if col not in reference_data.columns or col not in current_data.columns:
            continue
        
        ref_col = reference_data[col].dropna().values
        cur_col = current_data[col].dropna().values
        
        if len(ref_col) < 10 or len(cur_col) < 10:
            continue
        
        psi = calculate_psi(ref_col, cur_col)
        total_psi += psi
        
        if psi > threshold:
            drifted_count += 1
            results["drifted_columns"].append({
                "column": col,
                "psi": psi,
                "drift_severity": "High" if psi > 0.25 else "Moderate",
            })
        
        results["column_psis"][col] = psi
    
    if len(numeric_columns) > 0:
        results["overall_psi"] = total_psi / len(numeric_columns)
        results["overall_drift_detected"] = drifted_count > 0
    
    return results


def generate_drift_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    output_path: Path = None,
) -> dict:
    """Generate a comprehensive drift monitoring report.
    
    Args:
        reference_data: Reference (baseline) dataset
        current_data: Current dataset to monitor
        output_path: Path to save the report CSV
        
    Returns:
        Dictionary with drift analysis results
    """
    results = detect_dataset_drift(reference_data, current_data)
    
    # Create summary DataFrame
    if results["column_psis"]:
        summary_df = pd.DataFrame(
            list(results["column_psis"].items()),
            columns=["feature", "psi"],
        )
        summary_df["drift_status"] = summary_df["psi"].apply(
            lambda x: "Drift Detected" if x > 0.2 else "No Drift"
        )
        
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            summary_df.to_csv(output_path, index=False)
    
    return results