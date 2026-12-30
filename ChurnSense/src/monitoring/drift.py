"""ChurnSense feature drift monitoring module.

Detects covariate/feature drift between the original training dataset
(reference) and incoming customer data (current).

Statistical Assumptions:
1. Independence: Observations in reference and current batches are assumed
   independent and identically distributed within each window.
2. Numeric Features (PSI): Reference quantile bin edges (with -inf/+inf outer
   bounds) are computed on non-missing reference values. Standard PSI
   thresholds apply: < 0.10 (no shift), 0.10-0.25 (moderate/warning),
   >= 0.25 (significant drift).
3. Categorical Features (Categorical PSI & TVD): Empirical proportions are
   computed over the union of reference and current categories. Epsilon
   smoothing (1e-6) prevents division by zero or log(0) for unseen or
   vanishing categories.
4. Missing Values: Missing rates are tracked separately per feature; numeric
   binning excludes NaNs, while categorical distributions track missingness
   via an explicit '<MISSING>' level.
"""

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import BASE_DIR, ID_COLUMN, TARGET_COLUMN
from src.data.load_data import load_data
from src.models.train import split_train_val_test

DRIFT_REPORTS_PATH = BASE_DIR / "reports"
DEFAULT_PSI_WARNING_THRESHOLD = float(os.getenv("DRIFT_PSI_WARNING_THRESHOLD", "0.1"))
DEFAULT_PSI_CRITICAL_THRESHOLD = float(os.getenv("DRIFT_PSI_CRITICAL_THRESHOLD", "0.25"))
EPSILON = 1e-6


def load_reference_training_data(filename: str = "Telco-Customer-Churn.csv") -> pd.DataFrame:
    """Load the exact original training feature split (X_train) as reference."""
    df = load_data(filename)
    X_train, _X_val, _X_test, _y_train, _y_val, _y_test = split_train_val_test(df)
    return X_train


def calculate_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Calculate Population Stability Index (PSI) for a numeric feature.

    Handles unequal sample sizes, NaN values, and out-of-range incoming values.
    """
    exp_clean = np.asarray(expected, dtype=float)
    act_clean = np.asarray(actual, dtype=float)
    exp_clean = exp_clean[~np.isnan(exp_clean)]
    act_clean = act_clean[~np.isnan(act_clean)]

    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp_clean, quantiles))

    # Handle constant reference column
    if len(edges) <= 2:
        ref_val = exp_clean[0]
        exp_props = np.array([1.0, EPSILON])
        act_match = float(np.mean(act_clean == ref_val))
        act_props = np.clip(np.array([act_match, 1.0 - act_match]), EPSILON, 1.0)
        exp_props = np.clip(exp_props, EPSILON, 1.0)
        return float(np.sum((act_props - exp_props) * np.log(act_props / exp_props)))

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_clean, bins=edges)
    act_counts, _ = np.histogram(act_clean, bins=edges)

    exp_props = np.clip(exp_counts / len(exp_clean), EPSILON, 1.0)
    act_props = np.clip(act_counts / len(act_clean), EPSILON, 1.0)

    psi = np.sum((act_props - exp_props) * np.log(act_props / exp_props))
    return float(psi)


def calculate_categorical_drift(
    expected: pd.Series,
    actual: pd.Series,
) -> dict[str, Any]:
    """Compare categorical distributions via PSI and Total Variation Distance (TVD)."""
    exp_series = expected.fillna("<MISSING>").astype(str)
    act_series = actual.fillna("<MISSING>").astype(str)

    exp_freq = exp_series.value_counts(normalize=True)
    act_freq = act_series.value_counts(normalize=True)

    ref_categories = set(exp_freq.index)
    cur_categories = set(act_freq.index)
    unseen_categories = sorted(cur_categories - ref_categories)
    all_categories = sorted(ref_categories | cur_categories)

    exp_probs = np.array([exp_freq.get(cat, 0.0) for cat in all_categories], dtype=float)
    act_probs = np.array([act_freq.get(cat, 0.0) for cat in all_categories], dtype=float)

    tvd = float(0.5 * np.sum(np.abs(act_probs - exp_probs)))

    exp_smooth = np.clip(exp_probs, EPSILON, 1.0)
    act_smooth = np.clip(act_probs, EPSILON, 1.0)
    psi = float(np.sum((act_smooth - exp_smooth) * np.log(act_smooth / exp_smooth)))

    unseen_share = float(sum(act_freq.get(cat, 0.0) for cat in unseen_categories))

    return {
        "psi": psi,
        "tvd": tvd,
        "unseen_categories": unseen_categories,
        "unseen_share": unseen_share,
    }


def _classify_drift_status(
    psi: float,
    warning_threshold: float,
    critical_threshold: float,
) -> str:
    """Map PSI value to a configurable status tier."""
    if psi >= critical_threshold:
        return "critical"
    if psi >= warning_threshold:
        return "warning"
    return "ok"


def detect_dataset_drift(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    warning_threshold: float = DEFAULT_PSI_WARNING_THRESHOLD,
    critical_threshold: float = DEFAULT_PSI_CRITICAL_THRESHOLD,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Detect numeric and categorical feature drift between reference and current data."""
    ignored_cols = {ID_COLUMN, TARGET_COLUMN, "customer_id", "churn"}
    monitored_columns = [
        col for col in reference_data.columns
        if col in current_data.columns and col not in ignored_cols
    ]

    numeric_set = set(reference_data.select_dtypes(include=[np.number]).columns)
    feature_results: dict[str, dict[str, Any]] = {}
    warning_features: list[str] = []
    critical_features: list[str] = []

    for col in monitored_columns:
        ref_series = reference_data[col]
        cur_series = current_data[col]

        missing_ref = float(ref_series.isna().mean()) if len(ref_series) > 0 else 0.0
        missing_cur = float(cur_series.isna().mean()) if len(cur_series) > 0 else 0.0

        if col in numeric_set:
            psi = calculate_psi(ref_series.to_numpy(), cur_series.to_numpy(), n_bins=n_bins)
            status = _classify_drift_status(psi, warning_threshold, critical_threshold)
            feature_results[col] = {
                "feature_type": "numeric",
                "psi": round(psi, 6),
                "status": status,
                "missing_rate_reference": round(missing_ref, 4),
                "missing_rate_current": round(missing_cur, 4),
            }
        else:
            cat_stats = calculate_categorical_drift(ref_series, cur_series)
            psi = cat_stats["psi"]
            status = _classify_drift_status(psi, warning_threshold, critical_threshold)
            feature_results[col] = {
                "feature_type": "categorical",
                "psi": round(psi, 6),
                "tvd": round(cat_stats["tvd"], 6),
                "status": status,
                "unseen_categories": cat_stats["unseen_categories"],
                "unseen_share": round(cat_stats["unseen_share"], 4),
                "missing_rate_reference": round(missing_ref, 4),
                "missing_rate_current": round(missing_cur, 4),
            }

        if status == "warning":
            warning_features.append(col)
        elif status == "critical":
            critical_features.append(col)

    psi_values = [stats["psi"] for stats in feature_results.values()]
    return {
        "reference_rows": int(len(reference_data)),
        "current_rows": int(len(current_data)),
        "warning_threshold": warning_threshold,
        "critical_threshold": critical_threshold,
        "overall_psi": round(float(np.mean(psi_values)) if psi_values else 0.0, 6),
        "drift_detected": len(critical_features) > 0,
        "warning_features": warning_features,
        "critical_features": critical_features,
        "features": feature_results,
    }


def generate_drift_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    output_path: Path | None = None,
    warning_threshold: float = DEFAULT_PSI_WARNING_THRESHOLD,
    critical_threshold: float = DEFAULT_PSI_CRITICAL_THRESHOLD,
    reference_label: str = "Original Training Split (X_train)",
    current_label: str = "Validation Split (X_val)",
) -> dict[str, Any]:
    """Generate drift statistics and save a structured Markdown or CSV report."""
    results = detect_dataset_drift(
        reference_data=reference_data,
        current_data=current_data,
        warning_threshold=warning_threshold,
        critical_threshold=critical_threshold,
    )
    results["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    results["reference_label"] = reference_label
    results["current_label"] = current_label
    results["overall_status"] = (
        "CRITICAL"
        if results["critical_features"]
        else ("WARNING" if results["warning_features"] else "OK")
    )

    if output_path and results["features"]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".md":
            lines = [
                "# ChurnSense Feature Drift Monitoring Report",
                "",
                f"- **Monitoring Timestamp (UTC):** `{results['timestamp_utc']}`",
                f"- **Reference Dataset:** {reference_label} (`{results['reference_rows']}` records)",
                f"- **Monitored Dataset:** {current_label} (`{results['current_rows']}` records)",
                f"- **Features Monitored:** `{len(results['features'])}`",
                f"- **Thresholds:** Warning PSI >= `{warning_threshold}`, Critical PSI >= `{critical_threshold}`",
                f"- **Overall PSI (Mean):** `{results['overall_psi']:.6f}`",
                f"- **Overall Drift Status:** **{results['overall_status']}**",
                "",
                "> **Interpretation Note:** Feature drift measures covariate distribution shift between the reference training data and incoming records. It serves as an early-warning signal and **does not by itself prove model performance degradation**; labelled ground-truth outcomes are required to confirm changes in predictive performance.",
                "",
                "## Features Exceeding Thresholds",
                "",
                f"- **Critical (`>= {critical_threshold}`):** {results['critical_features'] or 'None'}",
                f"- **Warning (`>= {warning_threshold}`):** {results['warning_features'] or 'None'}",
                "",
                "## Per-Feature Drift Statistics",
                "",
                "| Feature | Type | PSI | TVD | Missing (Ref / Cur) | Unseen Categories | Status |",
                "| :--- | :--- | :---: | :---: | :---: | :--- | :---: |",
            ]
            for fname, stats in results["features"].items():
                tvd_str = f"{stats['tvd']:.6f}" if "tvd" in stats else "—"
                unseen_str = ", ".join(stats.get("unseen_categories", [])) or "None"
                missing_str = f"{stats['missing_rate_reference']:.4f} / {stats['missing_rate_current']:.4f}"
                lines.append(
                    f"| `{fname}` | {stats['feature_type']} | `{stats['psi']:.6f}` | `{tvd_str}` | `{missing_str}` | {unseen_str} | `{stats['status']}` |"
                )
            output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            rows = [{"feature": name, **stats} for name, stats in results["features"].items()]
            pd.DataFrame(rows).to_csv(output_path, index=False)

    return results


if __name__ == "__main__":
    df = load_data()
    X_train, X_val, _X_test, _y_train, _y_val, _y_test = split_train_val_test(df)

    report_path = DRIFT_REPORTS_PATH / "monitoring_report.md"
    val_report = generate_drift_report(
        reference_data=X_train,
        current_data=X_val,
        output_path=report_path,
        reference_label="Original Training Split (X_train)",
        current_label="Held-out Validation Split (X_val - simulated incoming batch)",
    )
    print(f"Monitoring report saved to: {report_path}")
    print(f"Timestamp (UTC): {val_report['timestamp_utc']}")
    print(f"Records analysed: {val_report['current_rows']} (vs {val_report['reference_rows']} reference)")
    print(f"Features monitored: {len(val_report['features'])}")
    print(
        f"Overall PSI: {val_report['overall_psi']:.6f} | "
        f"Status: {val_report['overall_status']} | "
        f"Warnings: {val_report['warning_features']} | Critical: {val_report['critical_features']}"
    )
