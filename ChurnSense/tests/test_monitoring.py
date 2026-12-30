"""Tests for ChurnSense feature drift monitoring."""

import numpy as np
import pandas as pd

from src.monitoring.drift import detect_dataset_drift, generate_drift_report


def _make_reference_df(n_rows: int = 200, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic reference DataFrame with numeric and categorical features."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "tenure": rng.integers(1, 72, size=n_rows).astype(float),
            "MonthlyCharges": rng.normal(65.0, 15.0, size=n_rows).clip(18.0, 120.0),
            "TotalCharges": rng.normal(2000.0, 800.0, size=n_rows).clip(20.0, 8000.0),
            "Contract": rng.choice(
                ["Month-to-month", "One year", "Two year"],
                size=n_rows,
                p=[0.5, 0.25, 0.25],
            ),
            "InternetService": rng.choice(
                ["DSL", "Fiber optic", "No"],
                size=n_rows,
                p=[0.35, 0.45, 0.20],
            ),
        }
    )


def test_similar_distributions_no_drift():
    """Similar reference and incoming distributions should report ok with no alerts."""
    ref = _make_reference_df(1000, seed=42)
    cur = _make_reference_df(800, seed=99)

    report = detect_dataset_drift(ref, cur, warning_threshold=0.1, critical_threshold=0.25)

    assert report["drift_detected"] is False
    assert report["warning_features"] == []
    assert report["critical_features"] == []
    assert report["overall_psi"] < 0.1
    assert all(stats["status"] == "ok" for stats in report["features"].values())


def test_numerical_distribution_change_triggers_alert():
    """Large shift in a numeric feature should trigger critical drift alert."""
    ref = _make_reference_df(250, seed=42)
    cur = _make_reference_df(150, seed=7)
    cur["MonthlyCharges"] = cur["MonthlyCharges"] + 80.0

    report = detect_dataset_drift(ref, cur, warning_threshold=0.1, critical_threshold=0.25)

    assert report["drift_detected"] is True
    assert "MonthlyCharges" in report["critical_features"]
    assert report["features"]["MonthlyCharges"]["status"] == "critical"
    assert report["features"]["MonthlyCharges"]["psi"] >= 0.25


def test_categorical_distribution_change_triggers_alert():
    """Large shift in category proportions should trigger critical drift alert."""
    ref = _make_reference_df(250, seed=42)
    cur = _make_reference_df(150, seed=7)
    cur["Contract"] = "Two year"

    report = detect_dataset_drift(ref, cur, warning_threshold=0.1, critical_threshold=0.25)

    assert report["drift_detected"] is True
    assert "Contract" in report["critical_features"]
    assert report["features"]["Contract"]["status"] == "critical"
    assert report["features"]["Contract"]["tvd"] > 0.5


def test_missing_feature_values_handled():
    """Missing values in numeric and categorical columns should be tracked without crashing."""
    ref = _make_reference_df(200, seed=42)
    cur = _make_reference_df(100, seed=11)
    cur.loc[:19, "TotalCharges"] = np.nan
    cur.loc[:9, "Contract"] = None

    report = detect_dataset_drift(ref, cur)

    assert report["features"]["TotalCharges"]["missing_rate_current"] == 0.2
    assert report["features"]["Contract"]["missing_rate_current"] == 0.1
    assert "<MISSING>" in report["features"]["Contract"]["unseen_categories"]


def test_unseen_categories_detected():
    """Previously unseen categories should be recorded with their share and affect drift."""
    ref = _make_reference_df(200, seed=42)
    cur = _make_reference_df(100, seed=12)
    cur.loc[:14, "Contract"] = "Three year"

    report = detect_dataset_drift(ref, cur)
    contract_stats = report["features"]["Contract"]

    assert "Three year" in contract_stats["unseen_categories"]
    assert contract_stats["unseen_share"] == 0.15
    assert contract_stats["psi"] > 0.1


def test_small_incoming_dataset_and_markdown_report(tmp_path):
    """Small incoming batches should compute drift stats and write a Markdown report."""
    ref = _make_reference_df(200, seed=42)
    small_cur = _make_reference_df(3, seed=5)

    out_path = tmp_path / "monitoring_report.md"
    report = generate_drift_report(ref, small_cur, output_path=out_path)

    assert report["current_rows"] == 3
    assert len(report["features"]) == 5
    assert out_path.exists()
    content = out_path.read_text(encoding="utf-8")
    assert "Overall Drift Status" in content
    assert "does not by itself prove model performance degradation" in content
