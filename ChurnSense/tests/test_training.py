"""Tests for ChurnSense model training pipeline."""

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.models.train import (
    analyze_class_imbalance,
    build_preprocessor,
    get_model_specs,
    load_registered_model,
    log_model_run_to_mlflow,
    register_selected_model,
    save_training_artifacts,
    split_train_val_test,
    tune_and_select_model,
)


def _make_sample_df(n_rows: int = 80) -> pd.DataFrame:
    """Create a synthetic churn-like DataFrame for training unit tests."""
    rng = np.random.default_rng(42)
    tenure = rng.integers(1, 72, size=n_rows)
    monthly = rng.uniform(20.0, 120.0, size=n_rows).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows)
    churn = (rng.random(n_rows) < 0.3).astype(int)
    return pd.DataFrame(
        {
            "customerID": [f"CUST-{i}" for i in range(n_rows)],
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "Contract": contract,
            "Churn": churn,
        }
    )


def test_split_train_val_test():
    """Verify stratified 3-way split drops ID column and isolates test set."""
    df = _make_sample_df(100)
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        df, test_size=0.2, val_size=0.25, random_state=42
    )

    assert len(X_test) == 20
    assert len(X_val) == 20
    assert len(X_train) == 60
    assert "customerID" not in X_train.columns
    assert "Churn" not in X_train.columns
    assert set(y_train.unique()).issubset({0, 1})
    assert set(y_val.unique()).issubset({0, 1})
    assert set(y_test.unique()).issubset({0, 1})


def test_analyze_class_imbalance():
    """Verify imbalance detection for moderate vs severe imbalance."""
    moderate = pd.Series([0] * 73 + [1] * 27)
    mod_report = analyze_class_imbalance(moderate)
    assert mod_report["use_resampling"] is False

    severe = pd.Series([0] * 95 + [1] * 5)
    sev_report = analyze_class_imbalance(severe)
    assert sev_report["use_resampling"] is True


def test_tune_and_save_all_three_models(tmp_path):
    """Verify all 3 models tune via StratifiedKFold and persist via joblib."""
    df = _make_sample_df(80)
    X_train, X_val, _X_test, y_train, y_val, _y_test = split_train_val_test(
        df, test_size=0.2, val_size=0.25, random_state=42
    )
    preprocessor = build_preprocessor(X_train)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    specs = get_model_specs(random_state=42)

    assert set(specs.keys()) == {"logistic_regression", "random_forest", "gradient_boosting"}

    # Use 1-combination subgrids for fast unit testing
    compact_grids = {
        "logistic_regression": {"classifier__C": [1.0]},
        "random_forest": {"classifier__n_estimators": [20], "classifier__max_depth": [3]},
        "gradient_boosting": {"classifier__n_estimators": [20], "classifier__learning_rate": [0.1]},
    }

    results = []
    for name, spec in specs.items():
        res = tune_and_select_model(
            model_name=name,
            estimator=spec["estimator"],
            param_grid=compact_grids[name],
            preprocessor=preprocessor,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            cv=cv,
            scoring="roc_auc",
        )
        assert 0.0 <= res["cv_best_score"] <= 1.0
        assert 0.0 <= res["val_roc_auc"] <= 1.0
        results.append(res)

    best = max(results, key=lambda r: r["val_roc_auc"])
    saved = save_training_artifacts(
        best_result=best,
        model_config={"selected_model": best["model_name"]},
        artifacts_dir=tmp_path,
    )

    for path in saved.values():
        assert path.exists()
        loaded = joblib.load(path)
        assert loaded is not None


def test_mlflow_logging_per_model_run(tmp_path):
    """Verify MLflow logs each model as a separate run without customer PII."""
    df = _make_sample_df(60)
    X_train, X_val, X_test, y_train, y_val, _y_test = split_train_val_test(
        df, test_size=0.2, val_size=0.25, random_state=42
    )
    preprocessor = build_preprocessor(X_train)
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    spec = get_model_specs(random_state=42)["logistic_regression"]

    res = tune_and_select_model(
        model_name="logistic_regression",
        estimator=spec["estimator"],
        param_grid={"classifier__C": [1.0]},
        preprocessor=preprocessor,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        cv=cv,
        scoring="roc_auc",
    )

    tracking_uri = (tmp_path / "mlruns_test").as_uri()
    exp_name = "Test-ChurnSense-Experiment"
    run_id = log_model_run_to_mlflow(
        result=res,
        imbalance_report=analyze_class_imbalance(y_train),
        train_rows=len(X_train),
        val_rows=len(X_val),
        test_rows_held_out=len(X_test),
        cv_splits=2,
        scoring="roc_auc",
        random_state=42,
        experiment_name=exp_name,
        tracking_uri=tracking_uri,
        is_selected=True,
    )

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    assert run.data.tags["model_algorithm"] == "LogisticRegression"
    assert "cv_roc_auc" in run.data.metrics
    assert "val_roc_auc" in run.data.metrics
    assert "training_duration_seconds" in run.data.metrics
    assert "customerID" not in run.data.params

    reg_info = register_selected_model(
        run_id=run_id,
        registered_model_name="Test-ChurnSense-Model",
        alias="candidate",
        tracking_uri=tracking_uri,
        metrics={"val_roc_auc": res["val_roc_auc"]},
        params=res["best_params"],
    )
    assert reg_info["version"] == "1"
    assert reg_info["alias"] == "candidate"
    assert reg_info["run_id"] == run_id

    loaded_pipeline = load_registered_model(
        registered_model_name="Test-ChurnSense-Model",
        alias="candidate",
        tracking_uri=tracking_uri,
    )
    probs = loaded_pipeline.predict_proba(X_val.head(3))[:, 1]
    assert len(probs) == 3
    assert all(0.0 <= float(p) <= 1.0 for p in probs)
