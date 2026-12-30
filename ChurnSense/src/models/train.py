"""ChurnSense model training module.

Implements reproducible binary classification training with stratified
cross-validation, hyperparameter tuning, class-imbalance assessment,
validation-based model selection, and joblib artifact persistence.
"""

import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    ARTIFACTS_PATH,
    BEST_ESTIMATOR_PATH,
    BEST_MODEL_PATH,
    CV_N_SPLITS,
    DROP_COLUMNS,
    HYPERPARAMS_PATH,
    ID_COLUMN,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_MODEL_ALIAS,
    MLFLOW_REGISTERED_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_CONFIG_PATH,
    MODEL_RANDOM_STATE,
    MODEL_TEST_SIZE,
    MODEL_VAL_SIZE,
    PRIMARY_SCORING_METRIC,
    TARGET_COLUMN,
)
from src.data.load_data import load_data

# Backward-compatible model path constant used by predict.py / evaluate.py
MODEL_PATH = BEST_MODEL_PATH


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load a persisted model or pipeline from disk using joblib."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")
    return joblib.load(model_path)


def split_train_val_test(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    id_column: str = ID_COLUMN,
    drop_columns: tuple[str, ...] = DROP_COLUMNS,
    test_size: float = MODEL_TEST_SIZE,
    val_size: float = MODEL_VAL_SIZE,
    random_state: int = MODEL_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split dataset into stratified train, validation, and held-out test sets.

    The test set is strictly held out and must not be used during training,
    hyperparameter tuning, or model selection.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame")

    working_df = df.dropna(subset=[target_column]).copy()
    cols_to_drop = [col for col in set(drop_columns) | ({id_column} if id_column else set()) if col in working_df.columns]
    if cols_to_drop:
        working_df = working_df.drop(columns=cols_to_drop)

    X = working_df.drop(columns=[target_column])
    y = working_df[target_column].astype(int)

    # First carve out the untouched held-out test set
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Split remaining data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_size,
        stratify=y_train_val,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def analyze_class_imbalance(y: pd.Series) -> dict[str, Any]:
    """Inspect target class distribution and recommend imbalance handling.

    SMOTE is only recommended for severe imbalance (minority < 15% or
    majority/minority ratio > 5.0). Moderate imbalance is handled via
    class_weight tuning without synthetic resampling.
    """
    counts = y.value_counts().sort_index()
    total = int(len(y))
    proportions = (counts / total).round(4).to_dict()

    majority_count = int(counts.max())
    minority_count = int(counts.min())
    imbalance_ratio = round(majority_count / max(minority_count, 1), 2)
    minority_pct = minority_count / max(total, 1)

    use_resampling = minority_pct < 0.15 or imbalance_ratio > 5.0
    recommendation = (
        "Severe imbalance detected; consider SMOTE inside CV folds."
        if use_resampling
        else "Moderate imbalance (~26.5% positive); class_weight tuning is sufficient without SMOTE."
    )

    return {
        "counts": {int(k): int(v) for k, v in counts.items()},
        "proportions": {int(k): float(v) for k, v in proportions.items()},
        "imbalance_ratio": imbalance_ratio,
        "use_resampling": use_resampling,
        "recommendation": recommendation,
    }


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a ColumnTransformer dynamically from feature dtypes."""
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def get_model_specs(random_state: int = MODEL_RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """Return model estimators and compact hyperparameter grids for tuning."""
    return {
        "logistic_regression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=random_state),
            "param_grid": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "random_forest": {
            "estimator": RandomForestClassifier(random_state=random_state, n_jobs=-1),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [5, 10, None],
                "classifier__min_samples_split": [2, 5],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "gradient_boosting": {
            "estimator": GradientBoostingClassifier(random_state=random_state),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [3, 5],
            },
        },
    }


def tune_and_select_model(
    model_name: str,
    estimator: Any,
    param_grid: dict[str, list[Any]],
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv: StratifiedKFold,
    scoring: str = PRIMARY_SCORING_METRIC,
) -> dict[str, Any]:
    """Fit a preprocessing + classifier pipeline with GridSearchCV and score on validation."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        refit=True,
        n_jobs=-1,
    )

    start_time = time.perf_counter()
    search.fit(X_train, y_train)
    duration_seconds = round(time.perf_counter() - start_time, 3)

    best_pipeline = search.best_estimator_
    val_probs = best_pipeline.predict_proba(X_val)[:, 1]
    val_preds = best_pipeline.predict(X_val)

    return {
        "model_name": model_name,
        "best_pipeline": best_pipeline,
        "best_estimator": best_pipeline.named_steps["classifier"],
        "best_params": search.best_params_,
        "cv_best_score": float(search.best_score_),
        "val_roc_auc": float(roc_auc_score(y_val, val_probs)),
        "val_f1": float(f1_score(y_val, val_preds, zero_division=0)),
        "val_precision": float(precision_score(y_val, val_preds, zero_division=0)),
        "val_recall": float(recall_score(y_val, val_preds, zero_division=0)),
        "duration_seconds": duration_seconds,
    }


def save_training_artifacts(
    best_result: dict[str, Any],
    model_config: dict[str, Any],
    artifacts_dir: Path = ARTIFACTS_PATH,
) -> dict[str, Path]:
    """Persist best pipeline, best estimator, model config, and hyperparameters via joblib."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    pipeline_path = artifacts_dir / BEST_MODEL_PATH.name
    estimator_path = artifacts_dir / BEST_ESTIMATOR_PATH.name
    config_path = artifacts_dir / MODEL_CONFIG_PATH.name
    hyperparams_path = artifacts_dir / HYPERPARAMS_PATH.name

    joblib.dump(best_result["best_pipeline"], pipeline_path)
    joblib.dump(best_result["best_estimator"], estimator_path)
    joblib.dump(model_config, config_path)
    joblib.dump(best_result["best_params"], hyperparams_path)

    return {
        "pipeline_path": pipeline_path,
        "estimator_path": estimator_path,
        "config_path": config_path,
        "hyperparams_path": hyperparams_path,
    }


def log_model_run_to_mlflow(
    result: dict[str, Any],
    imbalance_report: dict[str, Any],
    train_rows: int,
    val_rows: int,
    test_rows_held_out: int,
    cv_splits: int,
    scoring: str,
    random_state: int,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    is_selected: bool = False,
    saved_paths: dict[str, Path] | None = None,
) -> str:
    """Log a single candidate model run to MLflow without any customer PII."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    algorithm_name = type(result["best_estimator"]).__name__
    with mlflow.start_run(run_name=result["model_name"]) as run:
        mlflow.set_tags(
            {
                "experiment_name": experiment_name,
                "model_name": result["model_name"],
                "model_algorithm": algorithm_name,
                "selected_best": str(is_selected),
            }
        )

        params_to_log: dict[str, Any] = {
            "model_name": result["model_name"],
            "algorithm": algorithm_name,
            "cv_n_splits": cv_splits,
            "scoring_metric": scoring,
            "random_state": random_state,
            "train_rows": train_rows,
            "val_rows": val_rows,
            "test_rows_held_out": test_rows_held_out,
            "imbalance_ratio": imbalance_report["imbalance_ratio"],
            "use_resampling": imbalance_report["use_resampling"],
        }
        for key, val in result["best_params"].items():
            params_to_log[key] = "None" if val is None else val
        mlflow.log_params(params_to_log)

        mlflow.log_metrics(
            {
                f"cv_{scoring}": result["cv_best_score"],
                "val_roc_auc": result["val_roc_auc"],
                "val_f1": result["val_f1"],
                "val_precision": result["val_precision"],
                "val_recall": result["val_recall"],
                "training_duration_seconds": result["duration_seconds"],
            }
        )

        mlflow.sklearn.log_model(result["best_pipeline"], name="model")
        if is_selected and saved_paths:
            for artifact_path in saved_paths.values():
                if Path(artifact_path).exists():
                    mlflow.log_artifact(str(artifact_path), artifact_path="persisted_artifacts")

        return run.info.run_id


def register_selected_model(
    run_id: str,
    registered_model_name: str = MLFLOW_REGISTERED_MODEL_NAME,
    alias: str = MLFLOW_MODEL_ALIAS,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    metrics: dict[str, float] | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Register the selected pipeline run in MLflow Model Registry under a non-production alias."""
    if alias.lower() in {"prod", "production"}:
        raise ValueError("Do not register unverified models directly as production-ready.")

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)

    model_version = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=registered_model_name,
    )
    version = str(model_version.version)

    client.set_model_version_tag(registered_model_name, version, "run_id", run_id)
    if metrics:
        for key, val in metrics.items():
            client.set_model_version_tag(registered_model_name, version, f"metric_{key}", f"{val:.4f}")
    if params:
        for key, val in params.items():
            client.set_model_version_tag(registered_model_name, version, f"param_{key}", str(val))

    client.set_registered_model_alias(registered_model_name, alias, version)

    return {
        "registered_model_name": registered_model_name,
        "version": version,
        "alias": alias,
        "run_id": run_id,
        "model_uri": f"models:/{registered_model_name}@{alias}",
    }


def load_registered_model(
    registered_model_name: str = MLFLOW_REGISTERED_MODEL_NAME,
    alias: str | None = MLFLOW_MODEL_ALIAS,
    version: str | None = None,
    tracking_uri: str = MLFLOW_TRACKING_URI,
) -> Any:
    """Reproducibly load a registered preprocessing+model pipeline by alias or version."""
    mlflow.set_tracking_uri(tracking_uri)
    if version is not None:
        uri = f"models:/{registered_model_name}/{version}"
    elif alias is not None:
        uri = f"models:/{registered_model_name}@{alias}"
    else:
        raise ValueError("Either alias or version must be provided.")
    return mlflow.sklearn.load_model(uri)


def run_training_pipeline(
    filename: str = "Telco-Customer-Churn.csv",
    random_state: int = MODEL_RANDOM_STATE,
    cv_splits: int = CV_N_SPLITS,
    scoring: str = PRIMARY_SCORING_METRIC,
    artifacts_dir: Path = ARTIFACTS_PATH,
    track_mlflow: bool = True,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    registered_model_name: str = MLFLOW_REGISTERED_MODEL_NAME,
    model_alias: str = MLFLOW_MODEL_ALIAS,
) -> dict[str, Any]:
    """Execute the full training, tuning, validation selection, and persistence pipeline."""
    total_start = time.perf_counter()

    df = load_data(filename)
    X_train, X_val, _X_test, y_train, y_val, _y_test = split_train_val_test(
        df, random_state=random_state
    )

    imbalance_report = analyze_class_imbalance(y_train)
    preprocessor = build_preprocessor(X_train)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    model_specs = get_model_specs(random_state=random_state)

    results = []
    for model_name, spec in model_specs.items():
        result = tune_and_select_model(
            model_name=model_name,
            estimator=spec["estimator"],
            param_grid=spec["param_grid"],
            preprocessor=preprocessor,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            cv=cv,
            scoring=scoring,
        )
        results.append(result)

    # Select best model using validation ROC-AUC (with CV score as tiebreaker)
    best_result = max(results, key=lambda r: (r["val_roc_auc"], r["cv_best_score"]))

    model_config = {
        "selected_model": best_result["model_name"],
        "scoring_metric": scoring,
        "cv_n_splits": cv_splits,
        "random_state": random_state,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows_held_out": int(len(_X_test)),
        "class_imbalance": imbalance_report,
        "candidates": [
            {
                "model_name": r["model_name"],
                "cv_best_score": r["cv_best_score"],
                "val_roc_auc": r["val_roc_auc"],
                "val_f1": r["val_f1"],
                "duration_seconds": r["duration_seconds"],
                "best_params": r["best_params"],
            }
            for r in results
        ],
    }

    saved_paths = save_training_artifacts(
        best_result=best_result,
        model_config=model_config,
        artifacts_dir=artifacts_dir,
    )

    mlflow_runs: dict[str, str] = {}
    registration_info: dict[str, Any] | None = None
    if track_mlflow:
        for res in results:
            is_selected = res["model_name"] == best_result["model_name"]
            run_id = log_model_run_to_mlflow(
                result=res,
                imbalance_report=imbalance_report,
                train_rows=len(X_train),
                val_rows=len(X_val),
                test_rows_held_out=len(_X_test),
                cv_splits=cv_splits,
                scoring=scoring,
                random_state=random_state,
                experiment_name=experiment_name,
                tracking_uri=tracking_uri,
                is_selected=is_selected,
                saved_paths=saved_paths if is_selected else None,
            )
            mlflow_runs[res["model_name"]] = run_id

        best_run_id = mlflow_runs[best_result["model_name"]]
        registration_info = register_selected_model(
            run_id=best_run_id,
            registered_model_name=registered_model_name,
            alias=model_alias,
            tracking_uri=tracking_uri,
            metrics={
                f"cv_{scoring}": best_result["cv_best_score"],
                "val_roc_auc": best_result["val_roc_auc"],
                "val_f1": best_result["val_f1"],
            },
            params=best_result["best_params"],
        )

        # Verify registered pipeline loads reproducibly and produces predictions
        registered_pipeline = load_registered_model(
            registered_model_name=registered_model_name,
            alias=model_alias,
            tracking_uri=tracking_uri,
        )
        sample_X = X_val.head(3)
        sample_probs = registered_pipeline.predict_proba(sample_X)[:, 1]
        registration_info["verified_sample_predictions"] = [float(p) for p in sample_probs]

        model_config["registered_model"] = registration_info
        joblib.dump(model_config, saved_paths["config_path"])

    total_duration = round(time.perf_counter() - total_start, 3)

    return {
        "results": results,
        "best_result": best_result,
        "imbalance_report": imbalance_report,
        "saved_paths": saved_paths,
        "mlflow_experiment": experiment_name if track_mlflow else None,
        "mlflow_runs": mlflow_runs,
        "registration_info": registration_info,
        "total_duration_seconds": total_duration,
    }


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    random_state: int = MODEL_RANDOM_STATE,
) -> RandomForestClassifier:
    """Train a Random Forest classification model on preprocessed arrays."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model trained and saved to {MODEL_PATH}")
    return model


def train_with_cross_validation(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str = "random_forest",
    cv: int = CV_N_SPLITS,
    random_state: int = MODEL_RANDOM_STATE,
) -> dict[str, Any]:
    """Train model with stratified cross-validation."""
    model = RandomForestClassifier(random_state=random_state, n_jobs=-1)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, X, y, cv=skf, scoring=PRIMARY_SCORING_METRIC)
    print(f"{model_name} cross-validation ROC-AUC scores: {scores.mean():.4f} (+/- {scores.std():.4f})")
    final_model = model.fit(X, y)
    return {
        "model": final_model,
        "cv_mean": float(scores.mean()),
        "cv_std": float(scores.std()),
    }


if __name__ == "__main__":
    summary = run_training_pipeline()
    print("\n=== Class Imbalance Assessment ===")
    print(summary["imbalance_report"])
    print("\n=== Model Training & Validation Results ===")
    for res in summary["results"]:
        print(
            f"- {res['model_name']}: CV {PRIMARY_SCORING_METRIC}={res['cv_best_score']:.4f}, "
            f"Val ROC-AUC={res['val_roc_auc']:.4f}, Val F1={res['val_f1']:.4f}, "
            f"Duration={res['duration_seconds']}s, Params={res['best_params']}"
        )
    print(f"\nSelected Best Model: {summary['best_result']['model_name']}")
    if summary.get("registration_info"):
        print("Registered Model:", summary["registration_info"])
    print(f"Total Duration: {summary['total_duration_seconds']}s")
    print("Saved Artifacts:", {k: str(v) for k, v in summary["saved_paths"].items()})
