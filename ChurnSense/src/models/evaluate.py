"""ChurnSense model evaluation module.

Evaluates trained binary classification models on the validation dataset,
computes classification metrics with churn (1) as the positive class,
generates confusion matrices, and persists structured evaluation results.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import ARTIFACTS_PATH, BASE_DIR, BEST_MODEL_PATH, MODEL_CONFIG_PATH
from src.data.load_data import load_data
from src.models.train import split_train_val_test

MODEL_PATH = BEST_MODEL_PATH
DEFAULT_OUTPUT_PATH = BASE_DIR / "reports" / "validation_evaluation.json"
DEFAULT_TEST_OUTPUT_PATH = BASE_DIR / "reports" / "final_test_evaluation.json"
EXPECTED_MODELS = ("logistic_regression", "random_forest", "gradient_boosting")


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load a trained model or pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")
    return joblib.load(model_path)


def _resolve_positive_probabilities(model: Any, X: Any) -> np.ndarray:
    """Extract predicted probabilities for the positive churn class (label 1)."""
    probs = model.predict_proba(X)
    if hasattr(model, "classes_"):
        classes = list(model.classes_)
        if 1 in classes:
            return probs[:, classes.index(1)]
    return probs[:, 1]


def evaluate_model(
    model: Any,
    X_val: Any,
    y_val: Any,
) -> dict[str, Any]:
    """Evaluate a binary classification model on validation data (churn=1 positive)."""
    y_true = np.asarray(y_val, dtype=int)
    y_pred = np.asarray(model.predict(X_val), dtype=int)
    y_pred_prob = _resolve_positive_probabilities(model, X_val)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_prob, pos_label=1)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_pred_prob)),
        "prc_auc": float(auc(recall_curve, precision_curve)),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": {"negative": 0, "positive_churn": 1},
    }


def _find_model_path(model_name: str, selected_model: str | None, artifacts_dir: Path) -> Path | None:
    """Locate a persisted pipeline/model file for the given model name without retraining."""
    candidates = [
        artifacts_dir / f"{model_name}.pkl",
        artifacts_dir / f"{model_name}_pipeline.pkl",
    ]
    if model_name == selected_model:
        candidates.append(artifacts_dir / BEST_MODEL_PATH.name)

    for path in candidates:
        if path.exists():
            return path
    return None


def evaluate_saved_models(
    filename: str = "Telco-Customer-Churn.csv",
    artifacts_dir: Path = ARTIFACTS_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Load persisted models and evaluate them on the validation split only."""
    df = load_data(filename)
    _X_train, X_val, _X_test, _y_train, y_val, _y_test = split_train_val_test(df)

    config_path = artifacts_dir / MODEL_CONFIG_PATH.name
    model_config = joblib.load(config_path) if config_path.exists() else {}
    selected_model = model_config.get("selected_model")
    random_state = model_config.get("random_state")

    results: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for model_name in EXPECTED_MODELS:
        model_path = _find_model_path(model_name, selected_model, artifacts_dir)
        if model_path is None:
            errors[model_name] = (
                f"Model artifact not found in {artifacts_dir} "
                f"(Phase 4 only persisted the selected model '{selected_model}' to {BEST_MODEL_PATH.name})."
            )
            continue

        model = load_model(model_path)
        metrics = evaluate_model(model, X_val, y_val)
        metrics["model_path"] = str(model_path)
        results[model_name] = metrics

    payload = {
        "dataset_split": "validation",
        "validation_rows": int(len(X_val)),
        "positive_class": 1,
        "random_state": random_state,
        "selected_model": selected_model,
        "evaluated_models": results,
        "errors": errors,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return payload


def print_metrics(metrics: dict[str, Any], model_name: str = "Model") -> None:
    """Print evaluation metrics and confusion matrix in a readable format."""
    print("=" * 48)
    print(f"VALIDATION EVALUATION: {model_name}")
    print("=" * 48)
    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"Precision:   {metrics['precision']:.4f}")
    print(f"Recall:      {metrics['recall']:.4f}")
    print(f"F1 (churn):  {metrics['f1']:.4f}")
    print(f"Macro F1:    {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"ROC-AUC:     {metrics['roc_auc']:.4f}")
    print(f"PRC-AUC:     {metrics['prc_auc']:.4f}")

    cm = np.array(metrics["confusion_matrix"])
    print("\nConfusion Matrix (rows=Actual, cols=Predicted):")
    print("            | Pred: 0 (No) | Pred: 1 (Churn)")
    print(f"Actual: 0   | {cm[0, 0]:^12} | {cm[0, 1]:^15}")
    print(f"Actual: 1   | {cm[1, 0]:^12} | {cm[1, 1]:^15}")
    print("=" * 48)


def measure_inference_latency(
    model: Any,
    X_test: Any,
    single_runs: int = 100,
    batch_runs: int = 10,
) -> dict[str, Any]:
    """Measure single-row and full-batch inference latency on the test DataFrame."""
    # Warm-up calls to avoid one-time initialization skew
    for _ in range(5):
        model.predict_proba(X_test.iloc[[0]])
    model.predict_proba(X_test)

    single_latencies_ms = []
    for i in range(single_runs):
        row = X_test.iloc[[i % len(X_test)]]
        start = time.perf_counter()
        model.predict_proba(row)
        model.predict(row)
        single_latencies_ms.append((time.perf_counter() - start) * 1000.0)

    batch_latencies_ms = []
    for _ in range(batch_runs):
        start = time.perf_counter()
        model.predict_proba(X_test)
        model.predict(X_test)
        batch_latencies_ms.append((time.perf_counter() - start) * 1000.0)

    batch_mean_ms = float(np.mean(batch_latencies_ms))
    return {
        "single_customer": {
            "runs": single_runs,
            "mean_ms": float(np.mean(single_latencies_ms)),
            "median_ms": float(np.median(single_latencies_ms)),
            "p95_ms": float(np.percentile(single_latencies_ms, 95)),
        },
        "batch": {
            "runs": batch_runs,
            "batch_size": int(len(X_test)),
            "mean_ms": batch_mean_ms,
            "median_ms": float(np.median(batch_latencies_ms)),
            "p95_ms": float(np.percentile(batch_latencies_ms, 95)),
            "per_customer_ms": float(batch_mean_ms / max(len(X_test), 1)),
        },
        "methodology": (
            "Measured using time.perf_counter() on the persisted preprocessing+classifier "
            "pipeline (predict_proba + predict) after 5 single-row and 1 batch warm-up calls."
        ),
    }


def evaluate_final_test(
    filename: str = "Telco-Customer-Churn.csv",
    model_path: Path = MODEL_PATH,
    output_path: Path = DEFAULT_TEST_OUTPUT_PATH,
) -> dict[str, Any]:
    """Evaluate the selected final pipeline once on the untouched held-out test set."""
    df = load_data(filename)
    _X_train, _X_val, X_test, _y_train, _y_val, y_test = split_train_val_test(df)

    model = load_model(model_path)
    metrics = evaluate_model(model, X_test, y_test)
    latency = measure_inference_latency(model, X_test)

    size_bytes = int(model_path.stat().st_size)
    config_path = model_path.parent / MODEL_CONFIG_PATH.name
    model_config = joblib.load(config_path) if config_path.exists() else {}

    payload = {
        "dataset_split": "test",
        "test_rows": int(len(X_test)),
        "positive_class": 1,
        "selected_model": model_config.get("selected_model", "gradient_boosting"),
        "model_path": str(model_path),
        "saved_model_size_bytes": size_bytes,
        "saved_model_size_kb": round(size_bytes / 1024.0, 2),
        "metrics": metrics,
        "latency": latency,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ChurnSense models.")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run final evaluation on the held-out test set instead of validation.",
    )
    args = parser.parse_args()

    if args.test:
        test_report = evaluate_final_test()
        print(f"\nTest rows evaluated: {test_report['test_rows']}")
        print(f"Saved model size: {test_report['saved_model_size_bytes']} bytes ({test_report['saved_model_size_kb']} KB)")
        print(f"Results saved to: {DEFAULT_TEST_OUTPUT_PATH}\n")
        print_metrics(test_report["metrics"], model_name=f"{test_report['selected_model']} (TEST)")
        print("Latency:", json.dumps(test_report["latency"], indent=2))
    else:
        evaluation_report = evaluate_saved_models()
        print(f"\nValidation rows evaluated: {evaluation_report['validation_rows']}")
        print(f"Results saved to: {DEFAULT_OUTPUT_PATH}\n")

        for name, model_metrics in evaluation_report["evaluated_models"].items():
            print_metrics(model_metrics, model_name=name)

        if evaluation_report["errors"]:
            print("\nModels not evaluated (missing persisted artifacts):")
            for name, err in evaluation_report["errors"].items():
                print(f"- {name}: {err}")
