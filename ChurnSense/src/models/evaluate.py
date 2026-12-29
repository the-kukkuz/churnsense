"""ChurnSense model evaluation module.

Evaluates trained models and generates performance metrics.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    auc,
)

# Project base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Models path
MODEL_PATH = BASE_DIR / "artifacts" / "model.pkl"


def load_model(model_path: Path = MODEL_PATH):
    """Load a trained model from disk.
    
    Args:
        model_path: Path to the model file
        
    Returns:
        Loaded model object
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")
    
    model = joblib.load(model_path)
    return model


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Evaluate model performance on test data.
    
    Args:
        model: Trained model object
        X_test: Test features
        y_test: Test target labels
        
    Returns:
        Dictionary with evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    roc_auc = roc_auc_score(y_test, y_pred_prob)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    
    # Calculate PRC AUC
    precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
    prc_auc = auc(recall, precision)
    
    metrics = {
        "roc_auc": float(roc_auc),
        "prc_auc": float(prc_auc),
        "confusion_matrix": cm.tolist(),
        "accuracy": float((cm[0, 0] + cm[1, 1]) / cm.sum()),
        "precision": float(report["1"]["precision"]) if "1" in report else 0.0,
        "recall": float(report["1"]["recall"]) if "1" in report else 0.0,
        "f1": float(report["1"]["f1-score"]) if "1" in report else 0.0,
    }
    
    return metrics


def print_metrics(metrics: dict) -> None:
    """Print evaluation metrics in a readable format.
    
    Args:
        metrics: Dictionary of evaluation metrics
    """
    print("=" * 40)
    print("MODEL EVALUATION METRICS")
    print("=" * 40)
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"PRC-AUC: {metrics['prc_auc']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (class 1): {metrics['precision']:.4f}")
    print(f"Recall (class 1): {metrics['recall']:.4f}")
    print(f"F1 Score (class 1): {metrics['f1']:.4f}")
    print("=" * 40)
    
    # Print confusion matrix
    cm = np.array(metrics["confusion_matrix"])
    print("\nConfusion Matrix:")
    print(f"        | Predicted: 0   | Predicted: 1")
    print(f"Actual: 0 |   {cm[0, 0]:^6}     |   {cm[0, 1]:^6}")
    print(f"Actual: 1 |   {cm[1, 0]:^6}     |   {cm[1, 1]:^6}")