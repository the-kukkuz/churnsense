"""ChurnSense SHAP explainability module.

Integrates SHAP with the persisted preprocessing + model pipeline,
preserving transformed feature names and handling binary classification outputs.
"""

from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from config import BASE_DIR, BEST_MODEL_PATH, MODEL_RANDOM_STATE
from src.data.load_data import load_data
from src.models.train import split_train_val_test

FIGURES_PATH = BASE_DIR / "reports" / "figures"

TREE_ESTIMATORS = (GradientBoostingClassifier, RandomForestClassifier)
LINEAR_ESTIMATORS = (LogisticRegression,)
_EXPLAINER_CACHE: dict[Path, tuple[Any, Any, Any, shap.Explainer]] = {}


def load_pipeline_components(model_path: Path = BEST_MODEL_PATH) -> tuple[Any, Any, Any]:
    """Load the persisted pipeline and return (pipeline, preprocessor, estimator)."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model pipeline not found at: {model_path}")

    pipeline = joblib.load(model_path)
    if hasattr(pipeline, "named_steps"):
        preprocessor = pipeline.named_steps.get("preprocessor")
        estimator = pipeline.named_steps.get("classifier", pipeline)
    else:
        preprocessor = None
        estimator = pipeline

    return pipeline, preprocessor, estimator


def transform_with_feature_names(
    preprocessor: Any,
    X: pd.DataFrame,
) -> tuple[np.ndarray, list[str]]:
    """Apply the saved preprocessor and return dense array + transformed feature names."""
    if preprocessor is None:
        X_arr = X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)
        names = X.columns.tolist() if isinstance(X, pd.DataFrame) else [f"f_{i}" for i in range(X_arr.shape[1])]
        return X_arr, names

    X_transformed = preprocessor.transform(X)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    else:
        X_transformed = np.asarray(X_transformed)

    if hasattr(preprocessor, "get_feature_names_out"):
        feature_names = preprocessor.get_feature_names_out().tolist()
    else:
        feature_names = [f"feature_{i}" for i in range(X_transformed.shape[1])]

    return X_transformed, feature_names


def select_shap_explainer(
    estimator: Any,
    X_background: np.ndarray | None = None,
) -> shap.Explainer:
    """Select the appropriate SHAP explainer for the underlying estimator."""
    if isinstance(estimator, TREE_ESTIMATORS):
        return shap.TreeExplainer(estimator)
    if isinstance(estimator, LINEAR_ESTIMATORS):
        if X_background is None:
            raise ValueError("X_background is required for LinearExplainer.")
        return shap.LinearExplainer(estimator, X_background)
    return shap.Explainer(estimator, X_background)


def _extract_positive_class_shap(shap_values: Any) -> np.ndarray:
    """Normalize binary classification SHAP values to shape (n_samples, n_features)."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[1] if len(shap_values) == 2 else shap_values[0])
        return arr

    arr = np.asarray(shap_values)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        return arr[:, :, 1]
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Unexpected SHAP values shape for binary classification: {arr.shape}")


def compute_shap_values(
    X_sample: pd.DataFrame,
    model_path: Path = BEST_MODEL_PATH,
    X_background: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute binary-class SHAP values on a sample using the saved pipeline."""
    _pipeline, preprocessor, estimator = load_pipeline_components(model_path)

    X_transformed, feature_names = transform_with_feature_names(preprocessor, X_sample)
    bg_transformed = None
    if X_background is not None:
        bg_transformed, _ = transform_with_feature_names(preprocessor, X_background)

    explainer = select_shap_explainer(estimator, bg_transformed)
    raw_shap = explainer.shap_values(X_transformed)
    shap_matrix = _extract_positive_class_shap(raw_shap)

    if shap_matrix.shape != X_transformed.shape:
        raise ValueError(
            f"SHAP output shape {shap_matrix.shape} does not match transformed input shape {X_transformed.shape}"
        )
    if len(feature_names) != shap_matrix.shape[1]:
        raise ValueError(
            f"Feature name count {len(feature_names)} does not match SHAP feature count {shap_matrix.shape[1]}"
        )

    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1]
    top_features = [
        {"feature": feature_names[idx], "mean_abs_shap": float(mean_abs_shap[idx])}
        for idx in top_indices[:10]
    ]

    expected = getattr(explainer, "expected_value", None)
    if isinstance(expected, (list, np.ndarray)) and len(np.atleast_1d(expected)) == 2:
        base_value = float(np.atleast_1d(expected)[1])
    elif expected is not None:
        base_value = float(np.atleast_1d(expected)[0])
    else:
        base_value = None

    return {
        "estimator_name": type(estimator).__name__,
        "explainer_type": type(explainer).__name__,
        "explainer": explainer,
        "shap_values": shap_matrix,
        "X_transformed": X_transformed,
        "feature_names": feature_names,
        "base_value": base_value,
        "top_features": top_features,
    }


def plot_summary_shap(
    shap_values: np.ndarray,
    X_transformed: np.ndarray,
    feature_names: list[str] | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot SHAP beeswarm summary plot."""
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, show=show)
    plt.title("SHAP Summary Plot (Churn Positive Class)")
    return plt.gcf()


def plot_feature_importance_bar(
    shap_values: np.ndarray,
    X_transformed: np.ndarray,
    feature_names: list[str] | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot global SHAP feature importance bar chart."""
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        plot_type="bar",
        show=show,
    )
    plt.title("SHAP Global Feature Importance")
    return plt.gcf()


def plot_dependence_shap(
    shap_values: np.ndarray,
    X_transformed: np.ndarray,
    feature_names: list[str],
    feature_name: str,
    interaction_index: str | None = "auto",
    show: bool = False,
) -> plt.Figure:
    """Plot SHAP dependence plot for a specific feature."""
    fig, ax = plt.subplots(figsize=(9, 5))
    shap.dependence_plot(
        feature_name,
        shap_values,
        X_transformed,
        feature_names=feature_names,
        interaction_index=interaction_index,
        ax=ax,
        show=show,
    )
    ax.set_title(f"SHAP Dependence Plot: {feature_name}")
    return fig


def clean_feature_names(feature_names: list[str]) -> list[str]:
    """Strip ColumnTransformer prefixes (num__/cat__) for readable labels."""
    return [name.split("__", 1)[-1] for name in feature_names]


def save_figure(fig: plt.Figure, filename: str, dpi: int = 300) -> Path:
    """Save a matplotlib figure to reports/figures/ and close it."""
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)
    file_path = FIGURES_PATH / filename
    fig.savefig(file_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return file_path


def generate_global_explanations(
    X_sample: pd.DataFrame,
    model_path: Path = BEST_MODEL_PATH,
    top_k_dependence: int = 2,
) -> dict[str, Any]:
    """Generate global SHAP plots and directional feature insights."""
    pipeline, _preprocessor, _estimator = load_pipeline_components(model_path)
    pred_probs = pipeline.predict_proba(X_sample)[:, 1]
    preds = pipeline.predict(X_sample)

    result = compute_shap_values(X_sample, model_path=model_path)
    readable_names = clean_feature_names(result["feature_names"])
    shap_vals = result["shap_values"]
    X_trans = result["X_transformed"]

    summary_path = save_figure(
        plot_summary_shap(shap_vals, X_trans, readable_names),
        "shap_summary.png",
    )
    bar_path = save_figure(
        plot_feature_importance_bar(shap_vals, X_trans, readable_names),
        "shap_feature_importance_bar.png",
    )

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_indices = np.argsort(mean_abs)[::-1]

    dependence_paths = []
    for idx in top_indices[:top_k_dependence]:
        fname = readable_names[idx]
        safe_fname = fname.replace(" ", "_").replace("/", "_")
        dep_fig = plot_dependence_shap(shap_vals, X_trans, readable_names, fname)
        dependence_paths.append(save_figure(dep_fig, f"shap_dependence_{safe_fname}.png"))

    directional_summary = []
    for idx in top_indices[:8]:
        col_vals = X_trans[:, idx]
        col_shap = shap_vals[:, idx]
        corr = float(np.corrcoef(col_vals, col_shap)[0, 1]) if np.std(col_vals) > 0 else 0.0
        direction = "increases churn" if corr >= 0 else "decreases churn"
        directional_summary.append(
            {
                "feature": readable_names[idx],
                "mean_abs_shap": float(mean_abs[idx]),
                "direction_when_high": direction,
                "corr": round(corr, 3),
            }
        )

    return {
        "sample_rows": int(len(X_sample)),
        "predicted_churn_rate": float(np.mean(preds)),
        "mean_predicted_probability": float(np.mean(pred_probs)),
        "saved_plots": [summary_path, bar_path, *dependence_paths],
        "directional_summary": directional_summary,
    }


def _get_cached_explainer(
    model_path: Path = BEST_MODEL_PATH,
    X_background: pd.DataFrame | None = None,
) -> tuple[Any, Any, Any, shap.Explainer]:
    """Load pipeline and construct SHAP explainer once per model_path."""
    resolved = model_path.resolve()
    if resolved not in _EXPLAINER_CACHE:
        pipeline, preprocessor, estimator = load_pipeline_components(model_path)
        bg_transformed = None
        if X_background is not None:
            bg_transformed, _ = transform_with_feature_names(preprocessor, X_background)
        explainer = select_shap_explainer(estimator, bg_transformed)
        _EXPLAINER_CACHE[resolved] = (pipeline, preprocessor, estimator, explainer)
    return _EXPLAINER_CACHE[resolved]


def explain_customer_prediction(
    customer_input: dict[str, Any] | pd.DataFrame,
    model_path: Path = BEST_MODEL_PATH,
    top_n: int = 5,
    X_background: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Explain a single raw customer prediction without recalculating global SHAP."""
    if isinstance(customer_input, dict):
        X_df = pd.DataFrame([customer_input])
    elif isinstance(customer_input, pd.DataFrame):
        if len(customer_input) != 1:
            raise ValueError("explain_customer_prediction expects a single customer row.")
        X_df = customer_input.copy()
    else:
        raise TypeError("customer_input must be a dict or a single-row pandas DataFrame.")

    pipeline, preprocessor, _estimator, explainer = _get_cached_explainer(
        model_path=model_path,
        X_background=X_background,
    )

    churn_probability = float(pipeline.predict_proba(X_df)[0, 1])
    predicted_class = int(pipeline.predict(X_df)[0])

    X_transformed, feature_names = transform_with_feature_names(preprocessor, X_df)
    shap_matrix = _extract_positive_class_shap(explainer.shap_values(X_transformed))
    row_shap = shap_matrix[0]
    row_vals = X_transformed[0]

    contributions = {
        name: float(val) for name, val in zip(feature_names, row_shap)
    }

    increasing = sorted(
        (
            {
                "feature": name,
                "shap_value": float(s_val),
                "transformed_value": float(f_val),
            }
            for name, s_val, f_val in zip(feature_names, row_shap, row_vals)
            if s_val > 0
        ),
        key=lambda item: item["shap_value"],
        reverse=True,
    )[:top_n]

    decreasing = sorted(
        (
            {
                "feature": name,
                "shap_value": float(s_val),
                "transformed_value": float(f_val),
            }
            for name, s_val, f_val in zip(feature_names, row_shap, row_vals)
            if s_val < 0
        ),
        key=lambda item: item["shap_value"],
    )[:top_n]

    expected = getattr(explainer, "expected_value", None)
    if isinstance(expected, (list, np.ndarray)) and len(np.atleast_1d(expected)) == 2:
        base_value = float(np.atleast_1d(expected)[1])
    elif expected is not None:
        base_value = float(np.atleast_1d(expected)[0])
    else:
        base_value = None

    return {
        "churn_probability": churn_probability,
        "predicted_class": predicted_class,
        "base_value": base_value,
        "top_increasing_features": increasing,
        "top_decreasing_features": decreasing,
        "shap_contributions": contributions,
    }


def explain_customer_predictions(
    customers: list[dict[str, Any]] | pd.DataFrame,
    model_path: Path = BEST_MODEL_PATH,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Explain multiple raw customer records."""
    if isinstance(customers, pd.DataFrame):
        records = customers.to_dict(orient="records")
    else:
        records = customers

    return [
        explain_customer_prediction(record, model_path=model_path, top_n=top_n)
        for record in records
    ]


if __name__ == "__main__":
    df = load_data()
    _X_train, X_val, _X_test, _y_train, _y_val, _y_test = split_train_val_test(df)
    sample = X_val.sample(n=min(300, len(X_val)), random_state=MODEL_RANDOM_STATE)

    explanations = generate_global_explanations(sample)
    print(f"Sample rows: {explanations['sample_rows']}")
    print(f"Predicted churn rate: {explanations['predicted_churn_rate']:.4f}")
    print(f"Mean predicted probability: {explanations['mean_predicted_probability']:.4f}")
    print("Saved plots:")
    for path in explanations["saved_plots"]:
        print(f"  - {path}")
    print("Top features & direction (when feature value is higher / present):")
    for item in explanations["directional_summary"]:
        print(
            f"  - {item['feature']}: mean|SHAP|={item['mean_abs_shap']:.4f} "
            f"({item['direction_when_high']}, corr={item['corr']})"
        )
