"""ChurnSense SHAP explainability module.

Provides SHAP-based model explainability for churn predictions.
"""

import shap
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Project base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Output path for figures
FIGURES_PATH = BASE_DIR / "reports" / "figures"


def explain_model(model, X_background: np.ndarray, X_to_explain: np.ndarray) -> shap.Explainer:
    """Create SHAP explainer and explain model predictions.
    
    Args:
        model: Trained machine learning model
        X_background: Background data for SHAP explainer (used for expectation estimation)
        X_to_explain: Data points to explain
        
    Returns:
        SHAP Explainer object
    """
    # Create appropriate explainer based on model type
    explainer = shap.TreeExplainer(model, X_background)
    
    # Calculate SHAP values
    shap_values = explainer.shap_values(X_to_explain)
    
    return explainer, shap_values


def plot_summary_shap(explainer: shap.Explainer, X: np.ndarray, feature_names: list = None) -> plt.Axes:
    """Plot SHAP summary summary plot.
    
    Args:
        explainer: SHAP Explainer object
        X: Data to plot
        feature_names: Names of features
        
    Returns:
        Matplotlib Axes object
    """
    plt.figure(figsize=(10, 6))
    shap.summary_plot(explainer, X, feature_names=feature_names)
    return plt.gca()


def plot_beeswarm_shap(explainer: shap.Explainer, X: np.ndarray, feature_names: list = None) -> plt.Axes:
    """Plot beeswarm SHAP summary plot.
    
    Args:
        explainer: SHAP Explainer object
        X: Data to plot
        feature_names: Names of features
        
    Returns:
        Matplotlib Axes object
    """
    plt.figure(figsize=(10, 6))
    shap.summary_plot(explainer, X, feature_names=feature_names, plot_type="beeswarm")
    return plt.gca()


def plot_dependence_shap(explainer: shap.Explainer, feature_name: str, X: np.ndarray) -> plt.Axes:
    """Plot SHAP dependence plot for a specific feature.
    
    Args:
        explainer: SHAP Explainer object
        feature_name: Name of the feature to plot
        X: Data to plot against
        
    Returns:
        Matplotlib Axes object
    """
    plt.figure(figsize=(10, 6))
    shap.dependence_plot(feature_name, explainer.shap_values(X), X)
    return plt.gca()


def save_figure(fig, filename: str, dpi: int = 300) -> Path:
    """Save a matplotlib figure to disk.
    
    Args:
        fig: Matplotlib figure object
        filename: Output filename
        dpi: Dots per inch for resolution
        
    Returns:
        Path to saved figure
    """
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)
    file_path = FIGURES_PATH / filename
    fig.savefig(file_path, dpi=dpi, bbox_inches="tight")
    return file_path