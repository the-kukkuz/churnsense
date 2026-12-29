"""ChurnSense model training module.

Trains churn prediction models using scikit-learn.
"""

import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

# Project base directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Models output path
MODELS_PATH = BASE_DIR / "mlruns"  # Using mlruns for tracking, models saved here too

MODEL_PATH = BASE_DIR / "artifacts" / "model.pkl"


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train a Random Forest classification model.
    
    Args:
        X_train: Training features
        y_train: Training target labels
        n_estimators: Number of trees in the forest
        random_state: Random seed for reproducibility
        
    Returns:
        Trained RandomForestClassifier model
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    
    model.fit(X_train, y_train)
    
    # Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    
    print(f"Model trained and saved to {MODEL_PATH}")
    return model


def train_with_cross_validation(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str = "random_forest",
    cv: int = 5,
    random_state: int = 42,
) -> dict:
    """Train model with cross-validation.
    
    Args:
        X: Feature matrix
        y: Target labels
        model_name: Name of model to train
        cv: Number of cross-validation folds
        random_state: Random seed
        
    Returns:
        Dictionary with model and cross-validation scores
    """
    from sklearn.ensemble import RandomForestClassifier
    
    model = RandomForestClassifier(random_state=random_state)
    
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    
    print(f"{model_name} cross-validation ROC-AUC scores: {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    # Train final model on full dataset
    final_model = model.fit(X, y)
    
    return {
        "model": final_model,
        "cv_mean": scores.mean(),
        "cv_std": scores.std(),
    }