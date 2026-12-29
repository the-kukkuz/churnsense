# ChurnSense

Customer churn prediction and model monitoring system built with Python, Scikit-learn, and FastAPI using the IBM Telco Customer Churn dataset (`Telco-Customer-Churn.csv`).

---

## Workflow at a Glance

```text
data/raw/Telco-Customer-Churn.csv
        │
        ▼  1. Load & clean raw types (src/data/load_data.py)
        │
        ▼  2. Stratified Train / Val / Test split (src/models/train.py)
        │     • Test set (20%) is strictly held out
        │     • Class imbalance assessed (~73.5% No / ~26.5% Yes)
        │
        ▼  3. Preprocess + Tune 3 models with 5-fold Stratified CV (GridSearchCV)
        │     • Logistic Regression, Random Forest, Gradient Boosting
        │     • Best model selected on Validation ROC-AUC
        │
        ▼  4. Persist artifacts via joblib (artifacts/)
        │     • model.pkl (full preprocessing + classifier pipeline)
        │     • best_estimator.pkl, model_config.pkl, selected_hyperparameters.pkl
        │
        ▼  5. Inference & API (src/models/predict.py, src/api/main.py)
```

---

## Quick Start

### 1. Setup Environment
```bash
git clone <repository-url>
cd ChurnSense

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Place `Telco-Customer-Churn.csv` in `data/raw/`.

### 2. Run Model Training
Trains Logistic Regression, Random Forest, and Gradient Boosting using stratified 5-fold cross-validation, selects the best pipeline on the validation split, and saves artifacts to `artifacts/`:

```bash
python -m src.models.train
```

### 3. Run Sample Predictions
```bash
python -c "from src.data.load_data import load_data; from src.models.predict import predict_from_dataframe; df = load_data().head(5); print(predict_from_dataframe(df)[['customerID', 'churn_probability', 'churn_prediction', 'confidence']])"
```

### 4. Run Tests
```bash
pytest tests/test_prediction.py tests/test_training.py tests/test_preprocessing.py
```

### 5. Start the API
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
- Docs: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`

Or with Docker:
```bash
docker-compose up --build
```

---

## Project Structure

```text
ChurnSense/
├── config.py                      # Central paths, schema columns, split & CV settings
├── eda_analysis.py                # Exploratory data analysis script
├── pytest.ini                     # Pytest configuration
├── requirements.txt               # Python dependencies
├── Dockerfile / docker-compose.yml
├── data/
│   └── raw/Telco-Customer-Churn.csv
├── notebooks/
│   └── 01_eda.ipynb
├── reports/
│   └── dataset_documentation.md
├── artifacts/                     # Persisted model, estimator, config, hyperparams
├── src/
│   ├── data/
│   │   ├── load_data.py           # CSV loading and type normalization
│   │   └── preprocess.py          # Missing value handling, encoding, scaling
│   ├── features/
│   │   └── build_features.py      # Tenure category & charge ratio features
│   ├── models/
│   │   ├── train.py               # Stratified split, GridSearchCV tuning, joblib persistence
│   │   ├── evaluate.py            # ROC-AUC, PRC-AUC, confusion matrix metrics
│   │   └── predict.py             # Single, batch, and DataFrame inference
│   ├── explainability/
│   │   └── shap_explainer.py      # SHAP summary, beeswarm, dependence plots
│   ├── monitoring/
│   │   └── drift.py               # PSI-based dataset drift detection
│   └── api/
│       ├── main.py                # FastAPI app (`/` and `/health`)
│       └── schemas.py             # Pydantic request/response schemas
└── tests/
    ├── test_preprocessing.py
    ├── test_training.py
    ├── test_prediction.py
    └── test_api.py
```

---

## Configuration

Settings in `config.py` (overridable via `.env`):
- `APP_ENV`, `DEBUG`, `PORT` — API runtime settings
- `MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACT_ROOT` — MLflow tracking
- `MODEL_RANDOM_STATE` (`42`), `MODEL_TEST_SIZE` (`0.2`), `MODEL_VAL_SIZE` (`0.2`), `CV_N_SPLITS` (`5`), `PRIMARY_SCORING_METRIC` (`roc_auc`)
