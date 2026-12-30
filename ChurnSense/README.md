# ChurnSense

ChurnSense helps telecom teams spot customers who may leave. It predicts churn risk, shows clear reasons for each score, and tracks feature drift over time.

---

## 1. Project Overview

ChurnSense is an end-to-end machine learning app. It trains a churn model, logs runs with MLflow, explains predictions with SHAP, serves results with FastAPI, and displays them in a React web app.

## 2. Problem Statement

Keeping current customers costs less than finding new ones. When a customer leaves, the business loses steady income. ChurnSense flags high-risk customers early so a team can reach out before they cancel.

## 3. Dataset Source and Description

- **Source:** IBM Telco Customer Churn Dataset (`data/raw/Telco-Customer-Churn.csv`)
- **Size:** `7,043` rows and `21` columns (`1` ID column, `19` input features, `1` target column `Churn`)
- **Target split:** `5,174` stayed (`73.46%`) and `1,869` left (`26.54%`)
- **Missing data:** `11` rows had blank `TotalCharges` values, which are loaded as missing and filled during preprocessing.

## 4. Technology Stack

- **Backend & ML:** Python 3.11+, Pandas, NumPy, Scikit-learn, SHAP, MLflow, Joblib, FastAPI, Uvicorn, Pydantic
- **Frontend:** React, Vite, JavaScript (ES6+), Tailwind CSS, React Router, Axios, Recharts, Lucide React
- **Testing & Packaging:** Pytest, Docker

## 5. Architecture

```text
Raw CSV (data/raw/Telco-Customer-Churn.csv)
   │
   ▼
Load & Split (src/data/load_data.py, src/models/train.py)
   ├── Train (4,507 rows) ──▶ GridSearchCV + MLflow (mlruns_store/)
   ├── Val   (1,127 rows) ──▶ Model Selection ──▶ artifacts/model.pkl
   └── Test  (1,409 rows) ──▶ Final Test Report (reports/final_test_evaluation.json)
                                       │
                                       ▼
FastAPI (src/api/main.py) ◀──▶ React Frontend (frontend/)
   ├── POST /predict
   ├── POST /explain (SHAP TreeExplainer)
   ├── GET  /model-info
   └── GET  /health
```

## 6. Folder Structure

```text
ChurnSense/
├── artifacts/                 # Saved model pipeline and metadata (.pkl)
├── data/raw/                  # Raw Telco CSV file
├── frontend/                  # React + Vite + Tailwind web app
├── mlruns_store/              # Local MLflow experiments and registered model
├── notebooks/01_eda.ipynb     # EDA notebook
├── reports/                   # Evaluation JSONs, Markdown reports, SHAP PNGs
├── src/
│   ├── api/                   # FastAPI app and Pydantic schemas
│   ├── data/                  # Data loading and preprocessing helpers
│   ├── explainability/        # Global and local SHAP explanations
│   ├── features/              # Feature engineering helpers
│   ├── models/                # Training, evaluation, and prediction scripts
│   └── monitoring/            # PSI and categorical drift checks
├── tests/                     # Pytest test suite (30 tests)
├── .dockerignore
├── .env.example
├── .gitignore
├── config.py                  # Shared paths, seed, and threshold settings
├── docker-compose.yml
├── Dockerfile
├── eda_analysis.py
├── pytest.ini
├── README.md
└── requirements.txt
```

## 7. Environment Setup

```powershell
git clone <repository-url>
cd ChurnSense

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
copy .env.example .env
```

## 8. Dataset Preparation

Place `Telco-Customer-Churn.csv` inside `data/raw/`. The loader in `src/data/load_data.py` reads the file, maps `Churn` (`Yes` → `1`, `No` → `0`), converts `TotalCharges` to numbers, and trims extra spaces.

## 9. Exploratory Data Analysis (EDA)

Run the EDA script to print dataset shapes, missing counts, and churn breakdowns:

```powershell
python eda_analysis.py
```

Key findings are also written in `reports/dataset_documentation.md`.

## 10. Preprocessing

Inside `src/models/train.py`, the `ColumnTransformer` handles raw data without leaking test information:
- **Numeric features** (`tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`): median fill + `StandardScaler`
- **Categorical features** (`15` columns): most-frequent fill + `OneHotEncoder(handle_unknown="ignore")`
- **ID column** (`customerID`): dropped before training

The data is split with a fixed seed (`42`) into `4,507` train rows, `1,127` validation rows, and `1,409` held-out test rows.

## 11. Model Training

Three Scikit-learn models were tuned using 5-fold stratified cross-validation (`GridSearchCV`, `roc_auc` scoring). Because churn is moderately imbalanced (`26.54%` positive), class weights were tested instead of SMOTE.

```powershell
python -m src.models.train
```

Saved files in `artifacts/`:
- `model.pkl` (`149,549` bytes) — full preprocessing and classifier pipeline
- `best_estimator.pkl` — winning classifier
- `model_config.pkl` — split sizes, candidate scores, and registry info
- `selected_hyperparameters.pkl` — tuned parameters

## 12. Model Comparison

Validation results (`1,127` rows, from `reports/model_comparison.md`):

| Model | 5-Fold CV ROC-AUC | Val ROC-AUC | Val F1 |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting (Selected)** | `0.8438` | **`0.8522`** | `0.5850` |
| Logistic Regression | `0.8437` | `0.8484` | `0.6229` |
| Random Forest | `0.8438` | `0.8477` | `0.4935` |

Gradient Boosting was chosen because it gave the best Validation ROC-AUC (`0.8522`) and ranked churn risk best across thresholds.

## 13. Final Evaluation Metrics

Evaluated once on the untouched test split (`1,409` rows, `reports/final_test_evaluation.json`):

| Metric | Test Score |
| :--- | :---: |
| Accuracy | `0.7991` |
| Precision (Churn) | `0.6655` |
| Recall (Churn) | `0.4893` |
| F1 (Churn) | `0.5639` |
| Macro F1 | `0.7167` |
| Weighted F1 | `0.7884` |
| ROC-AUC | `0.8444` |

- **Confusion Matrix:** `943` True Negatives, `92` False Positives, `191` False Negatives, `183` True Positives
- **Inference Latency:** `16.50 ms` mean per single customer (`100` runs); `41.56 ms` mean for a `1,409`-row batch (`0.0295 ms` per customer)

## 14. SHAP Explainability

`src/explainability/shap_explainer.py` uses `shap.TreeExplainer` on the saved `GradientBoostingClassifier` and keeps all `44` transformed feature names.

```powershell
python -m src.explainability.shap_explainer
```

- Global charts saved in `reports/figures/`: `shap_summary.png`, `shap_feature_importance_bar.png`, `shap_dependence_Contract_Month-to-month.png`, and `shap_dependence_tenure.png`.
- Local explanations for one customer run through `explain_customer_prediction()` and `POST /explain`.

## 15. MLflow Experiment Tracking

All training runs are logged locally in `mlruns_store/` under experiment `ChurnSense-Churn-Prediction`. The selected pipeline is registered as `ChurnSense-Churn-Classifier` version `1` with alias `@candidate`.

Start the local MLflow UI:

```powershell
mlflow ui --backend-store-uri ./mlruns_store
```

## 16. FastAPI Endpoints

Start the API server:

```powershell
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

| Method | Endpoint | What it does |
| :--- | :--- | :--- |
| `GET` | `/` | Returns API name, version, and environment |
| `GET` | `/health` | Checks if the saved model loaded (`200` or `503`) |
| `GET` | `/model-info` | Returns model name, algorithm, steps, and MLflow registry info |
| `POST` | `/predict` | Validates raw customer JSON and returns class, probability, risk tier, and version |
| `POST` | `/explain` | Returns predicted class, probability, and top positive/negative SHAP drivers |

## 17. Drift Monitoring

`src/monitoring/drift.py` compares new customer batches against the `4,507`-row training split (`X_train`) using quantile PSI for numbers and PSI/TVD for categories.

```powershell
python -m src.monitoring.drift
```

It saves a report to `reports/monitoring_report.md`. On `X_val` (`1,127` rows), overall PSI was `0.003359` (`OK`, no threshold alerts).

## 18. Frontend Setup

The React app in `frontend/` has four sections (`Dashboard`, `Predict`, `Models`, and `FAQ`) with a dark blue theme and a transparent glassmorphic navbar.

```powershell
cd frontend
copy .env.example .env
npm install
npm run dev
```

Set `VITE_API_BASE_URL=http://localhost:8000` in `frontend/.env`.

## 19. Docker Deployment

`Dockerfile` uses `python:3.11-slim`, installs `requirements.txt`, copies `config.py`, `src/`, and `artifacts/`, exposes port `8000`, and starts Uvicorn. `.dockerignore` excludes raw datasets, tests, notebooks, and local caches.

```powershell
docker build -t churnsense-api:latest .
docker run -p 8000:8000 churnsense-api:latest
```

*(Note: `docker build` could not be verified locally because the Docker Desktop daemon was not running.)*

## 20. Testing Instructions

Run all `30` backend unit and API tests:

```powershell
pytest
```

Build the frontend for production:

```powershell
cd frontend
npm run build
```

## 21. Limitations

- **Recall is moderate (`0.4893`):** At the default `0.5` cutoff, about half of actual churners are missed on the test set.
- **No backend database:** FastAPI does not store past predictions, so the Dashboard only tracks predictions made in the current browser session.
- **Offline performance & drift:** FastAPI does not expose `/performance` or `/monitoring` endpoints yet; those reports are generated offline.
- **Docker build unverified locally:** The Docker image build was not completed because Docker Desktop was stopped.

## 22. Future Improvements

- Tune the probability cutoff on validation data to raise churn recall if retention outreach is cheap.
- Add a database (such as PostgreSQL) to store predictions and track live drift through a FastAPI monitoring endpoint.
- Add an API endpoint to serve saved evaluation metrics and ROC curve points directly to the `Models` tab.
- Run `docker build` and container smoke tests in CI/CD before deploying to Render.
