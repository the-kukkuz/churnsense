# ChurnSense: Customer Churn Prediction & Model Monitoring

## Project Overview

ChurnSense is a comprehensive customer churn prediction and model monitoring system built with Python and FastAPI. The system provides:

- **Churn prediction** using machine learning models (Random Forest, etc.)
- **Model explainability** using SHAP values
- **Model monitoring** with drift detection
- **REST API** for predictions and system health

## Project Structure

```
ChurnSense/
├── data/                   # Data directories
│   ├── raw/               # Raw input data (not tracked in git)
│   └── processed/         # Processed data for modeling
├── notebooks/             # Jupyter notebooks for EDA
│   └── 01_eda.ipynb
├── reports/               # Generated reports and figures
│   └── figures/
├── src/                   # Source code package
│   ├── __init__.py
│   ├── data/             # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── load_data.py
│   │   └── preprocess.py
│   ├── features/         # Feature engineering
│   │   ├── __init__.py
│   │   └── build_features.py
│   ├── models/           # Model training and evaluation
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   ├── explainability/   # SHAP explainability
│   │   ├── __init__.py
│   │   └── shap_explainer.py
│   ├── monitoring/       # Drift monitoring
│   │   └── drift.py
│   └── api/              # FastAPI application
│       ├── __init__.py
│       ├── main.py
│       └── schemas.py
├── tests/                # pytest test suite
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_prediction.py
│   └── test_api.py
├── mlruns/               # MLflow tracking data
├── artifacts/            # Trained models and outputs
├── .env.example         # Environment variable examples
├── .gitignore           # Git ignore rules
├── requirements.txt     # Python dependencies
├── Dockerfile           # Docker configuration
└── docker-compose.yml   # Docker Compose for development
```

## Getting Started

### Prerequisites

- Python 3.11+
- Docker (optional, for containerized deployment)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd ChurnSense
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

5. **Run the application**
   ```bash
   # Using uvicorn directly
   uvicorn src.api.main:app --host 0.0.0.0 --port 8000
   
   # Or using Docker Compose
   docker-compose up --build
   ```

6. **Access the API**
   - API documentation: http://localhost:8000/docs
   - Health check: http://localhost:8000/health
   - Root endpoint: http://localhost:8000/

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint with API status |
| `/health` | GET | Health check |
| `/predict` | POST | Single prediction (to be implemented) |
| `/predict/batch` | POST | Batch predictions (to be implemented) |

## Development

### Running Tests
```bash
pytest tests/ -v
```

### Docker Development
```bash
# Build and start services
docker-compose up --build

# Stop services
docker-compose down
```

## Configuration

Key environment variables (see `.env.example`):
- `APP_ENV`: Application environment (development/production)
- `DEBUG`: Debug mode enabled
- `PORT`: API server port
- `MLFLOW_TRACKING_URI`: MLflow tracking server URI

## Next Stages

The following functionality will be implemented in subsequent stages:

1. **Data ingestion** - Load and validate customer data from various sources
2. **Model training** - Train and tune churn prediction models
3. **API implementation** - Complete REST API with authentication and validation
4. **SHAP explainability** - Generate SHAP plots and explanations for predictions
5. **Drift monitoring** - Set up automated drift detection and alerting
6. **Model versioning** - Track models with MLflow and manage model lifecycle