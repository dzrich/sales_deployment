# Store Sales Forecast System (MLOps Production Pipeline)

An end-to-end production-ready forecasting application designed to assist store managers in determining optimal inventory stock levels for tomorrow's sales.

## 📋 Project Architecture & Artifacts
This repository is organized as a modular microservice:
- **`config.json`**: Core parameters, metadata, and seeds.
- **`features.py`**: Shared, time-leakage protected feature engineering pipelines.
- **`train.py`**: Model training, candidate evaluations, and experiment tracking using MLflow.
- **`app.py`**: FastAPI serving gateway utilizing the registered MLflow 'champion' model with structured contract schemas.
- **`Dockerfile` & `.dockerignore`**: Containerization blueprints for cloud and local deployments.

---

## 🛠️ Getting Started & Setup

### 1. Install Dependencies
Clone the repository and install the production dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run Model Training Pipeline
Execute the training script to evaluate candidate regressors and track details under MLflow:
```bash
python train.py
```
This populates your local SQLite tracking DB (`mlflow.db`) and registers eligible candidate models.

### 3. Start the FastAPI Service
To boot up the serving backend, ensure MLflow environment configurations point to the SQLite DB, and use `uvicorn`:
```bash
export MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## 🧪 Running ML Pipeline Tests
Four critical automated tests are established to ensure reliability across data structures, validation properties, and execution latency:
1. **Unit Feature Test**: Verifies calendar features (e.g., weekend tags) are correctly aligned.
2. **Data Quality Test**: Confirms schema boundaries, non-null requirements, and ranges.
3. **Baseline Comparison**: Assures model quality is superior to previous-week persistence models.
4. **Integration Test**: Asserts end-to-end model retrieval and response structural boundaries.

To run quality and latency tests in Python:
```python
# In your test environment, run:
pytest
```

---

## 🔌 Querying the FastAPI Endpoint

### REST Endpoint Details
- **URL**: `http://localhost:8000/predict`
- **Method**: `POST`

### JSON Input Payload Contract
```json
{
  "store_id": 3,
  "date": "2026-01-03",
  "last_week_sales": 120.0,
  "avg_last_7_days": 115.0
}
```

### Example cURL Command
```bash
curl -X POST "http://localhost:8000/predict"      -H "Content-Type: application/json"      -d '{
       "store_id": 3,
       "date": "2026-01-03",
       "last_week_sales": 120.0,
       "avg_last_7_days": 115.0
     }'
```

### JSON Output Payload Contract
```json
{
  "prediction": 138.0,
  "model_version": "1",
  "request_id": "3b205b85"
}
```
