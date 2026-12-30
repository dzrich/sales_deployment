import uuid
import datetime
import pandas as pd
import mlflow
from fastapi import FastAPI
from pydantic import BaseModel, Field
from features import make_features

# Configure MLflow to load the champion model
mlflow.set_tracking_uri("sqlite:///mlflow.db")
MODEL_NAME = "store-sales-model"

champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")

# Define the input contract with validations
class SalesRequest(BaseModel):
    store_id: int = Field(ge=1, le=5)
    date: datetime.date
    last_week_sales: float = Field(ge=0)
    avg_last_7_days: float = Field(ge=0)

# Define the output contract
class SalesResponse(BaseModel):
    prediction: float
    model_version: str
    request_id: str

app = FastAPI(title="Store Sales API")
prediction_log = []

@app.post("/predict", response_model=SalesResponse)
def predict(req: SalesRequest):
    # Prepare single-row DataFrame for feature pipeline
    features = make_features(pd.DataFrame([req.model_dump()]))
    
    prediction_val = round(float(champion.predict(features)[0]), 1)
    req_id = str(uuid.uuid4())[:8]

    result = {
        "prediction": prediction_val,
        "model_version": "champion",
        "request_id": req_id
    }

    # Log the request for monitoring
    prediction_log.append({
        **req.model_dump(),
        **result,
        "timestamp": datetime.datetime.now().isoformat()
    })

    return result
