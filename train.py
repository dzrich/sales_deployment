import json
import logging
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from features import make_features

# Hide technical messages
logging.getLogger("mlflow").setLevel(logging.ERROR)

# Load configuration
with open("config.json", "r") as f:
    config = json.load(f)

# Initialize MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("store-sales-forecast")

def scores(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": mean_squared_error(y_true, y_pred) ** 0.5
    }

# Load splits
train = pd.read_csv("data/curated/sales.csv")
train["date"] = pd.to_datetime(train["date"])

# Prepare datasets
train_split = train[train["date"] < "2025-07-01"]
valid_split = train[(train["date"] >= "2025-07-01") & (train["date"] < "2025-10-01")]

X_train, y_train = make_features(train_split), train_split["sales"]
X_valid, y_valid = make_features(valid_split), valid_split["sales"]

# Calculate data version hash
import hashlib
data_version = hashlib.md5(open("data/curated/sales.csv", "rb").read()).hexdigest()[:8]

candidates = {
    "linear_regression": LinearRegression(),
    "random_forest_small": RandomForestRegressor(
        n_estimators=50,
        max_depth=4,
        random_state=config["seed"]
    ),
    "random_forest_large": RandomForestRegressor(
        n_estimators=150,
        max_depth=10,
        random_state=config["seed"]
    )
}

print("Starting training pipeline...")
for name, model in candidates.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        s = scores(y_valid, model.predict(X_valid))
        
        mlflow.log_params({
            "model_type": type(model).__name__,
            "data_version": data_version,
            "code_version": "demo-v1",
            "seed": config["seed"]
        })
        mlflow.log_metrics(s)
        
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle"
        )
        print(f"{name:<31} MAE {s['mae']:.1f} RMSE {s['rmse']:.1f}")

print("✅ Training complete. All runs tracked in MLflow.")
