
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# 1. Project configuration
ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "processed_data" / "train_features.csv"
TEST_PATH = ROOT / "processed_data" / "test_features.csv"
MODEL_DIR = ROOT / "models"

TARGET = "target_pm25_next_hour"
FINAL_ALPHA = 1.0

FEATURE_COLUMNS = [
    "PM2.5",
    "pm25_lag1",
    "pm25_lag2",
    "hour_of_day"
]

MODEL_DIR.mkdir(exist_ok=True)


# 2. Load training and test data
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

for column in [TARGET] + FEATURE_COLUMNS:
    if column not in train_df.columns:
        raise ValueError(f"Training data is missing: {column}")

    if column not in test_df.columns:
        raise ValueError(f"Test data is missing: {column}")

train_df = train_df.dropna(subset=[TARGET]).copy()
test_df = test_df.dropna(subset=[TARGET]).copy()

X_train = train_df[FEATURE_COLUMNS]
y_train = train_df[TARGET]

X_test = test_df[FEATURE_COLUMNS]
y_test = test_df[TARGET]


# 3. Create preprocessing and Ridge pipeline
pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("regressor", Ridge(alpha=FINAL_ALPHA))
])


# 4. Train and evaluate
pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)

mae = float(mean_absolute_error(y_test, predictions))
rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))


# 5. Calculate SHA-256 file hashes
def sha256_file(file_path):
    digest = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


train_hash = sha256_file(TRAIN_PATH)
test_hash = sha256_file(TEST_PATH)


# 6. Save model and feature information
model_bundle = {
    "pipeline": pipeline,
    "feature_columns": FEATURE_COLUMNS,
    "target_column": TARGET,
    "model_name": "Ridge",
    "hyperparameters": {"alpha": FINAL_ALPHA}
}

model_path = MODEL_DIR / "pm25_model.joblib"
joblib.dump(model_bundle, model_path)


# 7. Configure MLflow
mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
mlflow.set_experiment("Beijing_PM25_Forecasting")


# 8. Save metadata and log the package
with mlflow.start_run(
    run_name="Final_Ridge_Model_Package"
) as run:

    metadata = {
        "project": "Beijing PM2.5 one-hour-ahead forecasting",
        "station": "Aotizhongxin",
        "target_column": TARGET,
        "feature_columns": FEATURE_COLUMNS,
        "model_name": "Ridge",
        "alpha": FINAL_ALPHA,
        "training_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "MAE": mae,
        "RMSE": rmse,
        "training_csv_sha256": train_hash,
        "test_csv_sha256": test_hash,
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mlflow_run_id": run.info.run_id
    }

    metadata_path = MODEL_DIR / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    mlflow.log_params({
        "model": "Ridge",
        "alpha": FINAL_ALPHA,
        "target": TARGET,
        "feature_count": len(FEATURE_COLUMNS)
    })

    mlflow.log_metrics({
        "MAE": mae,
        "RMSE": rmse
    })

    mlflow.set_tags({
        "station": "Aotizhongxin",
        "purpose": "final model package",
        "forecast_horizon": "1 hour"
    })

    mlflow.log_artifact(
        str(model_path),
        artifact_path="model_package"
    )

    mlflow.log_artifact(
        str(metadata_path),
        artifact_path="model_package"
    )


# 9. Display results
print("Model packaging completed.")
print("Model file:", model_path)
print("Metadata file:", metadata_path)
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("Number of features:", len(FEATURE_COLUMNS))
