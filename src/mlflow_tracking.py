
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "processed_data" / "train_features.csv"
TEST_PATH = PROJECT_ROOT / "processed_data" / "test_features.csv"

TARGET = "target_pm25_next_hour"

# Three controlled Ridge experiments
ALPHA_VALUES = [0.1, 1.0, 10.0]


# 2. Load prepared datasets
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

if TARGET not in train_df.columns or TARGET not in test_df.columns:
    raise ValueError(f"Target column '{TARGET}' was not found.")

# 3. Select numeric input features, excluding the target
numeric_columns = train_df.select_dtypes(include="number").columns.tolist()
feature_columns = [c for c in numeric_columns if c != TARGET]

if not feature_columns:
    raise ValueError("No numeric feature columns were found.")

if not set(feature_columns).issubset(test_df.columns):
    raise ValueError("Training and test feature columns do not match.")

X_train = train_df[feature_columns]
y_train = train_df[TARGET]

X_test = test_df[feature_columns]
y_test = test_df[TARGET]


# 4. Configure MLflow tracking
tracking_path = PROJECT_ROOT / "mlruns"
tracking_path.mkdir(exist_ok=True)

mlflow.set_tracking_uri(tracking_path.resolve().as_uri())
mlflow.set_experiment("Beijing_PM25_Forecasting")


# 5. Run three Ridge experiments
for alpha_value in ALPHA_VALUES:

    run_name = f"Ridge_alpha_{alpha_value}"

    model = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=alpha_value))
    ])

    with mlflow.start_run(run_name=run_name):

        # Train model
        model.fit(X_train, y_train)

        # Generate test predictions
        predictions = model.predict(X_test)

        # Calculate evaluation metrics
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        # Log parameters
        mlflow.log_param("model", "Ridge")
        mlflow.log_param("alpha", alpha_value)
        mlflow.log_param("feature_count", len(feature_columns))
        mlflow.log_param("target", TARGET)
        mlflow.log_param("training_rows", len(train_df))
        mlflow.log_param("test_rows", len(test_df))

        # Log metrics
        mlflow.log_metric("MAE", float(mae))
        mlflow.log_metric("RMSE", float(rmse))

        # Log tags
        mlflow.set_tag("station", "Aotizhongxin")
        mlflow.set_tag("forecast_horizon", "1 hour")
        mlflow.set_tag("purpose", "Ridge alpha comparison")

        # Save and log prediction results
        results = pd.DataFrame({
            "actual_PM2.5_next_hour": y_test,
            "predicted_PM2.5_next_hour": predictions
        })

        results_path = PROJECT_ROOT / "predictions_for_mlflow.csv"
        results.to_csv(results_path, index=False)

        mlflow.log_artifact(str(results_path))

        # Log trained model
        mlflow.sklearn.log_model(
            model,
            artifact_path="ridge_model"
        )

        print("\nMLflow run completed:", run_name)
        print("Alpha:", alpha_value)
        print("MAE:", round(mae, 3))
        print("RMSE:", round(rmse, 3))
        print("Features:", feature_columns)

print("\nAll three MLflow experiments completed.")
