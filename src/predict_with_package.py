
from pathlib import Path
import joblib
import pandas as pd

# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
TEST_PATH = ROOT / "processed_data" / "test_features.csv"
OUTPUT_PATH = ROOT / "reports" / "packaged_predictions.csv"

# 2. Load saved model package
bundle = joblib.load(MODEL_PATH)

pipeline = bundle["pipeline"]
feature_columns = bundle["feature_columns"]
target_column = bundle["target_column"]

# 3. Load new data
incoming_df = pd.read_csv(TEST_PATH)

# 4. Validate required features
missing_features = [
    col for col in feature_columns
    if col not in incoming_df.columns
]

if missing_features:
    raise ValueError(
        f"Incoming data is missing required features: {missing_features}"
    )

# 5. Generate predictions without retraining
X_new = incoming_df[feature_columns]
predictions = pipeline.predict(X_new)

# 6. Save predictions
results = pd.DataFrame({
    "predicted_" + target_column: predictions
})

if target_column in incoming_df.columns:
    results["actual_" + target_column] = (
        incoming_df[target_column].values
    )

OUTPUT_PATH.parent.mkdir(exist_ok=True)
results.to_csv(OUTPUT_PATH, index=False)

# 7. Display results
print("Inference completed without retraining.")
print("Rows predicted:", len(results))
print("Saved predictions:", OUTPUT_PATH)
print(results.head())
