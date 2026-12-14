
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
TEST_PATH = ROOT / "processed_data" / "test_features.csv"

# 2. Load the same saved model twice
bundle_one = joblib.load(MODEL_PATH)
bundle_two = joblib.load(MODEL_PATH)

# 3. Load test data
test_df = pd.read_csv(TEST_PATH)

features = bundle_one["feature_columns"]
X = test_df[features]

# 4. Generate predictions using both loaded models
predictions_one = bundle_one["pipeline"].predict(X)
predictions_two = bundle_two["pipeline"].predict(X)

# 5. Compare predictions
match = np.allclose(predictions_one, predictions_two)

print("Repeat predictions match:", match)

if not match:
    raise AssertionError(
        "Predictions from the saved package do not match."
    )
