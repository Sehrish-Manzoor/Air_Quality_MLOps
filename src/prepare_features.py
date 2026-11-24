
from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error

# ==========================================
# STAGE A: PATHS AND DATA LOADING
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

# Use original dataset to preserve hourly timestamps
INPUT = ROOT / "data" / "raw" / "PRSA_Data_Aotizhongxin.csv"

OUTPUT = ROOT / "processed_data"
OUTPUT.mkdir(parents=True, exist_ok=True)

if not INPUT.is_file():
    raise FileNotFoundError(f"Dataset not found: {INPUT}")

df = pd.read_csv(INPUT)

print("Original rows:", len(df))


# ==========================================
# STAGE B: TIMESTAMP CONSTRUCTION
# ==========================================

required = ["year", "month", "day", "hour"]

if not all(col in df.columns for col in required):
    raise ValueError("Required date columns are missing")

df["timestamp"] = pd.to_datetime(
    df[required],
    errors="coerce"
)

if df["timestamp"].isna().any():
    raise ValueError("Invalid timestamps detected")

df = df.sort_values("timestamp").reset_index(drop=True)

# Check duplicate timestamps
if df["timestamp"].duplicated().any():
    raise ValueError("Duplicate timestamps detected")

# Check hourly continuity
intervals = df["timestamp"].diff().dropna()

if not intervals.eq(pd.Timedelta(hours=1)).all():
    raise ValueError("Hourly gaps detected")

print("Hourly timestamp sequence verified")


# ==========================================
# STAGE C: TARGET AND FEATURE ENGINEERING
# ==========================================

df["PM2.5"] = pd.to_numeric(
    df["PM2.5"],
    errors="coerce"
)

# Previous PM2.5 readings
df["pm25_lag1"] = df["PM2.5"].shift(1)
df["pm25_lag2"] = df["PM2.5"].shift(2)


# Time feature
df["hour_of_day"] = df["timestamp"].dt.hour

# Next-hour prediction target
df["target_pm25_next_hour"] = df["PM2.5"].shift(-1)

# Define model inputs and target
feature_cols = [
    "PM2.5",
    "pm25_lag1",
    "pm25_lag2",
    "hour_of_day"
]
target_col = "target_pm25_next_hour"

# Remove incomplete supervised observations
model_df = df[
    ["timestamp"] + feature_cols + [target_col]
].dropna().copy()

print("\nUsable supervised rows:", len(model_df))

print("\nFirst three supervised observations:")
print(model_df.head(3).to_string(index=False))


# ==========================================
# STAGE D: CHRONOLOGICAL SPLITTING
# ==========================================

n = len(model_df)

train_end = int(n * 0.70)
valid_end = int(n * 0.85)

train = model_df.iloc[:train_end].copy()
valid = model_df.iloc[train_end:valid_end].copy()
test = model_df.iloc[valid_end:].copy()

# Check all splits are non-empty
assert len(train) > 0
assert len(valid) > 0
assert len(test) > 0

# Verify chronological ordering
assert train["timestamp"].max() < valid["timestamp"].min()
assert valid["timestamp"].max() < test["timestamp"].min()


# ==========================================
# STAGE E: PREVENT TARGET CROSSING
# ==========================================

# Remove final row from training and validation
train = train.iloc[:-1].copy()
valid = valid.iloc[:-1].copy()


# ==========================================
# STAGE F: SAVE SPLITS
# ==========================================

for name, part in [
    ("train", train),
    ("validation", valid),
    ("test", test)
]:

    part.to_csv(
        OUTPUT / f"{name}_features.csv",
        index=False
    )

    print(
        f"{name} rows: {len(part)} | "
        f"Start: {part['timestamp'].min()} | "
        f"End: {part['timestamp'].max()}"
    )


# ==========================================
# STAGE G: PERSISTENCE BASELINE
# ==========================================

# Predict next-hour PM2.5 using current PM2.5
baseline_predictions = test["PM2.5"]

actual_values = test[target_col]

mae = mean_absolute_error(
    actual_values,
    baseline_predictions
)

print(f"\nTest persistence MAE: {mae:.2f}")


# ==========================================
# STAGE H: SAVE SUMMARY
# ==========================================

summary_path = OUTPUT / "split_summary.txt"

with open(summary_path, "w", encoding="utf-8") as f:

    f.write("AIR QUALITY FORECASTING SUMMARY\n")
    f.write("--------------------------------\n")

    f.write(f"Original rows: {len(df)}\n")
    f.write(f"Usable supervised rows: {n}\n")

    f.write(f"Training rows: {len(train)}\n")
    f.write(f"Validation rows: {len(valid)}\n")
    f.write(f"Testing rows: {len(test)}\n")

    f.write(f"Persistence test MAE: {mae:.2f}\n")

print("\nFEATURE PREPARATION COMPLETED!")
print("Output directory:", OUTPUT)
print("Summary saved:", summary_path)
