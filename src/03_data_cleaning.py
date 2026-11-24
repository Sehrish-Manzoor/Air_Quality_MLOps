
import pandas as pd
import numpy as np
from pathlib import Path

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input and output paths
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "PRSA_Data_Aotizhongxin.csv"
OUTPUT_DIR = PROJECT_ROOT / "processed_data"
REPORT_DIR = PROJECT_ROOT / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load original dataset
df = pd.read_csv(DATA_PATH)

print("ORIGINAL DATASET SHAPE:", df.shape)

# 1. Check missing values before cleaning
missing_before = df.isnull().sum()
missing_before.to_csv(REPORT_DIR / "missing_before_cleaning.csv")

# 2. Check duplicate records
duplicates = df.duplicated().sum()
print("\nDuplicate records:", duplicates)

df = df.drop_duplicates()

# 3. Convert infinite values into NaN
numeric_cols = df.select_dtypes(include=np.number).columns

df[numeric_cols] = df[numeric_cols].replace(
    [np.inf, -np.inf], np.nan
)

# 4. Create timestamp
df["timestamp"] = pd.to_datetime(
    df[["year", "month", "day", "hour"]],
    errors="coerce"
)

# 5. Remove invalid timestamps
invalid_timestamps = df["timestamp"].isnull().sum()
print("\nInvalid timestamps:", invalid_timestamps)

df = df.dropna(subset=["timestamp"])

# 6. Sort data chronologically
df = df.sort_values("timestamp").reset_index(drop=True)

# 7. Check missing target values
target = "PM2.5"

missing_target = df[target].isnull().sum()
print("\nMissing PM2.5 values:", missing_target)

# Remove rows where target is missing
df = df.dropna(subset=[target])

# 8. Handle missing numerical predictor values
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

for col in numeric_cols:
    if col != target:
        median_value = df[col].median()
        df[col] = df[col].fillna(median_value)

# 9. Handle missing categorical values
categorical_cols = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

for col in categorical_cols:
    mode_value = df[col].mode()

    if not mode_value.empty:
        df[col] = df[col].fillna(mode_value.iloc[0])

# 10. Check missing values after cleaning
missing_after = df.isnull().sum()
missing_after.to_csv(REPORT_DIR / "missing_after_cleaning.csv")

# 11. Save cleaned dataset
OUTPUT_PATH = OUTPUT_DIR / "cleaned_data.csv"
df.to_csv(OUTPUT_PATH, index=False)

# Final summary
print("\nCLEANING COMPLETED")
print("Final dataset shape:", df.shape)
print("Remaining missing values:", df.isnull().sum().sum())
print("Remaining duplicates:", df.duplicated().sum())
print("Cleaned dataset saved at:", OUTPUT_PATH)
