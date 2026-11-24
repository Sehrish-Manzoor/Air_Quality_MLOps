
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load dataset
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "PRSA_Data_Aotizhongxin.csv"

df = pd.read_csv(DATA_PATH)

# 1. Dataset dimensions
print("\n1. DATASET SHAPE")
print(df.shape)

# 2. Column names
print("\n2. COLUMN NAMES")
print(df.columns.tolist())

# 3. Data types
print("\n3. DATA TYPES")
print(df.dtypes)

# 4. Dataset information
print("\n4. DATASET INFORMATION")
df.info()

# 5. Missing values
print("\n5. MISSING VALUES")
missing = df.isnull().sum()
print(missing[missing > 0])

# Missing value percentage
missing_percentage = (df.isnull().sum() / len(df)) * 100

print("\nMISSING VALUE PERCENTAGE")
print(missing_percentage[missing_percentage > 0].round(2))

# 6. Duplicate records
print("\n6. DUPLICATE RECORDS")
print(df.duplicated().sum())

# 7. Descriptive statistics
print("\n7. DESCRIPTIVE STATISTICS")
print(df.describe().round(2))

# 8. Categorical column analysis
print("\n8. WIND DIRECTION FREQUENCY")
print(df["wd"].value_counts())

print("\n9. STATION FREQUENCY")
print(df["station"].value_counts())

# 10. Save EDA reports
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

missing.to_csv(REPORT_DIR / "missing_values_report.csv")

df.describe().to_csv(
    REPORT_DIR / "descriptive_statistics.csv"
)

print("\nEDA reports saved successfully!")
