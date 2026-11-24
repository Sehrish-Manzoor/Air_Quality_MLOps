# Air Quality Prediction Using Machine Learning

## Project Overview
This project focuses on analysing Beijing air-quality data and predicting PM2.5 concentration one hour ahead using machine learning.

## Dataset
- Dataset: Beijing Multi-Site Air Quality
- Station: Aotizhongxin
- Raw dataset is stored locally in `data/raw/`.

## Project Workflow
1. Dataset loading and inspection
2. Exploratory Data Analysis (EDA)
3. Data preprocessing
4. Feature engineering
5. Chronological training, validation and testing split
6. Ridge Regression model training
7. Model evaluation using MAE and RMSE

## Project Structure
- `src/` - Python source scripts
- `data/raw/` - Original dataset
- `processed_data/` - Prepared datasets
- `models/` - Trained model artifacts
- `reports/` - Analysis and evaluation reports
- `notebooks/` - Jupyter notebooks
- `.dvc/` - DVC configuration

## Environment Setup
Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Model Evaluation
The Ridge Regression model is evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

## Version Control
Git is used to track source code and documentation. DVC is used for data and model versioning.

## Project Status
- Practical 04: Feature engineering and chronological data splitting
- Practical 05: Ridge Regression training and evaluation
- Practical 06: Git version control (in progress)
