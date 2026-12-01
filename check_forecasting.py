
import joblib
import pandas as pd
from pathlib import Path

# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "forecasting" /
    "KNN_Forecasting_Models.pkl"
)

DATASET_PATH = (
    BASE_DIR / "datasets" / "forecasting" /
    "Tourism_Monthly_Preprocessed.csv"
)

REPORT_DIR = BASE_DIR / "reports" / "forecasting"

FORECAST_PATH = REPORT_DIR / "Next_Month_Forecasts.csv"

SUMMARY_PATH = REPORT_DIR / "KNN_Evaluation_Summary.csv"


# =====================================================
# 2. CHECK FILES
# =====================================================

print("=" * 65)
print("TOURISM DEMAND FORECASTING - VALIDATION")
print("=" * 65)

files = {
    "Forecasting Model": MODEL_PATH,
    "Tourism Dataset": DATASET_PATH,
    "Next Month Forecasts": FORECAST_PATH,
    "Evaluation Summary": SUMMARY_PATH
}

for name, path in files.items():

    if path.exists():
        print(f"PASS: {name}")
    else:
        print(f"MISSING: {name}")


# =====================================================
# 3. LOAD SAVED FORECASTING MODEL
# =====================================================

print("\n" + "=" * 65)
print("SAVED KNN FORECASTING MODEL")
print("=" * 65)

models = joblib.load(MODEL_PATH)

print("Object type:", type(models).__name__)

if isinstance(models, dict):

    print("Number of saved entries:", len(models))

    print("\nDictionary keys:")
    print(list(models.keys())[:10])

    if len(models) > 0:

        first_key = next(iter(models))

        first_value = models[first_key]

        print("\nFirst entry key:", first_key)
        print("First entry type:", type(first_value).__name__)

        if hasattr(first_value, "steps"):

            print("\nPipeline steps:")

            for name, step in first_value.steps:
                print(name, ":", type(step).__name__)

        elif isinstance(first_value, dict):

            print("\nFirst entry dictionary keys:")
            print(list(first_value.keys()))

elif isinstance(models, list):

    print("Number of saved models:", len(models))

    if models:
        print("First model type:", type(models[0]).__name__)

else:

    print("Saved model object:")
    print(models)


# =====================================================
# 4. LOAD TOURISM DATASET
# =====================================================

print("\n" + "=" * 65)
print("TOURISM DATASET INSPECTION")
print("=" * 65)

data = pd.read_csv(DATASET_PATH)

print("Dataset shape:", data.shape)

print("\nDataset columns:")
print(list(data.columns))

print("\nFirst five records:")
print(data.head())

print("\nMissing values:")
print(data.isnull().sum())

if "series_id" in data.columns:
    print("\nUnique time series:", data["series_id"].nunique())

if "date" in data.columns:

    data["date"] = pd.to_datetime(data["date"])

    print("Starting date:", data["date"].min())
    print("Ending date:", data["date"].max())


# =====================================================
# 5. LOAD NEXT MONTH FORECASTS
# =====================================================

print("\n" + "=" * 65)
print("NEXT MONTH FORECASTS")
print("=" * 65)

forecasts = pd.read_csv(FORECAST_PATH)

print("Forecast shape:", forecasts.shape)

print("\nForecast columns:")
print(list(forecasts.columns))

print("\nFirst ten forecast records:")
print(forecasts.head(10).to_string(index=False))


# =====================================================
# 6. LOAD EVALUATION SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("KNN EVALUATION SUMMARY")
print("=" * 65)

summary = pd.read_csv(SUMMARY_PATH)

print("Summary shape:", summary.shape)

print("\nSummary columns:")
print(list(summary.columns))

print("\nSummary contents:")
print(summary.head(10).to_string(index=False))


# =====================================================
# 7. FINAL RESULT
# =====================================================

print("\n" + "=" * 65)
print("FORECASTING INSPECTION COMPLETED")
print("=" * 65)
