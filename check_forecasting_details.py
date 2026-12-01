
import joblib
import pandas as pd
from pathlib import Path

# =====================================================
# 1. FILE PATHS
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

FORECAST_PATH = (
    BASE_DIR / "reports" / "forecasting" /
    "Next_Month_Forecasts.csv"
)


# =====================================================
# 2. LOAD FILES
# =====================================================

models = joblib.load(MODEL_PATH)

data = pd.read_csv(DATASET_PATH)

forecasts = pd.read_csv(FORECAST_PATH)

data["date"] = pd.to_datetime(data["date"])

forecasts["Forecast_Date"] = pd.to_datetime(
    forecasts["Forecast_Date"]
)


# =====================================================
# 3. INSPECT MODEL INPUT FEATURES
# =====================================================

print("=" * 65)
print("KNN MODEL INPUT FEATURE INSPECTION")
print("=" * 65)

for series_id in list(models.keys())[:5]:

    model = models[series_id]

    print(f"\nSeries ID: {series_id}")

    print("Model type:", type(model).__name__)

    print("Pipeline steps:", list(model.named_steps.keys()))

    print(
        "Expected number of input features:",
        model.n_features_in_
    )

    print(
        "Scaler input features:",
        model.named_steps["scaler"].n_features_in_
    )

    print(
        "KNN neighbours:",
        model.named_steps["knn"].n_neighbors
    )


# =====================================================
# 4. VERIFY FORECAST DATES
# =====================================================

print("\n" + "=" * 65)
print("FORECAST DATE VALIDATION")
print("=" * 65)

last_dates = (
    data.groupby("series_id")["date"]
    .max()
    .reset_index()
)

last_dates["Expected_Forecast_Date"] = (
    last_dates["date"] + pd.DateOffset(months=1)
)

date_check = forecasts.merge(
    last_dates,
    left_on="Series_ID",
    right_on="series_id",
    how="left"
)

date_check["Date_Matches"] = (
    date_check["Forecast_Date"]
    == date_check["Expected_Forecast_Date"]
)

print("Total forecasts:", len(date_check))

print(
    "Correct forecast dates:",
    date_check["Date_Matches"].sum()
)

print(
    "Incorrect forecast dates:",
    (~date_check["Date_Matches"]).sum()
)

print("\nFirst ten date comparisons:")

print(
    date_check[
        [
            "Series_ID",
            "date",
            "Forecast_Date",
            "Expected_Forecast_Date",
            "Date_Matches"
        ]
    ].head(10).to_string(index=False)
)

if not date_check["Date_Matches"].all():

    print("\nIncorrect forecast dates:")

    print(
        date_check[
            ~date_check["Date_Matches"]
        ].to_string(index=False)
    )


# =====================================================
# 5. CHECK FORECAST VALUES
# =====================================================

print("\n" + "=" * 65)
print("FORECAST VALUE VALIDATION")
print("=" * 65)

forecast_values = forecasts[
    "Predicted_Tourism_Value"
]

print("\nForecast statistics:")

print(forecast_values.describe())

print(
    "\nMissing predictions:",
    forecast_values.isnull().sum()
)

print(
    "Negative predictions:",
    (forecast_values < 0).sum()
)


# =====================================================
# 6. CHECK SERIES ID MATCHING
# =====================================================

print("\n" + "=" * 65)
print("SERIES ID VALIDATION")
print("=" * 65)

dataset_ids = set(data["series_id"].unique())

forecast_ids = set(forecasts["Series_ID"].unique())

model_ids = set(models.keys())

print("Dataset series:", len(dataset_ids))
print("Forecast series:", len(forecast_ids))
print("Model series:", len(model_ids))

print(
    "Dataset and forecast IDs match:",
    dataset_ids == forecast_ids
)

print(
    "Dataset and model IDs match:",
    dataset_ids == model_ids
)

print(
    "Duplicate forecast series:",
    forecasts["Series_ID"].duplicated().sum()
)


# =====================================================
# 7. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("FORECASTING DETAIL CHECK COMPLETED")
print("=" * 65)
