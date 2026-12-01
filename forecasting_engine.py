
import joblib
import pandas as pd
from pathlib import Path


# =========================================================
# 1. PROJECT PATHS
# =========================================================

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

SUMMARY_PATH = (
    BASE_DIR / "reports" / "forecasting" /
    "KNN_Evaluation_Summary.csv"
)


# =========================================================
# 2. LOAD FORECASTING FILES
# =========================================================

def load_forecasting_files():

    required_files = [
        MODEL_PATH,
        DATASET_PATH,
        FORECAST_PATH,
        SUMMARY_PATH
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required forecasting file not found: {file_path}"
            )

    models = joblib.load(MODEL_PATH)

    data = pd.read_csv(DATASET_PATH)

    forecasts = pd.read_csv(FORECAST_PATH)

    summary = pd.read_csv(SUMMARY_PATH)

    # Standardise dates
    data["date"] = pd.to_datetime(data["date"])

    forecasts["Forecast_Date"] = pd.to_datetime(
        forecasts["Forecast_Date"]
    )

    # Standardise IDs
    data["series_id"] = data["series_id"].astype(int)

    forecasts["Series_ID"] = forecasts["Series_ID"].astype(int)

    # Sort historical records
    data = data.sort_values(
        ["series_id", "date"]
    ).reset_index(drop=True)

    return models, data, forecasts, summary


# Load saved forecasting resources once
(
    forecasting_models,
    tourism_data,
    next_month_forecasts,
    evaluation_summary
) = load_forecasting_files()


# =========================================================
# 3. GET AVAILABLE TOURISM SERIES
# =========================================================

def get_available_series():

    series_list = (
        tourism_data[
            ["series_id", "series_name"]
        ]
        .drop_duplicates()
        .sort_values("series_id")
        .reset_index(drop=True)
    )

    return series_list


# =========================================================
# 4. GET HISTORICAL DATA FOR A SERIES
# =========================================================

def get_historical_data(series_id):

    series_id = int(series_id)

    history = tourism_data[
        tourism_data["series_id"] == series_id
    ].copy()

    if history.empty:

        raise ValueError(
            f"Tourism series ID {series_id} was not found."
        )

    history = history.sort_values("date")

    return history[
        [
            "series_id",
            "series_name",
            "month_index",
            "date",
            "tourism_value"
        ]
    ].reset_index(drop=True)


# =========================================================
# 5. GET NEXT MONTH FORECAST
# =========================================================

def get_next_month_forecast(series_id):

    series_id = int(series_id)

    result = next_month_forecasts[
        next_month_forecasts["Series_ID"] == series_id
    ].copy()

    if result.empty:

        raise ValueError(
            f"No forecast available for series ID {series_id}."
        )

    if len(result) != 1:

        raise ValueError(
            f"Expected one forecast for series ID {series_id}, "
            f"but found {len(result)}."
        )

    forecast = result.iloc[0]

    return {
        "series_id": series_id,
        "forecast_date": forecast["Forecast_Date"],
        "predicted_value": float(
            forecast["Predicted_Tourism_Value"]
        )
    }


# =========================================================
# 6. GET COMPLETE SERIES FORECAST INFORMATION
# =========================================================

def get_series_forecast_details(series_id):

    history = get_historical_data(series_id)

    forecast = get_next_month_forecast(series_id)

    last_historical_date = history["date"].max()

    expected_forecast_date = (
        last_historical_date + pd.DateOffset(months=1)
    )

    if forecast["forecast_date"] != expected_forecast_date:

        raise ValueError(
            "Forecast date does not follow the last "
            "historical observation."
        )

    return {
        "history": history,
        "forecast": forecast,
        "last_historical_date": last_historical_date
    }


# =========================================================
# 7. GET MODEL INFORMATION
# =========================================================

def get_forecasting_model_info(series_id):

    series_id = int(series_id)

    if series_id not in forecasting_models:

        raise ValueError(
            f"No trained model found for series ID {series_id}."
        )

    model = forecasting_models[series_id]

    return {
        "model_type": type(
            model.named_steps["knn"]
        ).__name__,

        "preprocessing": type(
            model.named_steps["scaler"]
        ).__name__,

        "pipeline_steps": list(
            model.named_steps.keys()
        ),

        "number_of_features": model.n_features_in_,

        "number_of_neighbours": (
            model.named_steps["knn"].n_neighbors
        )
    }


# =========================================================
# 8. GET MODEL EVALUATION SUMMARY
# =========================================================

def get_forecasting_summary():

    summary_dict = {}

    for _, row in evaluation_summary.iterrows():

        summary_dict[row["Metric"]] = float(
            row["Value"]
        )

    return summary_dict


# =========================================================
# 9. GET FORECASTING OVERVIEW
# =========================================================

def get_forecasting_overview():

    return {
        "total_records": len(tourism_data),

        "total_series": tourism_data[
            "series_id"
        ].nunique(),

        "total_forecasts": len(next_month_forecasts),

        "starting_date": tourism_data["date"].min(),

        "ending_date": tourism_data["date"].max(),

        "total_saved_models": len(forecasting_models)
    }
