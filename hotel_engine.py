
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd


# =========================================================
# 1. PATH CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "hotel" /
    "KNN_Hotel_Booking_Model.pkl"
)

DATASET_PATH = (
    BASE_DIR / "datasets" / "hotel" /
    "Hotel_Booking_Preprocessed.csv"
)


# =========================================================
# 2. MODEL FEATURE CONFIGURATION
# =========================================================

NUMERIC_FEATURES = [
    "lead_time",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "total_guests",
    "total_nights"
]

CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "assigned_room_type",
    "deposit_type",
    "customer_type"
]

FEATURE_COLUMNS = [
    "hotel",
    "lead_time",
    "arrival_date_month",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "reserved_room_type",
    "assigned_room_type",
    "booking_changes",
    "deposit_type",
    "days_in_waiting_list",
    "customer_type",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "total_guests",
    "total_nights"
]


# =========================================================
# 3. LOAD MODEL AND DATASET
# =========================================================

@lru_cache(maxsize=1)
def load_hotel_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Hotel model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


@lru_cache(maxsize=1)
def load_hotel_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Hotel dataset not found: {DATASET_PATH}"
        )

    data = pd.read_csv(DATASET_PATH)

    return data


# =========================================================
# 4. GET INPUT OPTIONS AND DEFAULTS
# =========================================================

def get_hotel_input_options():

    data = load_hotel_dataset()

    options = {}

    for column in CATEGORICAL_FEATURES:

        values = (
            data[column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        options[column] = sorted(values)

    defaults = {}

    for column in CATEGORICAL_FEATURES:

        mode_values = data[column].mode()

        if not mode_values.empty:
            defaults[column] = str(mode_values.iloc[0])
        else:
            defaults[column] = options[column][0]

    return {
        "categorical_options": options,
        "categorical_defaults": defaults
    }


# =========================================================
# 5. GET NUMERICAL FEATURE RANGES
# =========================================================

def get_hotel_numeric_ranges():

    data = load_hotel_dataset()

    ranges = {}

    for column in NUMERIC_FEATURES:

        ranges[column] = {
            "min": float(data[column].min()),
            "max": float(data[column].max()),
            "median": float(data[column].median())
        }

    return ranges


# =========================================================
# 6. GET DATASET OVERVIEW
# =========================================================

def get_hotel_dataset_overview():

    data = load_hotel_dataset()

    return {
        "total_records": int(len(data)),
        "total_features": len(FEATURE_COLUMNS),
        "cancelled_bookings": int(
            (data["is_canceled"] == 1).sum()
        ),
        "not_cancelled_bookings": int(
            (data["is_canceled"] == 0).sum()
        ),
        "total_hotels": int(data["hotel"].nunique())
    }


# =========================================================
# 7. GET MODEL INFORMATION
# =========================================================

def get_hotel_model_info():

    model = load_hotel_model()

    classifier = model.named_steps["classifier"]

    preprocessor = model.named_steps["preprocessor"]

    return {
        "model_type": type(classifier).__name__,
        "preprocessing_type": type(preprocessor).__name__,
        "number_of_features": len(FEATURE_COLUMNS),
        "number_of_neighbours": int(classifier.n_neighbors),
        "classes": classifier.classes_.tolist(),
        "pipeline_steps": [
            name for name, _ in model.steps
        ]
    }


# =========================================================
# 8. PREDICT HOTEL BOOKING CANCELLATION
# =========================================================

def predict_cancellation(booking_data):

    model = load_hotel_model()

    if not isinstance(booking_data, dict):
        raise TypeError(
            "Booking input must be provided as a dictionary."
        )

    missing_features = [
        feature for feature in FEATURE_COLUMNS
        if feature not in booking_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Arrange features in the exact training order.
    input_data = {
        feature: booking_data[feature]
        for feature in FEATURE_COLUMNS
    }

    input_df = pd.DataFrame([input_data])

    # Ensure numerical features have numeric values.
    for column in NUMERIC_FEATURES:
        input_df[column] = pd.to_numeric(
            input_df[column],
            errors="raise"
        )

    # Ensure categorical features are strings.
    for column in CATEGORICAL_FEATURES:
        input_df[column] = (
            input_df[column].astype(str)
        )

    prediction = int(model.predict(input_df)[0])

    probability_values = model.predict_proba(input_df)[0]

    classes = model.classes_.tolist()

    probabilities = {
        int(class_label): float(probability)
        for class_label, probability
        in zip(classes, probability_values)
    }

    cancellation_probability = probabilities.get(1, 0.0)

    non_cancellation_probability = probabilities.get(0, 0.0)

    if prediction == 1:
        prediction_label = "Cancelled"
    else:
        prediction_label = "Not Cancelled"

    return {
        "prediction": prediction,
        "prediction_label": prediction_label,
        "cancellation_probability": cancellation_probability,
        "non_cancellation_probability": non_cancellation_probability,
        "probabilities": probabilities
    }