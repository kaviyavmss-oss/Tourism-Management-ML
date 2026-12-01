
import pandas as pd

from hotel_engine import (
    HOTEL_FEATURES,
    predict_booking_cancellation,
    get_hotel_input_options,
    get_hotel_numeric_ranges,
    get_hotel_feature_groups,
    get_hotel_model_info,
    get_hotel_evaluation_summary,
    get_hotel_dataset_overview
)


# =====================================================
# 1. ENGINE OVERVIEW
# =====================================================

print("=" * 65)
print("HOTEL BOOKING ENGINE TEST")
print("=" * 65)

overview = get_hotel_dataset_overview()

print("\nHotel Dataset Overview:")

for key, value in overview.items():
    print(f"{key}: {value}")


# =====================================================
# 2. FEATURE GROUPS
# =====================================================

print("\n" + "=" * 65)
print("HOTEL INPUT FEATURE GROUPS")
print("=" * 65)

feature_groups = get_hotel_feature_groups()

for group, columns in feature_groups.items():

    print(f"\n{group.upper()} FEATURES:")

    print("Number of features:", len(columns))

    print(columns)


# =====================================================
# 3. CATEGORICAL OPTIONS
# =====================================================

print("\n" + "=" * 65)
print("CATEGORICAL INPUT OPTIONS")
print("=" * 65)

options = get_hotel_input_options()

for column, values in options.items():

    print(f"\n{column}:")

    print(values)


# =====================================================
# 4. NUMERICAL RANGES
# =====================================================

print("\n" + "=" * 65)
print("NUMERICAL FEATURE RANGES")
print("=" * 65)

ranges = get_hotel_numeric_ranges()

for column, values in ranges.items():

    print(
        f"{column}: "
        f"Min={values['minimum']:.2f}, "
        f"Max={values['maximum']:.2f}, "
        f"Median={values['median']:.2f}"
    )


# =====================================================
# 5. MODEL INFORMATION
# =====================================================

print("\n" + "=" * 65)
print("HOTEL MODEL INFORMATION")
print("=" * 65)

model_info = get_hotel_model_info()

for key, value in model_info.items():

    if key not in ["feature_names", "feature_groups"]:

        print(f"{key}: {value}")


# =====================================================
# 6. TEST WITH A REAL DATASET RECORD
# =====================================================

print("\n" + "=" * 65)
print("HOTEL CANCELLATION PREDICTION TEST")
print("=" * 65)

dataset_path = (
    "datasets/hotel/Hotel_Booking_Preprocessed.csv"
)

data = pd.read_csv(dataset_path)

# Use one actual record, but only the 28 model features
sample_booking = (
    data[HOTEL_FEATURES]
    .iloc[0]
    .to_dict()
)

result = predict_booking_cancellation(
    sample_booking
)

print("\nSelected Booking Input:")

for key, value in sample_booking.items():

    print(f"{key}: {value}")

print("\nPrediction Result:")

for key, value in result.items():

    print(f"{key}: {value}")


# =====================================================
# 7. EVALUATION SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("HOTEL MODEL EVALUATION SUMMARY")
print("=" * 65)

summary = get_hotel_evaluation_summary()

for metric, value in summary.items():

    print(f"{metric}: {value * 100:.2f}%")


# =====================================================
# 8. FINAL VALIDATION
# =====================================================

assert len(HOTEL_FEATURES) == 28

assert len(feature_groups["numeric"]) == 18

assert len(feature_groups["categorical"]) == 10

assert len(options) == 10

assert result["prediction"] in [0, 1]

assert (
    0 <= result["cancellation_probability"] <= 1
)

assert (
    0 <= result["non_cancellation_probability"] <= 1
)

assert abs(
    result["cancellation_probability"]
    + result["non_cancellation_probability"]
    - 1
) < 0.0001

assert model_info["number_of_neighbours"] == 5

assert overview["total_records"] == 56839

print("\n" + "=" * 65)
print("ALL HOTEL BOOKING ENGINE TESTS PASSED!")
print("=" * 65)
