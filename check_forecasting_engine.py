
from forecasting_engine import (
    get_available_series,
    get_historical_data,
    get_next_month_forecast,
    get_series_forecast_details,
    get_forecasting_model_info,
    get_forecasting_summary,
    get_forecasting_overview
)


# =====================================================
# 1. ENGINE OVERVIEW
# =====================================================

print("=" * 65)
print("FORECASTING ENGINE TEST")
print("=" * 65)

print("\nForecasting Overview:")

overview = get_forecasting_overview()

for key, value in overview.items():
    print(f"{key}: {value}")


# =====================================================
# 2. AVAILABLE TOURISM SERIES
# =====================================================

print("\n" + "=" * 65)
print("AVAILABLE TOURISM SERIES")
print("=" * 65)

series = get_available_series()

print("Number of series:", len(series))

print("\nFirst five series:")
print(series.head().to_string(index=False))


# =====================================================
# 3. HISTORICAL DATA TEST
# =====================================================

test_series_id = 1

print("\n" + "=" * 65)
print("HISTORICAL DATA TEST")
print("=" * 65)

history = get_historical_data(test_series_id)

print("Selected Series ID:", test_series_id)

print("Historical records:", len(history))

print("\nFirst five historical records:")
print(history.head().to_string(index=False))

print("\nLast five historical records:")
print(history.tail().to_string(index=False))


# =====================================================
# 4. NEXT MONTH FORECAST TEST
# =====================================================

print("\n" + "=" * 65)
print("NEXT MONTH FORECAST TEST")
print("=" * 65)

forecast = get_next_month_forecast(test_series_id)

print("Series ID:", forecast["series_id"])
print("Forecast Date:", forecast["forecast_date"])
print("Predicted Tourism Value:", forecast["predicted_value"])


# =====================================================
# 5. COMPLETE FORECAST DETAILS
# =====================================================

print("\n" + "=" * 65)
print("COMPLETE FORECAST DETAILS")
print("=" * 65)

details = get_series_forecast_details(test_series_id)

print("Last Historical Date:", details["last_historical_date"])

print("Forecast Date:", details["forecast"]["forecast_date"])

print(
    "Predicted Value:",
    details["forecast"]["predicted_value"]
)


# =====================================================
# 6. MODEL INFORMATION
# =====================================================

print("\n" + "=" * 65)
print("MODEL INFORMATION")
print("=" * 65)

model_info = get_forecasting_model_info(test_series_id)

for key, value in model_info.items():
    print(f"{key}: {value}")


# =====================================================
# 7. EVALUATION SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("FORECASTING EVALUATION SUMMARY")
print("=" * 65)

summary = get_forecasting_summary()

for metric, value in summary.items():
    print(f"{metric}: {value:.2f}")


# =====================================================
# 8. FINAL VALIDATION
# =====================================================

assert len(series) == 366

assert len(history) > 0

assert forecast["predicted_value"] >= 0

assert (
    details["forecast"]["forecast_date"]
    == details["last_historical_date"]
    + __import__("pandas").DateOffset(months=1)
)

assert model_info["number_of_features"] == 6

assert model_info["number_of_neighbours"] == 5

print("\n" + "=" * 65)
print("ALL FORECASTING ENGINE TESTS PASSED!")
print("=" * 65)
