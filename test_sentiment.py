
import joblib
import pandas as pd
from pathlib import Path

# =====================================================
# 1. FILE PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "sentiment"
    / "Tourism_KNN_Sentiment_Model.pkl"
)

DATA_PATH = (
    BASE_DIR
    / "datasets"
    / "sentiment"
    / "TripAdvisor_Sentiment_Preprocessed.csv"
)


# =====================================================
# 2. LOAD MODEL AND DATASET
# =====================================================

print("=" * 60)
print("TOURISM SENTIMENT PREDICTION TEST")
print("=" * 60)

model = joblib.load(MODEL_PATH)

df = pd.read_csv(DATA_PATH)

print("\nModel loaded successfully!")
print("Dataset loaded successfully!")

print("\nModel classes:")
print(model.classes_)


# =====================================================
# 3. TEST SAMPLE REVIEWS
# =====================================================

test_reviews = [

    "The hotel was amazing. The staff were friendly "
    "and the rooms were very clean.",

    "Terrible experience. The room was dirty "
    "and the service was very poor.",

    "The hotel was average. The room was okay "
    "and the location was normal."

]

print("\n" + "=" * 60)
print("SAMPLE SENTIMENT PREDICTIONS")
print("=" * 60)

predictions = model.predict(test_reviews)

probabilities = model.predict_proba(test_reviews)

for index, review in enumerate(test_reviews):

    print(f"\nReview {index + 1}:")
    print(review)

    print("\nPredicted Sentiment:")
    print(predictions[index])

    print("\nPrediction Probabilities:")

    for class_name, probability in zip(
        model.classes_,
        probabilities[index]
    ):

        print(
            f"{class_name}: {probability * 100:.2f}%"
        )

    print("-" * 60)


# =====================================================
# 4. TEST REAL DATASET REVIEWS
# =====================================================

print("\n" + "=" * 60)
print("REAL DATASET PREDICTION TEST")
print("=" * 60)

sample_data = df.head(10).copy()

sample_reviews = sample_data["Review"].astype(str).tolist()

sample_predictions = model.predict(sample_reviews)

sample_data["Predicted_Sentiment"] = sample_predictions

print(
    sample_data[
        ["Review", "Sentiment", "Predicted_Sentiment"]
    ].to_string(index=False)
)


# =====================================================
# 5. CHECK PREDICTION FUNCTIONALITY
# =====================================================

print("\n" + "=" * 60)
print("PREDICTION VALIDATION")
print("=" * 60)

assert len(predictions) == len(test_reviews)

assert all(
    prediction in model.classes_
    for prediction in predictions
)

assert probabilities.shape == (
    len(test_reviews),
    len(model.classes_)
)

print("PASS: All sample reviews received predictions.")

print("PASS: All predicted classes are valid.")

print("PASS: Prediction probabilities are available.")

print("\nSENTIMENT MODEL TEST COMPLETED SUCCESSFULLY!")
