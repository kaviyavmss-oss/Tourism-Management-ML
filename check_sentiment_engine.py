
from sentiment_engine import (
    predict_sentiment,
    get_sentiment_model_info
)


# =====================================================
# 1. MODEL INFORMATION
# =====================================================

print("=" * 60)
print("SENTIMENT ENGINE TEST")
print("=" * 60)

print("\nModel Information:")

print(get_sentiment_model_info())


# =====================================================
# 2. TEST REVIEWS
# =====================================================

reviews = [

    "The hotel was amazing and the staff were very friendly.",

    "The room was dirty and the service was terrible.",

    "The hotel was average and the experience was normal."

]


# =====================================================
# 3. PREDICTIONS
# =====================================================

for index, review in enumerate(reviews, start=1):

    result = predict_sentiment(review)

    print("\n" + "-" * 60)

    print(f"Review {index}:")
    print(review)

    print("\nPredicted Sentiment:")
    print(result["sentiment"])

    print("\nPrediction Scores:")

    for sentiment, probability in (
        result["probabilities"].items()
    ):

        print(
            f"{sentiment}: {probability * 100:.2f}%"
        )


# =====================================================
# 4. VALIDATE EMPTY INPUT
# =====================================================

print("\n" + "=" * 60)
print("EMPTY INPUT VALIDATION")
print("=" * 60)

try:

    predict_sentiment("   ")

except ValueError as error:

    print("PASS:", error)


# =====================================================
# 5. FINAL RESULT
# =====================================================

print("\n" + "=" * 60)
print("SENTIMENT ENGINE TEST COMPLETED")
print("=" * 60)
