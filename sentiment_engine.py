
import joblib
from pathlib import Path


# =====================================================
# 1. MODEL PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "sentiment"
    / "Tourism_KNN_Sentiment_Model.pkl"
)


# =====================================================
# 2. LOAD TRAINED MODEL
# =====================================================

def load_sentiment_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Sentiment model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


# Load model once when this module is imported
sentiment_model = load_sentiment_model()


# =====================================================
# 3. PREDICT SENTIMENT
# =====================================================

def predict_sentiment(review):

    if not isinstance(review, str):

        raise ValueError(
            "Review must be a text string."
        )

    review = review.strip()

    if not review:

        raise ValueError(
            "Please enter a review before predicting."
        )

    # Predict sentiment
    prediction = sentiment_model.predict([review])[0]

    # Get prediction probability estimates
    probabilities = sentiment_model.predict_proba([review])[0]

    # Map class names to probabilities
    probability_details = {
        class_name: float(probability)
        for class_name, probability in zip(
            sentiment_model.classes_,
            probabilities
        )
    }

    # Return prediction results
    return {
        "sentiment": prediction,
        "probabilities": probability_details
    }


# =====================================================
# 4. GET MODEL INFORMATION
# =====================================================

def get_sentiment_model_info():

    return {
        "model_type": type(sentiment_model).__name__,
        "classes": list(sentiment_model.classes_),
        "pipeline_steps": [
            name for name, _ in sentiment_model.steps
        ]
    }
