
from pathlib import Path
from functools import lru_cache
import re

import joblib
import pandas as pd


# =========================================================
# 1. PATH CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "chatbot" /
    "KNN_Travel_Chatbot_Model.pkl"
)

DATASET_PATH = (
    BASE_DIR / "datasets" / "chatbot" /
    "Travel_Chatbot_Preprocessed.csv"
)


# =========================================================
# 2. LOAD TRAINED MODEL
# =========================================================

@lru_cache(maxsize=1)
def load_chatbot_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Chatbot model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# =========================================================
# 3. LOAD CHATBOT DATASET
# =========================================================

@lru_cache(maxsize=1)
def load_chatbot_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Chatbot dataset not found: {DATASET_PATH}"
        )

    data = pd.read_csv(DATASET_PATH)

    required_columns = [
        "instruction",
        "intent",
        "category",
        "response"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    return data


# =========================================================
# 4. GET CHATBOT DATASET OVERVIEW
# =========================================================

def get_chatbot_overview():

    data = load_chatbot_dataset()

    return {
        "total_records": int(len(data)),
        "total_intents": int(data["intent"].nunique()),
        "total_categories": int(data["category"].nunique()),
        "missing_values": int(data.isnull().sum().sum())
    }


# =========================================================
# 5. GET MODEL INFORMATION
# =========================================================

def get_chatbot_model_info():

    model = load_chatbot_model()

    if not hasattr(model, "named_steps"):
        raise ValueError(
            "The saved chatbot model is not a Pipeline."
        )

    tfidf = model.named_steps["tfidf"]
    knn = model.named_steps["knn"]

    return {
        "model_type": type(knn).__name__,
        "vectorizer_type": type(tfidf).__name__,
        "number_of_features": int(len(tfidf.get_feature_names_out())),
        "max_features": tfidf.max_features,
        "ngram_range": tfidf.ngram_range,
        "number_of_neighbours": int(knn.n_neighbors),
        "distance_metric": knn.metric,
        "total_intents": int(len(model.classes_)),
        "pipeline_steps": [
            name for name, _ in model.steps
        ]
    }


# =========================================================
# 6. GET AVAILABLE INTENTS
# =========================================================

def get_available_intents():

    model = load_chatbot_model()

    return model.classes_.tolist()


# =========================================================
# 7. REPLACE DATASET TEMPLATE PLACEHOLDERS
# =========================================================

def format_chatbot_response(response):

    replacements = {
        "WEBSITE_URL": "the airline's official website",
        "APP_NAME": "airline",
        "BOOKINGS_OPTION": "My Bookings"
    }

    def replace_placeholder(match):

        placeholder = match.group(1)

        if placeholder in replacements:
            return replacements[placeholder]

        return placeholder.lower().replace("_", " ")

    response = re.sub(
        r"\{\{([A-Z0-9_]+)\}\}",
        replace_placeholder,
        str(response)
    )

    # Remove accidental adjacent duplicate words
    response = re.sub(
        r"\b(\w+)(\s+\1\b)+",
        r"\1",
        response,
        flags=re.IGNORECASE
    )

    return response

# =========================================================
# 8. PREDICT TRAVEL INTENT AND GENERATE RESPONSE
# =========================================================

def predict_chatbot_response(message):

    if not isinstance(message, str):
        raise TypeError(
            "Chatbot message must be a string."
        )

    message = message.strip()

    if not message:
        raise ValueError(
            "Please enter a travel-related message."
        )

    model = load_chatbot_model()
    data = load_chatbot_dataset()

    # Predict the user's intent
    predicted_intent = str(
        model.predict([message])[0]
    )

    # Get predicted intent probabilities
    probability_values = model.predict_proba([message])[0]

    classes = model.classes_.tolist()

    probabilities = {
        str(intent): float(probability)
        for intent, probability
        in zip(classes, probability_values)
    }

    # Sort the probabilities in descending order
    sorted_probabilities = sorted(
        probabilities.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # Get the top three predicted intents
    top_intents = [
        {
            "intent": intent,
            "probability": probability
        }
        for intent, probability
        in sorted_probabilities[:3]
    ]

    # Retrieve the response associated with the predicted intent
    matching_records = data[
        data["intent"].astype(str) == predicted_intent
    ]

    if matching_records.empty:
        raise ValueError(
            f"No response found for intent: {predicted_intent}"
        )

    category = str(
        matching_records.iloc[0]["category"]
    )

    response = str(
        matching_records.iloc[0]["response"]
    )

    response = format_chatbot_response(response)

    return {
        "message": message,
        "intent": predicted_intent,
        "category": category,
        "response": response,
        "probability": probabilities[predicted_intent],
        "top_intents": top_intents
    }


# =========================================================
# 9. CHATBOT ENGINE TEST
# =========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("TRAVEL CHATBOT ENGINE TEST")
    print("=" * 60)

    print("\nDataset Overview:")
    print(get_chatbot_overview())

    print("\nModel Information:")
    print(get_chatbot_model_info())

    test_messages = [
        "I want to book a flight.",
        "Can you help me cancel my flight?",
        "What is my baggage allowance?",
        "I want to check my flight status.",
        "I need to speak to a human agent."
    ]

    for message in test_messages:

        print("\n" + "-" * 60)
        print("User:", message)

        result = predict_chatbot_response(message)

        print("Predicted Intent:", result["intent"])
        print("Category:", result["category"])

        print(
            "Prediction Probability:",
            f"{result['probability'] * 100:.2f}%"
        )

        print("\nChatbot Response:")
        print(result["response"])

    print("\n" + "=" * 60)
    print("CHATBOT ENGINE TEST COMPLETED")
    print("=" * 60)
