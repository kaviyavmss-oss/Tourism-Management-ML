
# ================================================================
# TOURISM RECOMMENDATION ENGINE
# ================================================================

import joblib
import pandas as pd
import numpy as np

from pathlib import Path


# ================================================================
# 1. MODEL FILE LOCATION
# ================================================================

PROJECT_FOLDER = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_FOLDER
    / "models"
    / "recommendation"
    / "Tourism_Recommendation_Model.pkl"
)


# ================================================================
# 2. LOAD RECOMMENDATION MODEL
# ================================================================

def load_recommendation_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Recommendation model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    required_keys = [
        "user_item_matrix",
        "item_similarity",
        "attraction_stats",
        "attraction_details",
        "global_average"
    ]

    for key in required_keys:
        if key not in model:
            raise KeyError(
                f"Required model component missing: {key}"
            )

    # ------------------------------------------------------------
    # Standardise attraction IDs
    # ------------------------------------------------------------

    user_item_matrix = model["user_item_matrix"].copy()

    item_similarity = model["item_similarity"].copy()

    attraction_stats = model["attraction_stats"].copy()

    attraction_details = model["attraction_details"].copy()

    # Convert user IDs to integers
    user_item_matrix.index = pd.to_numeric(
        user_item_matrix.index
    ).astype(int)

    # Convert attraction IDs to integers
    user_item_matrix.columns = pd.to_numeric(
        user_item_matrix.columns
    ).astype(int)

    item_similarity.index = pd.to_numeric(
        item_similarity.index
    ).astype(int)

    item_similarity.columns = pd.to_numeric(
        item_similarity.columns
    ).astype(int)

    attraction_stats.index = pd.to_numeric(
        attraction_stats.index
    ).astype(int)

    attraction_details.index = pd.to_numeric(
        attraction_details.index
    ).astype(int)

    # Remove any accidental duplicate IDs
    if not user_item_matrix.index.is_unique:
        raise ValueError("Duplicate user IDs found in the model.")

    if not item_similarity.index.is_unique:
        raise ValueError("Duplicate attraction IDs in similarity rows.")

    if not item_similarity.columns.is_unique:
        raise ValueError("Duplicate attraction IDs in similarity columns.")

    # Update model with standardised components
    model["user_item_matrix"] = user_item_matrix

    model["item_similarity"] = item_similarity

    model["attraction_stats"] = attraction_stats

    model["attraction_details"] = attraction_details

    # Check required attraction data
    if not item_similarity.index.equals(item_similarity.columns):
        raise ValueError(
            "Similarity matrix row and column IDs do not match."
        )

    if not attraction_stats.index.is_unique:
        raise ValueError("Duplicate attraction IDs in statistics.")

    if not attraction_details.index.is_unique:
        raise ValueError("Duplicate attraction IDs in details.")

    return model


# Load model once when this module is imported
recommendation_model = load_recommendation_model()


# ================================================================
# 3. GENERATE TOURISM RECOMMENDATIONS
# ================================================================

def get_recommendations(user_id, number_of_recommendations=5):

    # ------------------------------------------------------------
    # Step 1: Validate inputs
    # ------------------------------------------------------------

    try:
        user_id = int(user_id)
    except (ValueError, TypeError):
        raise ValueError("User ID must be a valid integer.")

    if not isinstance(number_of_recommendations, (int, np.integer)):
        raise ValueError(
            "Number of recommendations must be an integer."
        )

    if number_of_recommendations < 1:
        raise ValueError(
            "Number of recommendations must be at least 1."
        )

    # ------------------------------------------------------------
    # Step 2: Access model components
    # ------------------------------------------------------------

    user_item_matrix = recommendation_model[
        "user_item_matrix"
    ]

    item_similarity = recommendation_model[
        "item_similarity"
    ]

    attraction_stats = recommendation_model[
        "attraction_stats"
    ]

    attraction_details = recommendation_model[
        "attraction_details"
    ]

    # ------------------------------------------------------------
    # Step 3: Check whether user exists
    # ------------------------------------------------------------

    known_user = user_id in user_item_matrix.index

    if known_user:

        user_ratings = user_item_matrix.loc[user_id]

        # Get attractions rated by the user
        rated_items = user_ratings[user_ratings > 0]

        # Previously visited attractions
        visited_ids = set(
            rated_items.index.astype(int)
        )

    else:

        rated_items = pd.Series(dtype=float)

        visited_ids = set()

    # ------------------------------------------------------------
    # Step 4: Generate recommendations
    # ------------------------------------------------------------

    recommendation_list = []

    for attraction_id in attraction_details.index:

        attraction_id = int(attraction_id)

        # Skip already visited attractions
        if attraction_id in visited_ids:
            continue

        # --------------------------------------------------------
        # Step 5: Get attraction statistics
        # --------------------------------------------------------

        average_rating = float(
            attraction_stats.loc[
                attraction_id, "average_rating"
            ]
        )

        rating_count = int(
            attraction_stats.loc[
                attraction_id, "rating_count"
            ]
        )

        popularity_score = float(
            attraction_stats.loc[
                attraction_id, "popularity_score"
            ]
        )

        # --------------------------------------------------------
        # Step 6: Calculate similarity-based score
        # --------------------------------------------------------

        similarity_strength = 0.0

        if known_user and len(rated_items) > 0:

            similarities = item_similarity.loc[
                attraction_id,
                rated_items.index.astype(int)
            ].clip(lower=0)

            ratings = rated_items.values.astype(float)

            similarity_strength = float(
                similarities.sum()
            )

            if similarity_strength > 0:

                # Normalised similarity-weighted rating
                score = float(
                    (similarities.values * ratings).sum()
                    / similarity_strength
                )

            else:

                # Fallback to popularity score
                score = popularity_score

        else:

            # New or unknown user
            score = popularity_score

        # --------------------------------------------------------
        # Step 7: Identify recommendation method
        # --------------------------------------------------------

        recommendation_type = (
            "Similarity-Based"
            if similarity_strength > 0
            else "Popularity-Based"
        )

        # --------------------------------------------------------
        # Step 8: Get corrected attraction details
        # --------------------------------------------------------

        details = attraction_details.loc[attraction_id]

        # --------------------------------------------------------
        # Step 9: Store recommendation
        # --------------------------------------------------------

        recommendation_list.append({

            "AttractionId": attraction_id,

            "Attraction": details["Attraction"],

            "Category": details["AttractionCategory"],

            "City": details["AttractionCityName"],

            "Region": details["AttractionRegion"],

            "Country": details["AttractionCountry"],

            "Recommendation_Score": score,

            "Average_Rating": average_rating,

            "Rating_Count": rating_count,

            "Similarity_Strength": similarity_strength,

            "Recommendation_Type": recommendation_type

        })

    # ------------------------------------------------------------
    # Step 10: Create recommendation DataFrame
    # ------------------------------------------------------------

    recommendations_df = pd.DataFrame(
        recommendation_list
    )

    if recommendations_df.empty:
        return recommendations_df

    # ------------------------------------------------------------
    # Step 11: Sort recommendations
    # ------------------------------------------------------------

    recommendations_df = recommendations_df.sort_values(

        by=[
            "Recommendation_Score",
            "Similarity_Strength",
            "Average_Rating"
        ],

        ascending=[
            False,
            False,
            False
        ]

    )

    # ------------------------------------------------------------
    # Step 12: Return top recommendations
    # ------------------------------------------------------------

    return recommendations_df.head(
        number_of_recommendations
    ).reset_index(drop=True)


# ================================================================
# 4. GET AVAILABLE USER IDS
# ================================================================

def get_available_user_ids():

    user_item_matrix = recommendation_model[
        "user_item_matrix"
    ]

    return user_item_matrix.index.tolist()


# ================================================================
# 5. GET RECOMMENDATION MODEL SUMMARY
# ================================================================

def get_recommendation_summary():

    user_item_matrix = recommendation_model[
        "user_item_matrix"
    ]

    attraction_details = recommendation_model[
        "attraction_details"
    ]

    global_average = recommendation_model[
        "global_average"
    ]

    summary = {

        "total_users": int(
            user_item_matrix.shape[0]
        ),

        "total_attractions": int(
            attraction_details.shape[0]
        ),

        "global_average": float(
            global_average
        )

    }

    return summary


# ================================================================
# 6. END OF RECOMMENDATION ENGINE
# ================================================================
