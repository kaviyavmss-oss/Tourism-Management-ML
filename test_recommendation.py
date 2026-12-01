
# ================================================================
# TOURISM RECOMMENDATION SYSTEM - TESTING
# ================================================================

import pandas as pd

from recommendation_engine import (
    recommendation_model,
    get_recommendations,
    get_recommendation_summary
)


# ================================================================
# 1. TEST CONFIGURATION
# ================================================================

TEST_USER_ID = 70456

NUMBER_OF_RECOMMENDATIONS = 5


print("=" * 70)
print("TOURISM RECOMMENDATION SYSTEM - TEST")
print("=" * 70)


# ================================================================
# 2. MODEL SUMMARY
# ================================================================

print("\nMODEL SUMMARY")

summary = get_recommendation_summary()

print("Total users:", summary["total_users"])

print("Total attractions:", summary["total_attractions"])

print("Global average:", summary["global_average"])


# ================================================================
# 3. GENERATE RECOMMENDATIONS
# ================================================================

print("\nTEST USER ID:", TEST_USER_ID)

recommendations = get_recommendations(
    user_id=TEST_USER_ID,
    number_of_recommendations=NUMBER_OF_RECOMMENDATIONS
)


# ================================================================
# 4. DISPLAY RECOMMENDED ATTRACTIONS
# ================================================================

print("\nRECOMMENDED ATTRACTIONS")

if recommendations.empty:

    print("No recommendations available.")

else:

    display_columns = [
        "AttractionId",
        "Attraction",
        "Category",
        "City",
        "Region",
        "Country",
        "Recommendation_Score",
        "Average_Rating",
        "Rating_Count",
        "Similarity_Strength",
        "Recommendation_Type"
    ]

    print(
        recommendations[display_columns].to_string(
            index=False
        )
    )


# ================================================================
# 5. VALIDATION - PREVIOUSLY VISITED ATTRACTIONS
# ================================================================

print("\nVALIDATION")

user_item_matrix = recommendation_model[
    "user_item_matrix"
]

if TEST_USER_ID in user_item_matrix.index:

    user_ratings = user_item_matrix.loc[TEST_USER_ID]

    visited_ids = set(
        user_ratings[user_ratings > 0].index.astype(int)
    )

else:

    visited_ids = set()


recommended_ids = set(
    recommendations["AttractionId"].astype(int)
)

already_visited = visited_ids.intersection(
    recommended_ids
)

print("Previously visited attractions:", len(visited_ids))

print("Recommended attractions:", len(recommendations))

print("Already visited attractions recommended:", already_visited)

if len(already_visited) == 0:

    print("PASS: No previously visited attractions recommended.")

else:

    print("FAIL: Previously visited attractions were recommended.")


# ================================================================
# 6. LOCATION VALIDATION
# ================================================================

print("\nLOCATION VALIDATION")

# Correct column name: Country

if "Country" in recommendations.columns:

    missing_countries = recommendations["Country"].isna().sum()

    countries = recommendations["Country"].dropna().unique()

    print("Missing countries:", missing_countries)

    print("Countries:", countries)

    if missing_countries == 0:

        print("PASS: All recommended attractions have country information.")

    else:

        print("WARNING: Some recommended attractions have missing countries.")

else:

    print("FAIL: Country column not found.")


# ================================================================
# 7. RECOMMENDATION TYPE VALIDATION
# ================================================================

print("\nRECOMMENDATION TYPE VALIDATION")

if "Recommendation_Type" in recommendations.columns:

    print(
        recommendations["Recommendation_Type"].value_counts().to_string()
    )

    valid_types = [
        "Similarity-Based",
        "Popularity-Based"
    ]

    invalid_types = recommendations[
        ~recommendations["Recommendation_Type"].isin(valid_types)
    ]

    if invalid_types.empty:

        print("PASS: All recommendation types are valid.")

    else:

        print("FAIL: Invalid recommendation types found.")

else:

    print("FAIL: Recommendation_Type column not found.")


# ================================================================
# 8. FINAL VALIDATION
# ================================================================

print("\nFINAL VALIDATION")

if (
    not recommendations.empty
    and len(already_visited) == 0
    and "Country" in recommendations.columns
    and recommendations["Country"].notna().all()
    and "Recommendation_Type" in recommendations.columns
    and recommendations["Recommendation_Type"].isin(
        ["Similarity-Based", "Popularity-Based"]
    ).all()
):

    print("PASS: Recommendation system validation successful.")

else:

    print("WARNING: One or more validation checks need attention.")


# ================================================================
# 9. TEST COMPLETED
# ================================================================

print("\n" + "=" * 70)
print("TEST COMPLETED")
print("=" * 70)
