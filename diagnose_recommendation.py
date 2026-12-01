
from recommendation_engine import recommendation_model

import pandas as pd


print("=" * 70)
print("RECOMMENDATION SIMILARITY DIAGNOSTIC")
print("=" * 70)

user_id = 70456

# Get model components
user_matrix = recommendation_model["user_item_matrix"]
similarity = recommendation_model["item_similarity"]
stats = recommendation_model["attraction_stats"]
details = recommendation_model["attraction_details"]

# Find user's rated attractions
user_ratings = user_matrix.loc[user_id]

visited = user_ratings[user_ratings > 0]

print("\n1. USER RATING INFORMATION")

print("User ID:", user_id)
print("Number of rated attractions:", len(visited))
print("\nUser ratings:")
print(visited.to_string())

# Check similarity values for the visited attractions
print("\n2. SIMILARITY VALUES")

for visited_id in visited.index:

    visited_id = int(visited_id)

    print("\nPreviously visited Attraction ID:", visited_id)

    similarity_values = similarity.loc[:, visited_id]

    print(
        "Non-zero similarity values:",
        int((similarity_values > 0).sum())
    )

    print(
        "Maximum similarity:",
        similarity_values.max()
    )

    print(
        "Minimum similarity:",
        similarity_values.min()
    )

    print("\nTop 10 similar attractions:")

    print(
        similarity_values.sort_values(
            ascending=False
        ).head(10).to_string()
    )

# Check all candidate attractions
print("\n3. CANDIDATE ATTRACTION SIMILARITIES")

visited_ids = set(visited.index.astype(int))

candidates = [
    int(aid)
    for aid in details.index
    if int(aid) not in visited_ids
]

diagnostic_rows = []

for attraction_id in candidates:

    similarities = similarity.loc[
        attraction_id,
        list(visited_ids)
    ]

    diagnostic_rows.append({

        "AttractionId": attraction_id,

        "Attraction": details.loc[
            attraction_id, "Attraction"
        ],

        "Similarity": float(similarities.sum()),

        "Average_Rating": float(
            stats.loc[attraction_id, "average_rating"]
        ),

        "Popularity_Score": float(
            stats.loc[attraction_id, "popularity_score"]
        )

    })

diagnostic_df = pd.DataFrame(diagnostic_rows)

diagnostic_df = diagnostic_df.sort_values(
    "Similarity",
    ascending=False
)

print(diagnostic_df.to_string(index=False))

# Matrix integrity checks
print("\n4. MATRIX INTEGRITY")

print("Similarity matrix shape:", similarity.shape)

print("Similarity matrix data type:")
print(similarity.dtypes.value_counts())

print("Missing similarity values:", similarity.isna().sum().sum())

print(
    "Symmetry check:",
    bool(
        similarity.equals(similarity.T)
    )
)

print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETED")
print("=" * 70)
