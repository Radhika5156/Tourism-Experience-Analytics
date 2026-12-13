
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_PATH = BASE_DIR / "reports"
MODEL_PATH = BASE_DIR / "models"

MODEL_PATH.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(REPORT_PATH / "tourism_master_dataset.csv")

print("=" * 60)
print("TOURISM EXPERIENCE ANALYTICS")
print("ATTRACTION RECOMMENDATION SYSTEM")
print("=" * 60)

# ==========================================
# 3. CREATE USER-ITEM MATRIX
# ==========================================

user_item_matrix = df.pivot_table(
    index="UserId",
    columns="AttractionId",
    values="Rating",
    aggfunc="mean"
)

print("\nUser-Item Matrix Shape:", user_item_matrix.shape)

# ==========================================
# 4. ITEM-BASED COLLABORATIVE FILTERING
# ==========================================

item_user_matrix = user_item_matrix.T.fillna(0)

similarity_matrix = cosine_similarity(item_user_matrix)

similarity_df = pd.DataFrame(
    similarity_matrix,
    index=item_user_matrix.index,
    columns=item_user_matrix.index
)

print("Attraction Similarity Matrix Created!")

# ==========================================
# 5. ATTRACTION DETAILS
# ==========================================

attraction_details = (
    df[["AttractionId", "Attraction", "AttractionType", "Country"]]
    .drop_duplicates(subset="AttractionId")
    .set_index("AttractionId")
)

# ==========================================
# 6. RECOMMENDATION FUNCTION
# ==========================================

def recommend_attractions(user_id, top_n=5):

    if user_id not in user_item_matrix.index:
        print("User not found in dataset.")
        return pd.DataFrame()

    user_ratings = user_item_matrix.loc[user_id]

    rated_attractions = user_ratings[
        user_ratings > 0
    ]

    if rated_attractions.empty:
        print("No previous ratings found for this user.")
        return pd.DataFrame()

    recommendations = {}

    for attraction_id, rating in rated_attractions.items():

        similar_attractions = similarity_df[attraction_id]

        for recommended_id, similarity in similar_attractions.items():

            if recommended_id in rated_attractions.index:
                continue

            if similarity <= 0:
                continue

            if recommended_id not in recommendations:
                recommendations[recommended_id] = [0, 0]

            recommendations[recommended_id][0] += similarity * rating
            recommendations[recommended_id][1] += similarity

    if not recommendations:
        print("No new recommendations available.")
        return pd.DataFrame()

    scores = {
        attraction_id: total_score / similarity_sum
        for attraction_id, (total_score, similarity_sum)
        in recommendations.items()
    }

    result = pd.DataFrame(
        scores.items(),
        columns=["AttractionId", "RecommendationScore"]
    )

    result = result.sort_values(
        "RecommendationScore",
        ascending=False
    ).head(top_n)

    result = result.merge(
        attraction_details.reset_index(),
        on="AttractionId",
        how="left"
    )

    return result[
        [
            "AttractionId",
            "Attraction",
            "AttractionType",
            "Country",
            "RecommendationScore"
        ]
    ]

# ==========================================
# 7. TEST RECOMMENDATION SYSTEM
# ==========================================

eligible_users = user_item_matrix[
    (user_item_matrix > 0).sum(axis=1) >= 2
]

sample_user_id = eligible_users.index[0]

print("\nSample User ID:", sample_user_id)

print("\nPreviously Visited Attractions:")

print(
    df[df["UserId"] == sample_user_id][
        ["Attraction", "Rating"]
    ].drop_duplicates().to_string(index=False)
)

print("\nRECOMMENDED ATTRACTIONS:")

recommendations = recommend_attractions(
    sample_user_id,
    top_n=5
)

print(recommendations.to_string(index=False))

# ==========================================
# 8. SAVE RECOMMENDATION MODEL
# ==========================================

recommendation_model = {
    "user_item_matrix": user_item_matrix,
    "similarity_matrix": similarity_df,
    "attraction_details": attraction_details
}

joblib.dump(
    recommendation_model,
    MODEL_PATH / "tourism_recommendation_model.pkl"
)

print("\nRecommendation model saved successfully!")

print("\n" + "=" * 60)
print("RECOMMENDATION SYSTEM COMPLETED!")
print("=" * 60)
