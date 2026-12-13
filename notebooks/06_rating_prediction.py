
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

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

df = df.rename(columns={
    "VisitMode_x": "VisitModeId",
    "VisitMode_y": "VisitMode"
})

print("=" * 60)
print("TOURISM EXPERIENCE ANALYTICS")
print("RATING PREDICTION - REGRESSION")
print("=" * 60)

# ==========================================
# 3. SELECT FEATURES AND TARGET
# ==========================================

features = [
    "VisitYear",
    "VisitMonth",
    "VisitMode",
    "Attraction",
    "AttractionType",
    "Country",
    "Continent"
]

X = df[features]
y = df["Rating"]

print("\nFeatures:", features)
print("Target: Rating")
print("Dataset Shape:", X.shape)

# ==========================================
# 4. PREPROCESSING
# ==========================================

numeric_features = [
    "VisitYear",
    "VisitMonth"
]

categorical_features = [
    "VisitMode",
    "Attraction",
    "AttractionType",
    "Country",
    "Continent"
]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ==========================================
# 5. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# ==========================================
# 6. DEFINE MODELS
# ==========================================

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        random_state=42
    )
}

results = []
best_model = None
best_model_name = None
best_mae = float("inf")

# ==========================================
# 7. TRAIN AND EVALUATE
# ==========================================

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    # Ratings must remain between 1 and 5
    predictions = np.clip(predictions, 1, 5)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    r2 = r2_score(y_test, predictions)

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    if mae < best_mae:
        best_mae = mae
        best_model = pipeline
        best_model_name = name

# ==========================================
# 8. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

results_df.to_csv(
    REPORT_PATH / "regression_model_results.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# ==========================================
# 9. SAVE BEST MODEL
# ==========================================

joblib.dump(
    best_model,
    MODEL_PATH / "best_rating_model.pkl"
)

print("\nBest Model:", best_model_name)
print("Best Model MAE:", round(best_mae, 4))

print("\nModel saved successfully!")

print("\n" + "=" * 60)
print("RATING PREDICTION COMPLETED!")
print("=" * 60)
