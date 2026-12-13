
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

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
print("VISITING MODE CLASSIFICATION")
print("=" * 60)

# ==========================================
# 3. SELECT FEATURES AND TARGET
# ==========================================

features = [
    "VisitYear",
    "VisitMonth",
    "Attraction",
    "AttractionType",
    "Country",
    "Continent"
]

X = df[features]
y = df["VisitMode"]

print("\nFeatures:", features)
print("Target: VisitMode")

print("\nVisiting Mode Distribution:")
print(y.value_counts())

# ==========================================
# 4. PREPROCESSING
# ==========================================

numeric_features = [
    "VisitYear",
    "VisitMonth"
]

categorical_features = [
    "Attraction",
    "AttractionType",
    "Country",
    "Continent"
]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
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
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# ==========================================
# 6. DEFINE MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}

results = []

best_model = None
best_model_name = None
best_f1 = -1

# ==========================================
# 7. TRAIN AND EVALUATE MODELS
# ==========================================

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_model_name = name

# ==========================================
# 8. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "F1 Score",
    ascending=False
)

results_df.to_csv(
    REPORT_PATH / "classification_model_results.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# ==========================================
# 9. BEST MODEL EVALUATION
# ==========================================

best_predictions = best_model.predict(X_test)

print("\nBEST MODEL:", best_model_name)

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    best_predictions,
    zero_division=0
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(
    y_test,
    best_predictions,
    labels=best_model.classes_
))

# ==========================================
# 10. SAVE BEST MODEL
# ==========================================

joblib.dump(
    best_model,
    MODEL_PATH / "best_visiting_mode_model.pkl"
)

print("\nBest Model:", best_model_name)
print("Best Weighted F1 Score:", round(best_f1, 4))

print("Model saved successfully!")

print("\n" + "=" * 60)
print("VISITING MODE CLASSIFICATION COMPLETED!")
print("=" * 60)
