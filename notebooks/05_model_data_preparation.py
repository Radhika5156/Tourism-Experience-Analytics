
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = BASE_DIR / "reports"

DATA_FILE = REPORT_PATH / "tourism_master_dataset.csv"

# ==========================================
# 2. LOAD MASTER DATASET
# ==========================================

df = pd.read_csv(DATA_FILE)

# Rename columns for clarity
df = df.rename(columns={
    "VisitMode_x": "VisitModeId",
    "VisitMode_y": "VisitMode"
})

print("=" * 60)
print("TOURISM EXPERIENCE ANALYTICS")
print("MACHINE LEARNING DATA PREPARATION")
print("=" * 60)

# ==========================================
# 3. DATASET INFORMATION
# ==========================================

print("\n1. DATASET INFORMATION")

print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())

# ==========================================
# 4. TARGET VARIABLE: RATING
# ==========================================

print("\n2. RATING DISTRIBUTION")

print(df["Rating"].value_counts().sort_index())

print("\nAverage Rating:", round(df["Rating"].mean(), 2))

# ==========================================
# 5. TARGET VARIABLE: VISITING MODE
# ==========================================

print("\n3. VISITING MODE DISTRIBUTION")

print(df["VisitMode"].value_counts())

print("\nNumber of Visiting Mode Classes:")
print(df["VisitMode"].nunique())

# ==========================================
# 6. MISSING VALUE CHECK
# ==========================================

print("\n4. MISSING VALUES")

print(df.isnull().sum())

# ==========================================
# 7. REGRESSION FEATURES
# ==========================================

regression_features = [
    "VisitYear",
    "VisitMonth",
    "VisitMode",
    "Attraction",
    "AttractionType",
    "Country",
    "Continent"
]

print("\n5. REGRESSION FEATURES")
print(regression_features)

print("Regression Target: Rating")

# ==========================================
# 8. CLASSIFICATION FEATURES
# ==========================================

classification_features = [
    "VisitYear",
    "VisitMonth",
    "Attraction",
    "AttractionType",
    "Country",
    "Continent"
]

print("\n6. CLASSIFICATION FEATURES")
print(classification_features)

print("Classification Target: VisitMode")

# ==========================================
# 9. CHECK TARGET VALUES
# ==========================================

print("\n7. TARGET VALUE VALIDATION")

print("Rating minimum:", df["Rating"].min())
print("Rating maximum:", df["Rating"].max())

print("\nVisiting Mode Classes:")
print(sorted(df["VisitMode"].dropna().unique()))

# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("MODEL DATA PREPARATION INSPECTION COMPLETED!")
print("=" * 60)
