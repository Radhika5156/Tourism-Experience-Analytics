
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = BASE_DIR / "reports"

CHART_PATH = REPORT_PATH / "charts"
CHART_PATH.mkdir(parents=True, exist_ok=True)

DATA_FILE = REPORT_PATH / "tourism_master_dataset.csv"

# ==========================================
# 2. LOAD MASTER DATASET
# ==========================================

df = pd.read_csv(DATA_FILE)

print("=" * 60)
print("TOURISM EXPERIENCE ANALYTICS")
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nDataset Shape:", df.shape)

print("\nFirst Five Rows:")
print(df.head())

print("\nStatistical Summary:")
print(df.describe(include="all").to_string())

# ==========================================
# 3. CLEAN COLUMN NAMES
# ==========================================

# Rename visiting mode columns for clarity
df = df.rename(columns={
    "VisitMode_x": "VisitModeId",
    "VisitMode_y": "VisitMode"
})

# ==========================================
# 4. TOURISM OVERVIEW
# ==========================================

print("\nTOURISM OVERVIEW")

print("Total Transactions:", df["TransactionId"].nunique())
print("Total Tourists:", df["UserId"].nunique())
print("Total Attractions:", df["AttractionId"].nunique())

print("Average Rating:", round(df["Rating"].mean(), 2))

# ==========================================
# 5. TOP 10 POPULAR ATTRACTIONS
# ==========================================

top_attractions = (
    df["Attraction"]
    .value_counts()
    .head(10)
)

print("\nTop 10 Popular Attractions:")
print(top_attractions)

plt.figure(figsize=(12, 6))
sns.barplot(
    x=top_attractions.values,
    y=top_attractions.index
)

plt.title("Top 10 Popular Tourist Attractions")
plt.xlabel("Number of Visits")
plt.ylabel("Attraction")
plt.tight_layout()

plt.savefig(CHART_PATH / "top_attractions.png")
plt.close()

# ==========================================
# 6. AVERAGE ATTRACTION RATINGS
# ==========================================

rating_analysis = (
    df.groupby("Attraction")["Rating"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Attractions by Average Rating:")
print(rating_analysis.round(2))

plt.figure(figsize=(12, 6))
sns.barplot(
    x=rating_analysis.values,
    y=rating_analysis.index
)

plt.title("Top 10 Attractions by Average Rating")
plt.xlabel("Average Rating")
plt.ylabel("Attraction")
plt.xlim(0, 5)
plt.tight_layout()

plt.savefig(CHART_PATH / "average_ratings.png")
plt.close()

# ==========================================
# 7. VISITING MODE ANALYSIS
# ==========================================

mode_analysis = df["VisitMode"].value_counts()

print("\nVisiting Mode Distribution:")
print(mode_analysis)

plt.figure(figsize=(8, 6))
plt.pie(
    mode_analysis.values,
    labels=mode_analysis.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Tourist Visiting Mode Distribution")
plt.tight_layout()

plt.savefig(CHART_PATH / "visiting_modes.png")
plt.close()

# ==========================================
# 8. COUNTRY-WISE TOURISM
# ==========================================

country_analysis = (
    df.groupby("Country")["TransactionId"]
    .count()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Countries by Tourism Transactions:")
print(country_analysis)

plt.figure(figsize=(12, 6))
sns.barplot(
    x=country_analysis.values,
    y=country_analysis.index
)

plt.title("Top 10 Countries by Tourism Transactions")
plt.xlabel("Number of Transactions")
plt.ylabel("Country")
plt.tight_layout()

plt.savefig(CHART_PATH / "country_analysis.png")
plt.close()

# ==========================================
# 9. CONTINENT-WISE TOURISM
# ==========================================

continent_analysis = df["Continent"].value_counts()

print("\nContinent-wise Tourism Distribution:")
print(continent_analysis)

plt.figure(figsize=(8, 6))
plt.pie(
    continent_analysis.values,
    labels=continent_analysis.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Continent-wise Tourism Distribution")
plt.tight_layout()

plt.savefig(CHART_PATH / "continent_analysis.png")
plt.close()

# ==========================================
# 10. YEAR-WISE TOURISM TREND
# ==========================================

year_analysis = (
    df.groupby("VisitYear")["TransactionId"]
    .count()
    .sort_index()
)

print("\nYear-wise Tourism Transactions:")
print(year_analysis)

plt.figure(figsize=(10, 5))
sns.lineplot(
    x=year_analysis.index,
    y=year_analysis.values,
    marker="o"
)

plt.title("Year-wise Tourism Trend")
plt.xlabel("Year")
plt.ylabel("Number of Transactions")
plt.tight_layout()

plt.savefig(CHART_PATH / "yearly_trend.png")
plt.close()

# ==========================================
# 11. MONTH-WISE TOURISM TREND
# ==========================================

month_analysis = (
    df.groupby("VisitMonth")["TransactionId"]
    .count()
    .reindex(range(1, 13), fill_value=0)
)

print("\nMonth-wise Tourism Transactions:")
print(month_analysis)

plt.figure(figsize=(10, 5))
sns.barplot(
    x=month_analysis.index,
    y=month_analysis.values
)

plt.title("Month-wise Tourism Trend")
plt.xlabel("Month")
plt.ylabel("Number of Transactions")
plt.xticks(range(12), [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
])
plt.tight_layout()

plt.savefig(CHART_PATH / "monthly_trend.png")
plt.close()

# ==========================================
# 12. ATTRACTION TYPE ANALYSIS
# ==========================================

type_analysis = (
    df["AttractionType"]
    .value_counts()
    .head(10)
)

print("\nAttraction Type Distribution:")
print(type_analysis)

plt.figure(figsize=(12, 6))
sns.barplot(
    x=type_analysis.values,
    y=type_analysis.index
)

plt.title("Top Attraction Categories")
plt.xlabel("Number of Transactions")
plt.ylabel("Attraction Type")
plt.tight_layout()

plt.savefig(CHART_PATH / "attraction_types.png")
plt.close()

# ==========================================
# 13. RATING DISTRIBUTION
# ==========================================

rating_counts = df["Rating"].value_counts().sort_index()

print("\nRating Distribution:")
print(rating_counts)

plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="Rating"
)

plt.title("Tourist Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Ratings")
plt.tight_layout()

plt.savefig(CHART_PATH / "rating_distribution.png")
plt.close()

# ==========================================
# 14. SAVE ANALYSIS RESULTS
# ==========================================

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY!")
print("Charts saved in:", CHART_PATH)
print("=" * 60)
