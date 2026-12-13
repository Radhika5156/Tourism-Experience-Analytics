
import pandas as pd
import sqlite3

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_PATH = BASE_DIR / "reports"

CSV_PATH = REPORT_PATH / "tourism_master_dataset.csv"
DB_PATH = REPORT_PATH / "tourism_analytics.db"

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(CSV_PATH)

df = df.rename(columns={
    "VisitMode_x": "VisitModeId",
    "VisitMode_y": "VisitMode"
})

print("=" * 60)
print("TOURISM EXPERIENCE ANALYTICS")
print("SQL DATABASE ANALYSIS")
print("=" * 60)

# ==========================================
# 3. CREATE SQLITE DATABASE
# ==========================================

connection = sqlite3.connect(DB_PATH)

df.to_sql(
    "tourism",
    connection,
    if_exists="replace",
    index=False
)

print("\nSQLite database created successfully!")
print("Total records inserted:", len(df))

# ==========================================
# 4. SQL QUERY 1: TOTAL TRANSACTIONS
# ==========================================

query1 = """
SELECT COUNT(*) AS Total_Transactions
FROM tourism;
"""

result1 = pd.read_sql_query(query1, connection)

print("\n1. TOTAL TRANSACTIONS")
print(result1.to_string(index=False))

# ==========================================
# 5. SQL QUERY 2: TOP 10 ATTRACTIONS
# ==========================================

query2 = """
SELECT
    Attraction,
    COUNT(*) AS Total_Visits
FROM tourism
GROUP BY Attraction
ORDER BY Total_Visits DESC
LIMIT 10;
"""

result2 = pd.read_sql_query(query2, connection)

print("\n2. TOP 10 POPULAR ATTRACTIONS")
print(result2.to_string(index=False))

# ==========================================
# 6. SQL QUERY 3: COUNTRY-WISE TOURISTS
# ==========================================

query3 = """
SELECT
    Country,
    COUNT(DISTINCT UserId) AS Total_Tourists
FROM tourism
GROUP BY Country
ORDER BY Total_Tourists DESC
LIMIT 10;
"""

result3 = pd.read_sql_query(query3, connection)

print("\n3. TOP 10 COUNTRIES")
print(result3.to_string(index=False))

# ==========================================
# 7. SQL QUERY 4: AVERAGE RATING
# ==========================================

query4 = """
SELECT
    Attraction,
    ROUND(AVG(Rating), 2) AS Average_Rating
FROM tourism
GROUP BY Attraction
ORDER BY Average_Rating DESC
LIMIT 10;
"""

result4 = pd.read_sql_query(query4, connection)

print("\n4. TOP 10 HIGHEST-RATED ATTRACTIONS")
print(result4.to_string(index=False))

# ==========================================
# 8. SQL QUERY 5: VISITING MODE ANALYSIS
# ==========================================

query5 = """
SELECT
    VisitMode,
    COUNT(*) AS Total_Transactions
FROM tourism
GROUP BY VisitMode
ORDER BY Total_Transactions DESC;
"""

result5 = pd.read_sql_query(query5, connection)

print("\n5. VISITING MODE ANALYSIS")
print(result5.to_string(index=False))

# ==========================================
# 9. CLOSE DATABASE
# ==========================================

connection.close()

print("\nDatabase connection closed.")
print("Database saved at:", DB_PATH)

print("\n" + "=" * 60)
print("SQL DATABASE ANALYSIS COMPLETED!")
print("=" * 60)
