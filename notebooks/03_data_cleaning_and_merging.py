
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset"
REPORT_PATH = BASE_DIR / "reports"

REPORT_PATH.mkdir(exist_ok=True)

print("=" * 60)
print("TOURISM EXPERIENCE ANALYTICS")
print("DATA CLEANING AND DATASET MERGING")
print("=" * 60)

# ==========================================
# 2. LOAD DATASETS
# ==========================================

city = pd.read_excel(DATA_PATH / "City.xlsx")
continent = pd.read_excel(DATA_PATH / "Continent.xlsx")
country = pd.read_excel(DATA_PATH / "Country.xlsx")
item = pd.read_excel(DATA_PATH / "Item.xlsx")
mode = pd.read_excel(DATA_PATH / "Mode.xlsx")
region = pd.read_excel(DATA_PATH / "Region.xlsx")
transaction = pd.read_excel(DATA_PATH / "Transaction.xlsx")
type_df = pd.read_excel(DATA_PATH / "Type.xlsx")
user = pd.read_excel(DATA_PATH / "User.xlsx")

print("\nAll nine datasets loaded successfully.")

# ==========================================
# 3. CLEAN MISSING VALUES
# ==========================================

city["CityName"] = city["CityName"].fillna("Unknown City")

print("Missing city names handled.")

# ==========================================
# 4. RENAME CONTINENT COLUMNS
# ==========================================

continent = continent.rename(columns={
    "ContenentId": "ContinentId",
    "Contenent": "Continent"
})

user = user.rename(columns={
    "ContenentId": "ContinentId"
})

# ==========================================
# 5. PREPARE LOOKUP TABLES
# ==========================================

city_lookup = city[
    ["CityId", "CityName"]
].drop_duplicates("CityId")

# IMPORTANT:
# Do not include RegionId here.
# User already contains RegionId.

country_lookup = country[
    ["CountryId", "Country"]
].drop_duplicates("CountryId")

region_lookup = region[
    ["RegionId", "Region"]
].drop_duplicates("RegionId")

continent_lookup = continent[
    ["ContinentId", "Continent"]
].drop_duplicates("ContinentId")

item_lookup = item[
    [
        "AttractionId",
        "AttractionCityId",
        "AttractionTypeId",
        "Attraction",
        "AttractionAddress"
    ]
].drop_duplicates("AttractionId")

type_lookup = type_df[
    ["AttractionTypeId", "AttractionType"]
].drop_duplicates("AttractionTypeId")

mode_lookup = mode[
    ["VisitModeId", "VisitMode"]
].drop_duplicates("VisitModeId")

# ==========================================
# 6. MERGE TRANSACTION WITH USER
# ==========================================

master = transaction.merge(
    user,
    on="UserId",
    how="left",
    validate="many_to_one"
)

print("\nTransactions merged with users.")

# ==========================================
# 7. MERGE CITY
# ==========================================

master = master.merge(
    city_lookup,
    on="CityId",
    how="left",
    validate="many_to_one"
)

print("City information merged.")

# ==========================================
# 8. MERGE COUNTRY
# ==========================================

master = master.merge(
    country_lookup,
    on="CountryId",
    how="left",
    validate="many_to_one"
)

print("Country information merged.")

# ==========================================
# 9. MERGE REGION
# ==========================================

master = master.merge(
    region_lookup,
    on="RegionId",
    how="left",
    validate="many_to_one"
)

print("Region information merged.")

# ==========================================
# 10. MERGE CONTINENT
# ==========================================

master = master.merge(
    continent_lookup,
    on="ContinentId",
    how="left",
    validate="many_to_one"
)

print("Continent information merged.")

# ==========================================
# 11. MERGE ATTRACTION
# ==========================================

master = master.merge(
    item_lookup,
    on="AttractionId",
    how="left",
    validate="many_to_one"
)

print("Attraction information merged.")

# ==========================================
# 12. MERGE ATTRACTION TYPE
# ==========================================

master = master.merge(
    type_lookup,
    on="AttractionTypeId",
    how="left",
    validate="many_to_one"
)

print("Attraction type information merged.")

# ==========================================
# 13. MERGE VISITING MODE
# ==========================================

master = master.merge(
    mode_lookup,
    left_on="VisitMode",
    right_on="VisitModeId",
    how="left",
    validate="many_to_one"
)

master = master.drop(columns=["VisitModeId"])

print("Visiting mode information merged.")

# ==========================================
# 14. FINAL CLEANING
# ==========================================

master["CityName"] = master["CityName"].fillna("Unknown City")

# ==========================================
# 15. DISPLAY SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("MASTER DATASET SUMMARY")
print("=" * 60)

print("Original transaction rows:", len(transaction))
print("Rows after merging:", len(master))
print("Total columns:", len(master.columns))

print("\nMaster dataset columns:")
print(list(master.columns))

print("\nMissing values:")
print(master.isnull().sum())

print("\nDuplicate rows:", master.duplicated().sum())

# ==========================================
# 16. SAVE MASTER DATASET
# ==========================================

output_file = REPORT_PATH / "tourism_master_dataset.csv"

master.to_csv(output_file, index=False)

print("\nMaster dataset saved successfully!")
print("File location:", output_file)

print("\nDATA CLEANING AND MERGING COMPLETED!")
