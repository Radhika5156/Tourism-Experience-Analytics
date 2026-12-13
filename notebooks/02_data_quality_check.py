
import pandas as pd
import os

DATA_PATH = "dataset"

datasets = {
    "City": "City.xlsx",
    "Continent": "Continent.xlsx",
    "Country": "Country.xlsx",
    "Item": "Item.xlsx",
    "Mode": "Mode.xlsx",
    "Region": "Region.xlsx",
    "Transaction": "Transaction.xlsx",
    "Type": "Type.xlsx",
    "User": "User.xlsx"
}

print("=" * 60)
print("DATA QUALITY CHECK")
print("=" * 60)

for name, filename in datasets.items():

    df = pd.read_excel(os.path.join(DATA_PATH, filename))

    print("\nDataset:", name)
    print("Duplicate Rows:", df.duplicated().sum())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("-" * 60)

print("\nDATA QUALITY CHECK COMPLETED!")
