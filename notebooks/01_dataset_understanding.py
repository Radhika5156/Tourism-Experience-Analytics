
import pandas as pd
import os

print("=" * 50)
print("TOURISM EXPERIENCE ANALYTICS")
print("DATASET UNDERSTANDING")
print("=" * 50)

# Dataset folder location
DATA_PATH = "dataset"

# Load all nine Excel files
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

# Read and display dataset information
for name, filename in datasets.items():

    file_path = os.path.join(DATA_PATH, filename)

    df = pd.read_excel(file_path)

    print("\nDataset Name:", name)
    print("Number of Rows:", df.shape[0])
    print("Number of Columns:", df.shape[1])

    print("Column Names:")
    print(list(df.columns))

    print("Missing Values:", df.isnull().sum().sum())

    print("-" * 50)

print("\nSUCCESS: All nine datasets loaded!")
