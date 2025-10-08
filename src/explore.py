import pandas as pd

# Load the data
print("Loading Melbourne housing data...")
df = pd.read_csv('data/Melbourne_housing_FULL.csv')

# See what we have
print("\n--- BASIC INFO ---")
print(f"Number of properties: {len(df)}")
print(f"Number of columns: {len(df.columns)}")

print("\n--- COLUMN NAMES ---")
for i, col in enumerate(df.columns, 1):
    print(f"{i}. {col}")

print("\n--- FIRST 3 PROPERTIES ---")
print(df.head(3))

print("\n--- DONE! ---")