import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

# Load data
print("Loading data...")
df = pd.read_csv('data/Melbourne_housing_FULL.csv')
print(f"Starting with {len(df)} properties")

# Step 1: Remove properties without prices (can't use for training)
df_clean = df[df['Price'].notna()].copy()
print(f"\nAfter removing missing prices: {len(df_clean)} properties")

# Step 2: Keep only essential columns we'll use
# We're keeping columns that are mostly complete and useful for prediction
essential_cols = [
    'Suburb',          # Location
    'Rooms',           # Number of rooms
    'Type',            # h=house, t=townhouse, u=unit
    'Price',           # Our target variable
    'Method',          # Sale method
    'Distance',        # Distance to CBD
    'Postcode',        # Area code
    'Bedroom2',        # Bedrooms
    'Bathroom',        # Bathrooms
    'Car',             # Parking spaces
    'Landsize',        # Land size
    'BuildingArea',    # Building area
    'YearBuilt',       # Year built
    'Lattitude',       # GPS coordinates
    'Longtitude',      # GPS coordinates
    'Regionname',      # Region
    'Propertycount'    # Properties in suburb
]

df_clean = df_clean[essential_cols].copy()
print(f"\nKept {len(essential_cols)} essential columns")

# Step 3: Check remaining missing values
print("\n--- REMAINING MISSING VALUES ---")
missing = df_clean.isnull().sum()
missing_pct = (missing / len(df_clean) * 100).round(1)
for col in df_clean.columns:
    if missing[col] > 0:
        print(f"{col}: {missing[col]} ({missing_pct[col]}%)")

# Step 4: Basic data quality checks
print("\n--- DATA QUALITY CHECKS ---")
print(f"Price range: ${df_clean['Price'].min():,.0f} to ${df_clean['Price'].max():,.0f}")
print(f"Median price: ${df_clean['Price'].median():,.0f}")
print(f"Rooms range: {df_clean['Rooms'].min()} to {df_clean['Rooms'].max()}")
print(f"Unique suburbs: {df_clean['Suburb'].nunique()}")

# Step 5: Save cleaned data
df_clean.to_csv('data/melbourne_housing_clean.csv', index=False)
print(f"\n✓ Cleaned data saved: {len(df_clean)} properties")