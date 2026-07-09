import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import numpy as np

# Load cleaned data
print("Loading cleaned data...")
df = pd.read_csv('data/melbourne_housing_clean.csv')
print(f"Starting with {len(df)} properties")

# =============================================
# STEP 1: Fill Missing Values Strategically
# =============================================
print("\n--- HANDLING MISSING VALUES ---")

# For Bedroom2, Bathroom, Car: Fill with median (most properties have similar counts)
df['Bedroom2'] = df['Bedroom2'].fillna(df['Bedroom2'].median())
df['Bathroom'] = df['Bathroom'].fillna(df['Bathroom'].median())
df['Car'] = df['Car'].fillna(df['Car'].median())
print("✓ Filled Bedroom2, Bathroom, Car with median values")

# For Landsize & BuildingArea: Fill with 0 (units/apartments often don't have land)
# We'll create a flag to track this was missing (important info!)
df['Landsize_missing'] = df['Landsize'].isnull().astype(int)
df['BuildingArea_missing'] = df['BuildingArea'].isnull().astype(int)
df['Landsize'] = df['Landsize'].fillna(0)
df['BuildingArea'] = df['BuildingArea'].fillna(0)
print("✓ Filled Landsize & BuildingArea with 0 (flagged missing values)")

# For YearBuilt: Fill with median year
df['YearBuilt'] = df['YearBuilt'].fillna(df['YearBuilt'].median())
print("✓ Filled YearBuilt with median year")

# Drop rows still missing critical location data
df.dropna(subset=['Distance', 'Lattitude', 'Longtitude'], inplace=True)
print(f"✓ Dropped properties missing location data. Remaining: {len(df)}")

# =============================================
# STEP 2: Create New Features (Feature Engineering)
# =============================================
print("\n--- CREATING NEW FEATURES ---")

# Feature 1: Property Age
current_year = 2016  # Dataset is from 2016
df['Property_Age'] = current_year - df['YearBuilt']
print("✓ Created Property_Age")

# Feature 2: Rooms to Bathrooms Ratio
df['Rooms_per_Bathroom'] = df['Rooms'] / (df['Bathroom'] + 0.1)  # +0.1 to avoid division by zero
print("✓ Created Rooms_per_Bathroom ratio")

# Feature 3: Has Parking (binary feature)
df['Has_Parking'] = (df['Car'] > 0).astype(int)
print("✓ Created Has_Parking flag")

# Feature 4: Price per Square Meter (we'll calculate this AFTER for comparison, not before)
# Feature 5: Distance Category (close/medium/far from CBD)
df['Distance_Category'] = pd.cut(df['Distance'], 
                                  bins=[0, 5, 15, 50], 
                                  labels=['Close', 'Medium', 'Far'])
print("✓ Created Distance_Category")

# Feature 6: Total Rooms (combining rooms + bedrooms)
df['Total_Rooms'] = df['Rooms'] + df['Bedroom2']
print("✓ Created Total_Rooms")

# =============================================
# STEP 3: Encode Categorical Variables
# =============================================
print("\n--- ENCODING CATEGORICAL VARIABLES ---")

# Property Type: h=house, t=townhouse, u=unit
df['Type_house'] = (df['Type'] == 'h').astype(int)
df['Type_townhouse'] = (df['Type'] == 't').astype(int)
df['Type_unit'] = (df['Type'] == 'u').astype(int)
print("✓ One-hot encoded Property Type")

# Distance Category
df = pd.get_dummies(df, columns=['Distance_Category'], prefix='Dist')
print("✓ One-hot encoded Distance_Category")

# =============================================
# STEP 4: Select Final Features for Model
# =============================================
print("\n--- SELECTING MODEL FEATURES ---")

# Features we'll use for prediction
feature_columns = [
    # Original numeric features
    'Rooms', 'Distance', 'Postcode', 'Bedroom2', 'Bathroom', 'Car',
    'Landsize', 'BuildingArea', 'YearBuilt', 'Propertycount',
    
    # Missing value flags
    'Landsize_missing', 'BuildingArea_missing',
    
    # Engineered features
    'Property_Age', 'Rooms_per_Bathroom', 'Has_Parking', 'Total_Rooms',
    
    # Encoded categorical features
    'Type_house', 'Type_townhouse', 'Type_unit',
]

# Add distance category dummies (they'll have dynamic names)
distance_dummies = [col for col in df.columns if col.startswith('Dist_')]
feature_columns.extend(distance_dummies)

# Our target variable
target = 'Price'

# Create final dataset
X = df[feature_columns].copy()
y = df[target].copy()

print(f"\n✓ Final dataset ready:")
print(f"  Features (X): {X.shape[0]} properties × {X.shape[1]} features")
print(f"  Target (y): {y.shape[0]} prices")
print(f"\nFeature list: {feature_columns}")

# =============================================
# STEP 5: Save Prepared Data
# =============================================
final_df = X.copy()
final_df['Price'] = y 

final_df.to_csv('data/melbourne_housing_features.csv', index=False)
print(f"\n✓ Saved prepared data with {len(feature_columns)} features!")