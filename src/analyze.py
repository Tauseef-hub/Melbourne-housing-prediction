import pandas as pd

# Load data
df = pd.read_csv('data/Melbourne_housing_FULL.csv')

print("="*80)
print("MELBOURNE HOUSING DATA ANALYSIS")
print("="*80)

# Check the Price column (our target)
print("\n--- PRICE STATISTICS ---")
print(df['Price'].describe())
print(f"\nMissing prices: {df['Price'].isnull().sum()}")
print(f"Properties with prices: {df['Price'].notna().sum()}")

# Check all missing values
print("\n--- MISSING VALUES ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(1)
missing_df = pd.DataFrame({
    'Missing_Count': missing,
    'Percentage': missing_pct
})
print(missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False))

# Check data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# Sample of actual data
print("\n--- SAMPLE DATA (First 3 properties with all columns) ---")
print(df.head(3).T)  # Transposed so we can see all columns

print("\n" + "="*80)