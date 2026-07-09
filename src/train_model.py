import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

print("="*80)
print("MELBOURNE HOUSING PRICE PREDICTION MODEL")
print("="*80)

# =============================================
# STEP 1: Load the prepared data
# =============================================
print("\n--- LOADING DATA ---")
df = pd.read_csv('data/melbourne_housing_features.csv')
print(f"✓ Loaded {len(df)} properties with {len(df.columns)-1} features")

# Separate features (X) and target (y)
X = df.drop('Price', axis=1)
y = df['Price']

print(f"  Features shape: {X.shape}")
print(f"  Target shape: {y.shape}")

# =============================================
# STEP 2: Split into training and testing sets
# =============================================
print("\n--- SPLITTING DATA ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"✓ Training set: {len(X_train)} properties")
print(f"✓ Testing set: {len(X_test)} properties")
print(f"  Split: 80% train / 20% test")

# =============================================
# STEP 3: Train Linear Regression (Baseline)
# =============================================
print("\n--- TRAINING LINEAR REGRESSION (Baseline) ---")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
print("✓ Model trained")

# Make predictions
lr_train_pred = lr_model.predict(X_train)
lr_test_pred = lr_model.predict(X_test)

# Evaluate
lr_train_r2 = r2_score(y_train, lr_train_pred)
lr_test_r2 = r2_score(y_test, lr_test_pred)
lr_test_mae = mean_absolute_error(y_test, lr_test_pred)
lr_test_rmse = np.sqrt(mean_squared_error(y_test, lr_test_pred))

print("\nLinear Regression Performance:")
print(f"  Training R²:  {lr_train_r2:.4f}")
print(f"  Testing R²:   {lr_test_r2:.4f}")
print(f"  Test MAE:     ${lr_test_mae:,.0f}")
print(f"  Test RMSE:    ${lr_test_rmse:,.0f}")

# =============================================
# STEP 4: Train Random Forest
# =============================================
print("\n--- TRAINING RANDOM FOREST ---")
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)

rf_model.fit(X_train, y_train)
print("✓ Model trained with 100 trees")

# Make predictions
rf_train_pred = rf_model.predict(X_train)
rf_test_pred = rf_model.predict(X_test)

# Evaluate
rf_train_r2 = r2_score(y_train, rf_train_pred)
rf_test_r2 = r2_score(y_test, rf_test_pred)
rf_test_mae = mean_absolute_error(y_test, rf_test_pred)
rf_test_rmse = np.sqrt(mean_squared_error(y_test, rf_test_pred))

print("\nRandom Forest Performance:")
print(f"  Training R²:  {rf_train_r2:.4f}")
print(f"  Testing R²:   {rf_test_r2:.4f}")
print(f"  Test MAE:     ${rf_test_mae:,.0f}")
print(f"  Test RMSE:    ${rf_test_rmse:,.0f}")

# =============================================
# STEP 5: Compare Models
# =============================================
print("\n" + "="*80)
print("MODEL COMPARISON")
print("="*80)

comparison = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest'],
    'Test R²': [lr_test_r2, rf_test_r2],
    'Test MAE': [lr_test_mae, rf_test_mae],
    'Test RMSE': [lr_test_rmse, rf_test_rmse]
})

print("\n", comparison.to_string(index=False))

improvement = ((rf_test_r2 - lr_test_r2) / lr_test_r2) * 100
print(f"\n✓ Random Forest improved R² by {improvement:.1f}% over Linear Regression")

# =============================================
# STEP 6: Feature Importance (Random Forest)
# =============================================
print("\n--- TOP 10 MOST IMPORTANT FEATURES ---")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance.head(10).to_string(index=False))

# =============================================
# STEP 7: Sample Predictions
# =============================================
print("\n--- SAMPLE PREDICTIONS (First 5 test properties) ---")
sample_results = pd.DataFrame({
    'Actual Price': y_test.iloc[:5].values,
    'RF Predicted': rf_test_pred[:5],
    'Difference': y_test.iloc[:5].values - rf_test_pred[:5]
})

sample_results['Actual Price'] = sample_results['Actual Price'].apply(lambda x: f"${x:,.0f}")
sample_results['RF Predicted'] = sample_results['RF Predicted'].apply(lambda x: f"${x:,.0f}")
sample_results['Difference'] = sample_results['Difference'].apply(lambda x: f"${x:,.0f}")

print(sample_results.to_string(index=False))

print("\n" + "="*80)
print("✓ MODEL TRAINING COMPLETE!")
print("="*80)