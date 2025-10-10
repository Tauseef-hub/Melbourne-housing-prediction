import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (18, 12)
plt.rcParams['font.size'] = 10

print("Loading data and training model...")

# Load data
df = pd.read_csv('data/melbourne_housing_features.csv')
X = df.drop('Price', axis=1)
y = df['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# Make predictions
y_pred = rf_model.predict(X_test)

print("Creating visualizations...")

# =============================================
# CREATE 4-PANEL VISUALIZATION
# =============================================
fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle('Melbourne Housing Price Prediction Model - Performance Analysis', 
             fontsize=18, fontweight='bold', y=0.995)

# =============================================
# PLOT 1: Feature Importance (Top 15)
# =============================================
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False).head(15)

colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(feature_importance)))

axes[0, 0].barh(range(len(feature_importance)), 
                feature_importance['Importance'], 
                color=colors)
axes[0, 0].set_yticks(range(len(feature_importance)))
axes[0, 0].set_yticklabels(feature_importance['Feature'], fontsize=9)
axes[0, 0].set_xlabel('Importance Score', fontsize=11, fontweight='bold')
axes[0, 0].set_title('Top 15 Features Driving House Prices', 
                     fontsize=13, fontweight='bold', pad=10)
axes[0, 0].invert_yaxis()
axes[0, 0].grid(axis='x', alpha=0.3)

# Add value labels
for i, (idx, row) in enumerate(feature_importance.iterrows()):
    axes[0, 0].text(row['Importance'] + 0.003, i, 
                    f"{row['Importance']:.3f}", 
                    va='center', fontsize=8)

# =============================================
# PLOT 2: Actual vs Predicted Prices
# =============================================
from sklearn.metrics import r2_score

r2 = r2_score(y_test, y_pred)

# Plot scatter
axes[0, 1].scatter(y_test/1000000, y_pred/1000000, 
                   alpha=0.5, s=20, color='steelblue', 
                   edgecolors='black', linewidth=0.5)

# Add perfect prediction line
min_val = min(y_test.min(), y_pred.min()) / 1000000
max_val = max(y_test.max(), y_pred.max()) / 1000000
axes[0, 1].plot([min_val, max_val], [min_val, max_val], 
                'r--', linewidth=2, label='Perfect Prediction')

axes[0, 1].set_xlabel('Actual Price ($ Millions)', fontsize=11, fontweight='bold')
axes[0, 1].set_ylabel('Predicted Price ($ Millions)', fontsize=11, fontweight='bold')
axes[0, 1].set_title(f'Actual vs Predicted Prices (R² = {r2:.3f})', 
                     fontsize=13, fontweight='bold', pad=10)
axes[0, 1].legend(loc='upper left', fontsize=10)
axes[0, 1].grid(alpha=0.3)

# Add annotation
axes[0, 1].text(0.05, 0.95, 
                f'Mean Absolute Error: ${np.mean(np.abs(y_test - y_pred)):,.0f}',
                transform=axes[0, 1].transAxes,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                fontsize=10, verticalalignment='top')

# =============================================
# PLOT 3: Residuals Plot
# =============================================
residuals = y_test - y_pred

axes[1, 0].scatter(y_pred/1000000, residuals/1000000, 
                   alpha=0.5, s=20, color='coral',
                   edgecolors='black', linewidth=0.5)
axes[1, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[1, 0].set_xlabel('Predicted Price ($ Millions)', fontsize=11, fontweight='bold')
axes[1, 0].set_ylabel('Residuals ($ Millions)', fontsize=11, fontweight='bold')
axes[1, 0].set_title('Residual Plot - Where Model Makes Errors', 
                     fontsize=13, fontweight='bold', pad=10)
axes[1, 0].grid(alpha=0.3)

# Add shaded region for acceptable error (±$300K)
axes[1, 0].axhspan(-0.3, 0.3, alpha=0.2, color='green', 
                   label='±$300K (Acceptable Range)')
axes[1, 0].legend(loc='upper left', fontsize=10)

# =============================================
# PLOT 4: Price Distribution Comparison
# =============================================
bins = np.linspace(0, 5000000, 50)

axes[1, 1].hist(y_test, bins=bins, alpha=0.6, label='Actual Prices', 
                color='steelblue', edgecolor='black')
axes[1, 1].hist(y_pred, bins=bins, alpha=0.6, label='Predicted Prices', 
                color='orange', edgecolor='black')

axes[1, 1].set_xlabel('Price ($)', fontsize=11, fontweight='bold')
axes[1, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
axes[1, 1].set_title('Distribution: Actual vs Predicted Prices', 
                     fontsize=13, fontweight='bold', pad=10)
axes[1, 1].legend(loc='upper right', fontsize=10)
axes[1, 1].grid(axis='y', alpha=0.3)

# Format x-axis to millions
axes[1, 1].xaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, p: f'${x/1000000:.1f}M')
)

# =============================================
# Save visualization
# =============================================
plt.tight_layout()
plt.savefig('visuals/model_performance.png', dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Visualization saved: visuals/model_performance.png")

# =============================================
# Additional: Create Feature Importance CSV
# =============================================
full_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

full_importance.to_csv('visuals/feature_importance.csv', index=False)
print("✓ Feature importance saved: visuals/feature_importance.csv")

print("\n" + "="*80)
print("✓ VISUALIZATIONS COMPLETE!")
print("="*80)
print("\nCheck your visuals/ folder for:")
print("  1. model_performance.png (4-panel dashboard)")
print("  2. feature_importance.csv (full feature rankings)")