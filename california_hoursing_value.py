import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.ion()

# ============================================================
# STEP 1: LOAD DATA
# ============================================================

path = r'E:\1.py_project\assginment\housing.csv'
data = pd.read_csv(path)

print("=== First 5 Rows ===")
print(data.head())

print("\n=== Dataset Shape ===")
print(f"Rows: {data.shape[0]}, Columns: {data.shape[1]}")

print("\n=== Dataset Info ===")
print(data.info())

print("\n=== Statistical Summary ===")
print(data.describe())

# ============================================================
# STEP 2: DATA CLEANING
# ============================================================

# Check missing values
print("\n=== Missing Values ===")
print(data.isnull().sum())

# Fill missing values in total_bedrooms with median
data['total_bedrooms'] = data['total_bedrooms'].fillna(data['total_bedrooms'].median())

print("\n=== Missing Values After Cleaning ===")
print(data.isnull().sum())

# Check duplicate rows
print(f"\n=== Duplicate Rows: {data.duplicated().sum()} ===")

# Remove capped house values (data quality issue)
print(f"\n=== Capped values (500001): {(data['median_house_value'] == 500001).sum()} rows ===")
data = data[data['median_house_value'] < 500001]
print(f"Dataset size after removal: {data.shape}")

# ============================================================
# STEP 3: DATA EXPLORATION
# ============================================================

# Correlation heatmap to justify feature selection
plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()

# median_income vs median_house_value scatter plot
plt.figure(figsize=(8, 5))
plt.scatter(data['median_income'], data['median_house_value'], alpha=0.1, color='steelblue', label='Data')

m, b = np.polyfit(data['median_income'], data['median_house_value'], 1)
x_line = np.linspace(data['median_income'].min(), data['median_income'].max(), 100)
plt.plot(x_line, m * x_line + b, color='red', linewidth=2, label='Regression Line')

plt.title('Median Income vs House Value')
plt.xlabel('Median Income')
plt.ylabel('Median House Value (USD)')
plt.legend()
plt.tight_layout()
plt.show()



# ============================================================
# STEP 4: FEATURE SELECTION
# ============================================================

# Select feature and target based on heatmap results
X = data[['median_income']].values
y = data['median_house_value'].values

print(f"\n=== Feature Shape: {X.shape} ===")
print(f"=== Target Shape: {y.shape} ===")


# ============================================================
# STEP 5: FEATURE SCALING + TRAIN/TEST SPLIT
# ============================================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- 5.1 Split data into training and testing sets (80/20) ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"=== Training Set Size: {X_train.shape[0]} rows ===")
print(f"=== Testing Set Size: {X_test.shape[0]} rows ===")

# --- 5.2 Feature Scaling using StandardScaler ---
# Linear regression performs better when features are on the same scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\n=== Sample Scaled Training Data ===")
print(X_train[:5])


# ============================================================
# STEP 6: MODEL TRAINING
# ============================================================

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

# --- 6.1 Train the model ---
model = LinearRegression()
model.fit(X_train, y_train)

print("=== Model Trained Successfully ===")
print(f"Coefficient (slope): {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")

# --- 6.2 Cross Validation (5-fold) ---
# Ensures model generalizes well to unseen data
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
print(f"\n=== Cross Validation R2 Scores: {cv_scores} ===")
print(f"=== Mean R2 Score: {cv_scores.mean():.4f} ===")

# --- 6.3 Plot regression line on training data ---
plt.figure(figsize=(8, 5))
plt.scatter(X_train, y_train, alpha=0.1, color='steelblue', label='Training Data')
plt.plot(X_train, model.predict(X_train), color='red', linewidth=2, label='Regression Line')
plt.title('Linear Regression: Median Income vs House Value')
plt.xlabel('Median Income (Scaled)')
plt.ylabel('Median House Value (USD)')
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# STEP 7: MODEL EVALUATION
# ============================================================

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# --- 7.1 Make predictions on test set ---
y_pred = model.predict(X_test)

# --- 7.2 Calculate evaluation metrics ---
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("=== Model Evaluation Results ===")
print(f"RMSE: {rmse:.2f}")
print(f"MAE:  {mae:.2f}")
print(f"R2 Score: {r2:.4f}")

# --- 7.3 Plot actual vs predicted values ---
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.1, color='steelblue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linewidth=2, label='Perfect Prediction')
plt.title('Actual vs Predicted House Value')
plt.xlabel('Actual House Value (USD)')
plt.ylabel('Predicted House Value (USD)')
plt.legend()
plt.tight_layout()
plt.show()

# --- 7.4 Plot residuals ---
residuals = y_test - y_pred
plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals, alpha=0.1, color='steelblue')
plt.axhline(y=0, color='red', linewidth=2)
plt.title('Residual Plot')
plt.xlabel('Predicted House Value (USD)')
plt.ylabel('Residuals')
plt.tight_layout()
plt.show()

# ============================================================
# STEP 8: MODEL COMPARISON
# ============================================================

from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

# --- 8.1 Hyperparameter tuning for Ridge Regression ---
params = {'alpha': [0.01, 0.1, 1, 10, 100]}
ridge = GridSearchCV(Ridge(), params, cv=5, scoring='r2')
ridge.fit(X_train, y_train)

print(f"=== Best Alpha: {ridge.best_params_} ===")

# --- 8.2 Evaluate Ridge model ---
y_pred_ridge = ridge.predict(X_test)
rmse_ridge = np.sqrt(mean_squared_error(y_test, y_pred_ridge))
mae_ridge = mean_absolute_error(y_test, y_pred_ridge)
r2_ridge = r2_score(y_test, y_pred_ridge)

print("\n=== Ridge Regression Results ===")
print(f"RMSE: {rmse_ridge:.2f}")
print(f"MAE:  {mae_ridge:.2f}")
print(f"R2 Score: {r2_ridge:.4f}")

# --- 8.3 Compare both models ---
print("\n=== Model Comparison ===")
print(f"{'Model':<25} {'RMSE':<15} {'MAE':<15} {'R2':<10}")
print(f"{'Linear Regression':<25} {rmse:<15.2f} {mae:<15.2f} {r2:<10.4f}")
print(f"{'Ridge Regression':<25} {rmse_ridge:<15.2f} {mae_ridge:<15.2f} {r2_ridge:<10.4f}")

plt.show(block=True)
















plt.show(block=True)