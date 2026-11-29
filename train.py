from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import pandas as pd

# Load dataset
housing = fetch_california_housing()

# Convert dataset into DataFrame
df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

# Add target column
df["PRICE"] = housing.target

# Display first five rows
print(df.head())

# Display dataset information
print(df.info())

# Display dataset shape
print(df.shape)
# 1. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 2. Statistical information
print("\nStatistical Summary:")
print(df.describe())

# 3. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 4. Check column names
print("\nColumn Names:")
print(df.columns)
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 7))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("House Price Dataset Correlation Heatmap")

plt.show()

plt.figure(figsize=(8, 5))

sns.histplot(df["PRICE"], bins=50, kde=True)

plt.title("House Price Distribution")
plt.xlabel("House Price (100,000 USD)")
plt.ylabel("Frequency")

plt.show()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    x=df["MedInc"],
    y=df["PRICE"],
    alpha=0.3
)

plt.title("Median Income vs House Price")
plt.xlabel("Median Income")
plt.ylabel("House Price (100,000 USD)")

plt.show()

# Feature Selection

X = df.drop("PRICE", axis=1)

y = df["PRICE"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())

print("\nFeature Shape:", X.shape)

print("\nTarget Shape:", y.shape)
# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining and Testing Data:")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
from sklearn.linear_model import LinearRegression

# Create Linear Regression model
lr_model = LinearRegression()

# Train the model
lr_model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")
from sklearn.ensemble import RandomForestRegressor

# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the model
rf_model.fit(X_train, y_train)

print("\nRandom Forest Model Trained Successfully!")
# Generate predictions

lr_predictions = lr_model.predict(X_test)

rf_predictions = rf_model.predict(X_test)


# Display predictions

print("\nLinear Regression Predictions:")
print(lr_predictions[:5])

print("\nRandom Forest Predictions:")
print(rf_predictions[:5])

print("\nActual House Prices:")
print(y_test.head().values)
# Evaluate Linear Regression

lr_mae = mean_absolute_error(y_test, lr_predictions)
lr_mse = mean_squared_error(y_test, lr_predictions)
lr_rmse = lr_mse ** 0.5
lr_r2 = r2_score(y_test, lr_predictions)


# Evaluate Random Forest

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_mse = mean_squared_error(y_test, rf_predictions)
rf_rmse = rf_mse ** 0.5
rf_r2 = r2_score(y_test, rf_predictions)


# Display Results

print("\n===== MODEL EVALUATION =====")

print("\nLinear Regression:")
print("MAE:", lr_mae)
print("MSE:", lr_mse)
print("RMSE:", lr_rmse)
print("R2 Score:", lr_r2)

print("\nRandom Forest:")
print("MAE:", rf_mae)
print("MSE:", rf_mse)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)
import joblib
import os

# Create models directory
os.makedirs("models", exist_ok=True)

# Save Random Forest model
joblib.dump(
    rf_model,
    "models/house_price_model.pkl"
)

print("\nBest Model Saved Successfully!")
# Save test data for Streamlit app
joblib.dump(X_test, "models/X_test.pkl")
joblib.dump(y_test, "models/y_test.pkl")

print("Test data saved successfully!")