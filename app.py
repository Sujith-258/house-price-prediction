
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/house_price_model.pkl")
X_test = joblib.load("models/X_test.pkl")
y_test = joblib.load("models/y_test.pkl")

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# USD to INR reference rate (update when needed)
USD_TO_INR = 92.9955

# App heading
st.title("🏠 House Price Prediction")
st.write(
    "Enter the housing district details below "
    "to estimate its median house value."
)

st.divider()

# Input fields
st.subheader("📋 Housing Details")

col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input(
        "Median Income",
        min_value=0.1,
        value=3.5,
        step=0.1
    )

    house_age = st.number_input(
        "House Age",
        min_value=1.0,
        max_value=52.0,
        value=20.0
    )

    ave_rooms = st.number_input(
        "Average Rooms",
        min_value=0.1,
        value=5.0
    )

    ave_bedrms = st.number_input(
        "Average Bedrooms",
        min_value=0.1,
        value=1.0
    )

with col2:
    population = st.number_input(
        "Population",
        min_value=1.0,
        value=1000.0
    )

    ave_occup = st.number_input(
        "Average Occupancy",
        min_value=0.1,
        value=3.0
    )

    latitude = st.number_input(
        "Latitude",
        min_value=32.0,
        max_value=42.0,
        value=34.0
    )

    longitude = st.number_input(
        "Longitude",
        min_value=-125.0,
        max_value=-114.0,
        value=-120.0
    )

st.divider()

# Prediction
if st.button("🔍 Predict House Price", use_container_width=True):

    input_data = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    prediction = model.predict(input_data)[0]

    # Convert model output to USD and INR
    price_usd = prediction * 100000
    price_inr = price_usd * USD_TO_INR
    price_lakhs = price_inr / 100000

    st.success("Prediction completed!")

    st.subheader("💰 Estimated House Value")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Estimated Value (USD)",
            f"${price_usd:,.2f}"
        )

    with col2:
        st.metric(
            "Estimated Value (INR)",
            f"₹{price_lakhs:,.2f} Lakhs"
        )

    st.info(
        "This is a machine learning estimate, "
        "not a real-time property market valuation."
    )

st.divider()

st.caption(
    "Built using Python, Scikit-learn, Random Forest and Streamlit."
)

import matplotlib.pyplot as plt

# Feature importance chart
st.subheader("📊 Feature Importance")

feature_importance = pd.DataFrame({
    "Feature": model.feature_names_in_,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=True
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

ax.set_xlabel("Importance Score")
ax.set_title("Factors Influencing House Value")

st.pyplot(fig)

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.subheader("📈 Model Performance")

# Predictions on test data
y_pred = model.predict(X_test)

# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{mae:.3f}")
col2.metric("RMSE", f"{rmse:.3f}")
col3.metric("R² Score", f"{r2:.3f}")
