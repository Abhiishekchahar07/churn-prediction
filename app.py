import streamlit as st
import joblib
import numpy as np


# Load trained model and scaler
scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")


# Title
st.title("Churn Prediction App")

st.divider()

st.write(
    "Please enter the values and hit the Predict button for getting a prediction."
)

st.divider()


# User inputs
age = st.number_input(
    "Enter Age",
    min_value=10,
    max_value=100,
    value=30
)

tenure = st.number_input(
    "Enter Tenure",
    min_value=0,
    max_value=130,
    value=10
)

monthlycharge = st.number_input(
    "Enter Monthly Charge",
    min_value=30,
    max_value=150,
    value=50
)

gender = st.selectbox(
    "Enter the Gender",
    ["Male", "Female"]
)


st.divider()


# Predict button
predictbutton = st.button("Predict!")


if predictbutton:

    # Convert gender into numerical value
    gender_selected = 1 if gender == "Female" else 0

    # Create input data
    X = [
        age,
        gender_selected,
        tenure,
        monthlycharge
    ]

    # Convert into NumPy array
    X1 = np.array(X)

    # Scale the input
    X_array = scaler.transform([X1])

    # Make prediction
    prediction = model.predict(X_array)[0]

    # Convert prediction into Yes/No
    predicted = "Yes" if prediction == 1 else "No"

    # Display result
    st.balloons()

    st.write(f"Predicted: {predicted}")

else:
    st.write("Please enter the values and use predict button")