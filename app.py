
import streamlit as st
import pandas as pd
import pickle

# Page configuration
st.set_page_config(
    page_title="Weather Prediction System",
    page_icon="🌦️",
    layout="wide"
)

# Load model
try:
    with open("weather_model.pkl", "rb") as file:
        models = pickle.load(file)

except FileNotFoundError:
    st.error("Model not found! Run python train.py first.")
    st.stop()

# Title
st.title("🌦️ Weather Prediction System")

st.write(
    "Predict the next hour's weather using Machine Learning."
)

st.info("Enter the current weather information below.")

# Input section
st.subheader("Current Weather Details")

col1, col2, col3 = st.columns(3)

with col1:

    temperature = st.number_input(
        "Temperature (°C)",
        value=15.0
    )

    apparent = st.number_input(
        "Apparent Temperature (°C)",
        value=14.0
    )

    humidity = st.slider(
        "Humidity",
        0.0, 1.0, 0.75
    )

with col2:

    wind = st.number_input(
        "Wind Speed (km/h)",
        min_value=0.0,
        value=10.0
    )

    bearing = st.slider(
        "Wind Bearing (degrees)",
        0, 360, 180
    )

    visibility = st.number_input(
        "Visibility (km)",
        min_value=0.0,
        value=10.0
    )

with col3:

    pressure = st.number_input(
        "Pressure (millibars)",
        min_value=0.0,
        value=1015.0
    )

    hour = st.slider(
        "Hour",
        0, 23, 12
    )

    month = st.slider(
        "Month",
        1, 12, 6
    )

    day = st.slider(
        "Day",
        1, 31, 15
    )

# Prediction button
if st.button(
    "Predict Next Hour Weather",
    use_container_width=True
):

    input_data = pd.DataFrame([{
        "Temperature (C)": temperature,
        "Apparent Temperature (C)": apparent,
        "Humidity": humidity,
        "Wind Speed (km/h)": wind,
        "Wind Bearing (degrees)": bearing,
        "Visibility (km)": visibility,
        "Pressure (millibars)": pressure,
        "Hour": hour,
        "Month": month,
        "Day": day
    }])

    input_data = input_data[models["features"]]

    # Predictions
    predicted_temp = models["temperature"].predict(input_data)[0]

    predicted_humidity = models["humidity"].predict(input_data)[0]

    predicted_wind = models["wind"].predict(input_data)[0]

    predicted_apparent = models["apparent"].predict(input_data)[0]

    predicted_summary = models["summary"].predict(input_data)[0]

    predicted_precip = models["precip"].predict(input_data)[0]

    # Display results
    st.divider()

    st.subheader("🌤️ Next Hour Weather Prediction")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Temperature",
        f"{predicted_temp:.2f} °C"
    )

    col2.metric(
        "Humidity",
        f"{predicted_humidity * 100:.1f}%"
    )

    col3.metric(
        "Wind Speed",
        f"{predicted_wind:.2f} km/h"
    )

    col4.metric(
        "Feels Like",
        f"{predicted_apparent:.2f} °C"
    )

    st.divider()

    st.subheader("Weather Condition")

    st.success(f"Weather: {predicted_summary}")

    st.info(f"Precipitation Type: {predicted_precip}")

    st.caption(
        "This is an educational machine-learning estimate, "
        "not an operational weather forecast."
    )
