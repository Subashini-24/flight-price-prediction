import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import date

model = joblib.load("xgboost_flight_model.pkl")
model_features = joblib.load("model_features.pkl")

st.set_page_config(
    page_title="Flight Price Predictor ✈️",
    page_icon="✈️",
    layout="centered"
)

st.markdown(
    """
    <div style='background-color:#1E90FF;padding:20px;border-radius:15px'>
    <h1 style='color:white;text-align:center'>Flight Fare Prediction ✈️💰</h1>
    <p style='color:white;text-align:center;font-size:18px'>Predict your flight price easily and plan your journey smartly!</p>
    </div>
    """, unsafe_allow_html=True
)

st.write("---")

col1, col2 = st.columns(2)

with col1:
    airline = st.selectbox("Airline ✈️", ["IndiGo", "Jet Airways", "Air India", "SpiceJet", "GoAir"])
    source = st.selectbox("Source 📍", ["Delhi", "Kolkata", "Mumbai", "Chennai", "Bangalore"])
    destination = st.selectbox("Destination 📍", ["Cochin", "Hyderabad", "New Delhi", "Kolkata", "Bangalore"])
    total_stops = st.radio("Total Stops 🛑", [0,1,2,3,4])

with col2:
    journey_date = st.date_input("Journey Date 📅", value=date.today())
    duration_mins = st.number_input("Duration ⏱️ (minutes)", min_value=30, max_value=1440, value=120)
    dep_hour = st.number_input("Departure Hour ⏰", min_value=0, max_value=23, value=10)
    dep_minute = st.number_input("Departure Minute ⏰", min_value=0, max_value=59, value=0)
    arrival_hour = st.number_input("Arrival Hour ⏰", min_value=0, max_value=23, value=12)
    arrival_minute = st.number_input("Arrival Minute ⏰", min_value=0, max_value=59, value=0)

journey_day = journey_date.day
journey_month = journey_date.month

input_dict = {
    'Duration_mins': [duration_mins],
    'Dep_Hour': [dep_hour],
    'Dep_Minute': [dep_minute],
    'Arrival_Hour': [arrival_hour],
    'Arrival_Minute': [arrival_minute],
    'Journey_day': [journey_day],
    'Journey_month': [journey_month],
    'Total_Stops_num': [total_stops]
}
df = pd.DataFrame(input_dict)

for col, val in zip(["Airline","Source","Destination"], [airline, source, destination]):
    for feat in model_features:
        if feat.startswith(col + "_"):
            df[feat] = 1 if feat.split("_")[-1].lower() == val.lower() else 0
        elif feat not in df.columns:
            df[feat] = 0

if st.button("Predict Flight Price 💵"):
    price = model.predict(df)
    st.markdown(
        f"<h2 style='color:#32CD32;text-align:center'>Predicted Price: ₹{int(price[0])}</h2>",
        unsafe_allow_html=True
    )

st.markdown(
    "<hr><p style='text-align:center;color:gray'>Developed by Subashini | Internship Project</p>",
    unsafe_allow_html=True
)
