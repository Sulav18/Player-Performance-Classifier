import streamlit as st
import joblib
import numpy as np

st.title("🏏 Cricket Player Performance Prediction App")

st.write("Enter player match statistics to predict performance")

# Input fields
runs = st.number_input("Runs Scored", min_value=0, max_value=200, value=40)
strike_rate = st.number_input("Strike Rate", min_value=0.0, max_value=300.0, value=120.0)
fours = st.number_input("Number of Fours", min_value=0, max_value=25, value=5)
sixes = st.number_input("Number of Sixes", min_value=0, max_value=20, value=2)

# Load model and scaler only once and cache it
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load("cricket_knn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_model_and_scaler()

# Predict button
if st.button("Predict Performance"):
    features = np.array([[runs, strike_rate, fours, sixes]])
    try:
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]

        performance_map = {0: "Poor", 1: "Average", 2: "Excellent"}
        predicted_label = performance_map.get(prediction, prediction)

        st.success(f"🏆 Predicted Performance: **{predicted_label}**")
    except Exception as e:
        st.error(f"⚠️ Prediction failed: {e}")
