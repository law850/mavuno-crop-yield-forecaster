import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

st.set_page_config(page_title="Crop Yield Forecaster", layout="centered")
st.title("🌱 Crop Yield Forecaster")
st.write("**Developed By** - Simiyu Lawrence")
st.write("Dataset: Crop Yield Prediction Dataset (FAO)")

# Load the bundle
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(base_dir, 'models', 'G03_model.joblib')

try:
    bundle = joblib.load(model_path)
    model = bundle['model']
    scaler = bundle['scaler']
    cols = bundle['columns']
    st.success("✅ Model and scaler loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")

st.header("Enter Field Details")
year = st.number_input("Year", min_value=1990, max_value=2030, value=2024)
rain = st.number_input("Average Rainfall (mm/year)", min_value=0.0, value=1000.0)
temp = st.number_input("Average Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0)
pesticides = st.number_input("Pesticides Used (tonnes)", min_value=0.0, value=1000.0)

if st.button("Predict Yield"):
    input_data = pd.DataFrame(0, index=[0], columns=cols)
    input_data['Year'] = year
    input_data['rain_mm'] = rain
    input_data['avg_temp'] = temp
    input_data['pesticides_t'] = pesticides
    
    try:
        # Scale the input using the saved scaler
        input_scaled = scaler.transform(input_data)
        
        # Predict using the bare model
        log_prediction = model.predict(input_scaled)[0]
        hg_ha_prediction = np.exp(log_prediction)
        tonnes_per_ha = hg_ha_prediction / 10000
        
        st.success(f"Predicted Yield: **{hg_ha_prediction:,.2f} hg/ha**")
        st.info(f"That is approximately **{tonnes_per_ha:.2f} tonnes per hectare**.")
    except Exception as e:
        st.error(f"Error making prediction: {e}")
