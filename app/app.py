import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# Set up the page
st.set_page_config(page_title="Crop Yield Forecaster", layout="centered")
st.title("🌱 Crop Yield Forecaster")
st.write("**Developed By** - Simiyu Lawrence")
st.write("Dataset: Crop Yield Prediction Dataset (FAO)")

# THE BULLETPROOF PATH: Find the root folder of the repository, then go to models/
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(base_dir, 'models', 'G03_model.joblib')

try:
    model = joblib.load(model_path)
    st.success("✅ Model loaded successfully!") # Added this so we know it worked
except Exception as e:
    st.error(f"Model file not found. Error details: {e}")

# Input widgets
st.header("Enter Field Details")
year = st.number_input("Year", min_value=1990, max_value=2030, value=2024)
rain = st.number_input("Average Rainfall (mm/year)", min_value=0.0, value=1000.0)
temp = st.number_input("Average Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0)
pesticides = st.number_input("Pesticides Used (tonnes)", min_value=0.0, value=1000.0)

if st.button("Predict Yield"):
    cols = ['Year', 'rain_mm', 'pesticides_t', 'avg_temp', 'Area_encoded', 
            'Item_Maize', 'Item_Plantains and others', 'Item_Potatoes', 
            'Item_Rice, paddy', 'Item_Sorghum', 'Item_Soybeans', 
            'Item_Sweet potatoes', 'Item_Wheat', 'Item_Yams', 'years_since_1990']
    
    input_data = pd.DataFrame(0, index=[0], columns=cols)
    input_data['Year'] = year
    input_data['rain_mm'] = rain
    input_data['avg_temp'] = temp
    input_data['pesticides_t'] = pesticides
    
    try:
        log_prediction = model.predict(input_data)[0]
        hg_ha_prediction = np.exp(log_prediction)
        tonnes_per_ha = hg_ha_prediction / 10000
        
        st.success(f"Predicted Yield: **{hg_ha_prediction:,.2f} hg/ha**")
        st.info(f"That is approximately **{tonnes_per_ha:.2f} tonnes per hectare**.")
    except Exception as e:
        st.error(f"Error making prediction: {e}")
