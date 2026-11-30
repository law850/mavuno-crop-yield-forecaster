import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Set up the page
st.set_page_config(page_title="Crop Yield Forecaster", layout="centered")
st.title("🌱 Crop Yield Forecaster")
st.write("**Developed By** - Simiyu Lawrence")
st.write("Dataset: Crop Yield Prediction Dataset (FAO)")

# Load the model
model_path = '../models/G03_model.joblib'
try:
    model = joblib.load(model_path)
except:
    st.error("Model file not found. Please ensure models/G03_model.joblib exists.")

# Input widgets
st.header("Enter Field Details")
year = st.number_input("Year", min_value=1990, max_value=2030, value=2024)
rain = st.number_input("Average Rainfall (mm/year)", min_value=0.0, value=1000.0)
temp = st.number_input("Average Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0)
pesticides = st.number_input("Pesticides Used (tonnes)", min_value=0.0, value=1000.0)

# Note: The model expects the exact same columns as X_train.
# We will create a dummy row with default values for the encoded crops/countries.
# In a real app, you would provide dropdowns for these and encode them properly.

if st.button("Predict Yield"):
    # Create a dataframe with the exact same structure as the training data
    # We manually define the columns the Ridge model expects
    cols = ['Year', 'rain_mm', 'pesticides_t', 'avg_temp', 'Area_encoded', 
            'Item_Maize', 'Item_Plantains and others', 'Item_Potatoes', 
            'Item_Rice, paddy', 'Item_Sorghum', 'Item_Soybeans', 
            'Item_Sweet potatoes', 'Item_Wheat', 'Item_Yams', 'years_since_1990']
    
    input_data = pd.DataFrame(0, index=[0], columns=cols)
    
    # Update the features we do have widgets for
    input_data['Year'] = year
    input_data['rain_mm'] = rain
    input_data['avg_temp'] = temp
    input_data['pesticides_t'] = pesticides
    
    # Make prediction
    log_prediction = model.predict(input_data)[0]
    hg_ha_prediction = np.exp(log_prediction)
    tonnes_per_ha = hg_ha_prediction / 10000
    
    st.success(f"Predicted Yield: **{hg_ha_prediction:,.2f} hg/ha**")
    st.info(f"That is approximately **{tonnes_per_ha:.2f} tonnes per hectare**.")
