import streamlit as st
import pandas as pd
import joblib
from utils import preprocess_new

# Load the trained XGBoost model
@st.cache_resource
def load_model():
    return joblib.load('model_XGBoost.pkl')

model = load_model()

# Set Streamlit page configuration
st.set_page_config(
    page_title="Roosh - AI Real Estate Predictor",
    page_icon="🏠",
    layout="wide"
)

# App header
st.title("🏠 Roosh: Intelligent Housing Price Prediction")
st.markdown("Predict the median house value in California using advanced Machine Learning (XGBoost).")

st.divider()

# Create layout for inputs
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Location")
    longitude = st.number_input("Longitude", value=-122.23, format="%.2f")
    latitude = st.number_input("Latitude", value=37.88, format="%.2f")
    ocean_proximity = st.selectbox(
        "Ocean Proximity",
        options=['1H OCEAN', 'INLAND', 'NEAR OCEAN', 'NEAR BAY', 'ISLAND']
    )

with col2:
    st.subheader("Housing Details")
    housing_median_age = st.number_input("Housing Median Age", min_value=1.0, max_value=100.0, value=41.0, step=1.0)
    total_rooms = st.number_input("Total Rooms", min_value=1.0, value=880.0, step=1.0)
    total_bedrooms = st.number_input("Total Bedrooms", min_value=1.0, value=129.0, step=1.0)

with col3:
    st.subheader("Demographics")
    population = st.number_input("Population", min_value=1.0, value=322.0, step=1.0)
    households = st.number_input("Households", min_value=1.0, value=126.0, step=1.0)
    median_income = st.number_input("Median Income (tens of thousands)", min_value=0.1, value=8.3252, format="%.4f")

st.divider()

# Prediction button
if st.button("Predict Housing Price 🚀", use_container_width=True):
    # Construct input dataframe
    input_data = pd.DataFrame([{
        'longitude': longitude,
        'latitude': latitude,
        'housing_median_age': housing_median_age,
        'total_rooms': total_rooms,
        'total_bedrooms': total_bedrooms,
        'population': population,
        'households': households,
        'median_income': median_income,
        'ocean_proximity': ocean_proximity
    }])
    
    try:
        # Preprocess features using utils.py (this calculates new features automatically)
        X_processed = preprocess_new(input_data)
        
        # Predict using XGBoost
        prediction = model.predict(X_processed)[0]
        
        # Display the result
        st.success(f"### Predicted Median House Value: ${prediction:,.2f}")
        st.balloons()
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
