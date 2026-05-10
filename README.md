# Roosh AI: Real Estate Price Predictor 🏠🤖

Welcome to **Roosh AI**, an end-to-end intelligent machine learning solution for predicting real estate median house values in California. Combining advanced AI models with robust feature engineering, Roosh empowers users with accurate real estate insights through a modern, intuitive web application.

---

## 🌟 Project Overview

Roosh AI leverages a comprehensive machine learning pipeline to process housing data, extract meaningful geographical and demographic features, and predict property values. 

The project aims to demonstrate a complete, production-ready ML workflow, transitioning from exploratory data analysis and rigorous model training to an interactive, user-friendly deployment using **Streamlit**.

## ⚙️ Data Processing Pipeline

Our robust preprocessing pipeline ensures that raw data is optimally transformed before feeding it into the model:

1. **Feature Engineering**: Derivation of critical domain-specific features to capture nuanced relationships:
   - `rooms_per_household`
   - `bedrooms_per_rooms`
   - `population_per_household`
2. **Numerical Pipeline**: Missing numerical values are handled using a `Median Imputer`, followed by feature scaling via `StandardScaler`.
3. **Categorical Pipeline**: Missing values are filled with a constant 'missing' tag, and categorical labels (like `ocean_proximity`) are processed using `OneHotEncoder`.
4. **Feature Union**: Both pipelines are combined into a seamless `total_pipeline` to simultaneously transform incoming data.

## 🧠 The XGBoost Model

The core engine of Roosh AI is powered by **XGBoost (Extreme Gradient Boosting)**, chosen for its exceptional performance on structured tabular data, fast execution speed, and high accuracy. 

- The model underwent rigorous hyperparameter tuning and cross-validation to prevent overfitting.
- The finalized model (`model_XGBoost.pkl`) accurately captures complex, non-linear relationships between geographical locations, demographic density, and housing prices.

## 🚀 How to Run the App Locally

To interact with the Roosh AI application, follow these simple steps:

### 1. Prerequisites
Ensure you have Python 3.8+ installed. You also need the required libraries. If you haven't installed them yet, run:
```bash
pip install -r requirements.txt
```
*(Make sure `streamlit`, `pandas`, `scikit-learn`, `xgboost`, and `joblib` are included in your environment).*

### 2. Launch the Application
Navigate to the project directory in your terminal and run the Streamlit server:
```bash
streamlit run app.py
```

### 3. Usage
- The application will automatically open in your default web browser (usually at `http://localhost:8501`).
- Enter the desired geographical and demographic parameters into the interactive form.
- Click **"Predict Housing Price 🚀"** to instantly generate the estimated median house value!

---
*Built with ❤️ and AI. Empowering intelligent real estate decisions.*
