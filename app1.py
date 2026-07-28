import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load models and scaler
linear_model = joblib.load("linear_model.pkl")
model_LR = joblib.load("Logistic_model.pkl")
model_knn = joblib.load("Knn_model.pkl")
model_NB = joblib.load("NB_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

# Page setup
st.set_page_config(page_title="ML Prediction App", page_icon="📊", layout="centered")

# Title
st.title("🚀 Advertising Sales Prediction System")

# Sidebar for model selection
model = st.sidebar.selectbox("⚙️ Select Machine Learning Model",
                   ("Linear Regression",
                    "Logistic Regression",
                    "KNN",
                    "Naive Bayes"))

# Input section
st.header("📝 Enter Advertisement Details:")

tv = st.number_input("📺 TV", min_value=0.0)
Billboards = st.number_input("🪧 Billboards", min_value=0.0)
Google_Ads = st.number_input("🔍 Google Ads", min_value=0.0)
Social_Media = st.number_input("📱 Social Media", min_value=0.0)
Influencer_Marketing = st.number_input("🤝 Influencer Marketing", min_value=0.0)
Affiliate_Marketing = st.number_input("🔗 Affiliate Marketing", min_value=0.0)

# Prepare data
data = np.array([[tv, Billboards, Google_Ads, Social_Media, Influencer_Marketing, Affiliate_Marketing]])
data = scaler.transform(data)

# Prediction
if st.button("🔮 Predict"):
    if model == "Linear Regression":
        prediction = linear_model.predict(data)
        st.info(f"📈 Predicted Product Sold: {prediction[0]:.2f}")
    else:
        # Classification models
        if model == "Logistic Regression":
            prediction = model_LR.predict(data)
        elif model == "KNN":
            prediction = model_knn.predict(data)
        elif model == "Naive Bayes":
            prediction = model_NB.predict(data)

        # Simple prediction logic
        if prediction[0] == 1:
            st.success("✅ High Sales")
        else:
            st.error("❌ Low Sales")
