import streamlit as st
import pandas as pd
import pickle

# Load scaler and model
with open("kmeans_model.pkl", "rb") as f:
    scaler, kmeans = pickle.load(f)

st.title("🛍️ Customer Segmentation App")

# Input sliders
income = st.slider("Annual Income ($1000s)", 10, 150, 50)
score = st.slider("Spending Score (1-100)", 1, 100, 50)

# Prepare input
input_data = pd.DataFrame([[income, score]], columns=["Annual Income", "Spending Score"])
scaled_data = scaler.transform(input_data)

# Predict
if st.button("Predict Segment"):
    cluster = kmeans.predict(scaled_data)[0]
    st.success(f"This customer belongs to Segment #{cluster}")
    st.dataframe(input_data)
