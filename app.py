import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import seaborn as sns
import numpy as np

# ===============================
# Load scaler and model
# ===============================
with open("kmeans_model.pkl", "rb") as f:
    scaler, kmeans = pickle.load(f)

# ===============================
# Page config & title
# ===============================
st.set_page_config(page_title="Customer Segmentation", layout="wide", page_icon="🛍️")
st.markdown("<h1 style='text-align: center; color: #FF4B4B;'>🛍️ Customer Segmentation App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Segment customers based on <b>Annual Income</b> and <b>Spending Score</b></p>", unsafe_allow_html=True)
st.divider()

# ===============================
# Sidebar Inputs
# ===============================
st.sidebar.header("🔧 Input Parameters")
income = st.sidebar.slider("Annual Income ($1000s)", 10, 150, 50)
score = st.sidebar.slider("Spending Score (1-100)", 1, 100, 50)

input_data = pd.DataFrame([[income, score]], columns=["Annual Income", "Spending Score"])
scaled_data = scaler.transform(input_data)

# ===============================
# Tabs: Predict & Determine Optimal Clusters
# ===============================
tab1, tab2 = st.tabs(["📌 Predict Segment", "📊 Optimal Clusters"])

with tab1:
    st.subheader("Predict Customer Segment")
    
    if st.button("Predict Segment"):
        cluster = kmeans.predict(scaled_data)[0]
        st.success(f"### ✅ This customer belongs to Segment #{cluster}")
        
        # Display input for reference
        st.markdown("### Input Data")
        st.dataframe(input_data)

with tab2:
    st.subheader("Determine Optimal Number of Clusters (Elbow Method)")

    max_clusters = st.slider("Select max number of clusters", 2, 10, 6)
    
    # Calculate WCSS
    wcss = []
    for i in range(1, max_clusters+1):
        km = KMeans(n_clusters=i, random_state=42)
        km.fit(scaler.transform(pd.DataFrame({
            "Annual Income": np.random.randint(10,150,100),
            "Spending Score": np.random.randint(1,100,100)
        })))
        wcss.append(km.inertia_)
    
    # Plot Elbow
    fig, ax = plt.subplots(figsize=(8,5))
    sns.lineplot(x=range(1, max_clusters+1), y=wcss, marker="o", ax=ax)
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("WCSS")
    ax.set_title("Elbow Method For Optimal Clusters")
    st.pyplot(fig)
    st.markdown("💡 Look for the 'elbow' point where WCSS starts to decrease more slowly. That is the optimal number of clusters.")

# ===============================
# Footer
# ===============================
st.divider()
