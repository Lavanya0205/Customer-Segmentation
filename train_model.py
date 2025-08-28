import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import pickle

# Load cleaned data
df = pd.read_csv("Cleaned_Mall_Customer_Data.csv")

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# Train KMeans model
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X_scaled)

# Save both scaler and model
with open("kmeans_model.pkl", "wb") as f:
    pickle.dump((scaler, kmeans), f)

print("✅ Model and scaler saved to kmeans_model.pkl")
