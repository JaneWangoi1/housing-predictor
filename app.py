import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load dataset
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = housing.target

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# Streamlit UI
st.title("California House Price Predictor 🏡")

st.write("Enter values below to predict house price (in $100,000s):")

# User inputs
MedInc = st.number_input("Median Income (in $10,000s)", min_value=0.0, max_value=15.0, step=0.1)
HouseAge = st.number_input("House Age (years)", min_value=1.0, max_value=100.0, step=1.0)
AveRooms = st.number_input("Average Rooms", min_value=1.0, max_value=20.0, step=0.1)
AveBedrms = st.number_input("Average Bedrooms", min_value=1.0, max_value=10.0, step=0.1)
Population = st.number_input("Population", min_value=1.0, max_value=50000.0, step=100.0)
AveOccup = st.number_input("Average Occupancy", min_value=1.0, max_value=10.0, step=0.1)
Latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, step=0.1)
Longitude = st.number_input("Longitude", min_value=-124.0, max_value=-114.0, step=0.1)

# Prediction
if st.button("Predict Price"):
    input_data = [[MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]]
    prediction = model.predict(input_data)
    st.success(f"Predicted House Price: ${prediction[0]*100000:.2f}")