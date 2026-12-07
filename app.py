
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Automobile Fuel Efficiency Prediction",
    page_icon="🚗",
    layout="centered"
)

st.title("🚗 Automobile Fuel Efficiency Prediction")
st.write("Predict automobile fuel efficiency using Linear Regression.")

# File paths
DATASET_PATH = "dataset/auto-mpg.csv"
MODEL_PATH = "models/fuel_efficiency_model.pkl"

FEATURES = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin"
]

# Train and save model
@st.cache_resource
def train_model():

    data = pd.read_csv(
        DATASET_PATH,
        na_values="?"
    )

    data.columns = data.columns.str.strip()

    # Remove duplicates
    data = data.drop_duplicates()

    # Convert horsepower to numeric
    data["horsepower"] = pd.to_numeric(
        data["horsepower"],
        errors="coerce"
    )

    # Remove rows with missing target
    data = data.dropna(subset=["mpg"])

    X = data[FEATURES]
    y = data["mpg"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression())
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    return model, mae, mse, rmse, r2


# Load or train model
if os.path.exists(MODEL_PATH):

    model = joblib.load(MODEL_PATH)

    st.success("Trained model loaded successfully!")

else:

    if not os.path.exists(DATASET_PATH):
        st.error(
            "Dataset not found. Place auto-mpg.csv "
            "inside the dataset folder."
        )
        st.stop()

    with st.spinner("Training Linear Regression model..."):

        model, mae, mse, rmse, r2 = train_model()

    st.success("Model trained successfully!")

    st.subheader("Model Performance")

    st.write(f"MAE: {mae:.2f}")
    st.write(f"MSE: {mse:.2f}")
    st.write(f"RMSE: {rmse:.2f}")
    st.write(f"R2 Score: {r2:.4f}")


# User input
st.subheader("Enter Automobile Details")

with st.form("prediction_form"):

    cylinders = st.number_input(
        "Number of Cylinders",
        min_value=3,
        max_value=12,
        value=4
    )

    displacement = st.number_input(
        "Displacement",
        min_value=0.0,
        value=140.0
    )

    horsepower = st.number_input(
        "Horsepower",
        min_value=0.0,
        value=90.0
    )

    weight = st.number_input(
        "Weight",
        min_value=0.0,
        value=2500.0
    )

    acceleration = st.number_input(
        "Acceleration",
        min_value=0.0,
        value=15.0
    )

    model_year = st.number_input(
        "Model Year (last two digits)",
        min_value=70,
        max_value=82,
        value=80
    )

    origin = st.selectbox(
        "Origin",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "USA",
            2: "Europe",
            3: "Japan"
        }[x]
    )

    submit = st.form_submit_button("Predict Fuel Efficiency")


if submit:

    input_data = pd.DataFrame([{
        "cylinders": cylinders,
        "displacement": displacement,
        "horsepower": horsepower,
        "weight": weight,
        "acceleration": acceleration,
        "model_year": model_year,
        "origin": origin
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    st.success(
        f"Predicted Fuel Efficiency: {prediction:.2f} MPG"
    )

    st.info(
        "MPG means Miles Per Gallon. "
        "A higher MPG value indicates better fuel efficiency."
    )
