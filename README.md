
# Automobile Fuel Efficiency Prediction Using Linear Regression

## Project Overview

This project predicts automobile fuel efficiency using the Linear Regression machine learning algorithm.

The model uses automobile specifications such as cylinders, displacement, horsepower, weight, acceleration, model year, and origin to predict fuel efficiency (MPG).

## Problem Statement

Fuel efficiency is an important factor in evaluating automobile performance and fuel consumption.

The objective of this project is to develop a machine learning model that predicts the fuel efficiency of automobiles based on their technical specifications.

## Objectives

- Understand automobile fuel efficiency data.
- Perform data cleaning and preprocessing.
- Explore relationships between automobile features and MPG.
- Apply Linear Regression.
- Evaluate the model using regression metrics.
- Predict fuel efficiency for new automobiles.

## Dataset

Dataset: Auto MPG Dataset

Target Variable:
- mpg

Input Features:
- cylinders
- displacement
- horsepower
- weight
- acceleration
- model_year
- origin

The car_name column is removed during preprocessing.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Algorithm

Linear Regression

## Project Workflow

1. Import required libraries.
2. Load the Auto MPG dataset.
3. Perform data cleaning.
4. Handle missing values.
5. Perform Exploratory Data Analysis.
6. Select relevant features.
7. Split data into training and testing sets.
8. Apply feature scaling.
9. Train the Linear Regression model.
10. Evaluate model performance using MAE, MSE, RMSE, and R2 Score.
11. Save the trained model.
12. Deploy the model using Streamlit.

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R2 Score

## Project Structure

Automobile-Fuel-Efficiency-Prediction/
│
├── dataset/
│   └── auto-mpg.csv
│
├── models/
│   └── fuel_efficiency_model.pkl
│
├── app.py
├── requirements.txt
└── README.md

## Installation

Install the required libraries:

pip install -r requirements.txt

## Run the Application

streamlit run app.py

## Expected Output

The application accepts automobile specifications and predicts the estimated fuel efficiency in Miles Per Gallon (MPG).

## Conclusion

This project demonstrates how Linear Regression can be used to predict automobile fuel efficiency based on vehicle characteristics.

It helps understand the relationship between automobile specifications and fuel consumption through machine learning.
