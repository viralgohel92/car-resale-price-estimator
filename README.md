# Used Car Price Prediction System (Machine Learning Pipeline)

## Overview

This project builds an end-to-end Machine Learning system that predicts the resale value of a used car using vehicle specifications such as engine power, mileage, weight, and brand.

The objective is not just model accuracy, but creating a **reusable ML pipeline** that can train, save, and predict on new car inputs — similar to pricing estimators used by resale platforms (Cars24, Spinny, OLX Autos).

The system handles messy real-world data, missing values, categorical variables, and skewed price distributions.

---

## Problem Statement

Used car pricing is difficult because:

* Many features influence value (brand, power, fuel efficiency)
* Data contains missing values
* Some features are categorical (Manufacturer, Model, Type)
* Price distribution is highly skewed

The goal was to build a regression model that can estimate a fair resale price for a given car configuration.

---

## Dataset

Cars93 dataset (missing-value version)

The dataset contains:

* Manufacturer
* Model
* Vehicle type
* Engine specifications
* Horsepower
* Mileage (city/highway)
* Weight
* Fuel tank capacity
* Origin (USA / non-USA)
* Price (target variable)

Price values are in **thousands of USD**.

---

## Machine Learning Workflow

### 1. Data Cleaning

* Removed rows where target price was missing
* Converted Cylinders column to numeric
* Stripped hidden spaces from CSV headers
* Prevented target leakage by removing Min.Price and Max.Price

### 2. Feature Engineering

* Separated categorical and numerical features
* Handled missing values:

  * Numerical → median imputation
  * Categorical → most frequent imputation

### 3. Preprocessing Pipeline

Implemented using `ColumnTransformer`:

* Numerical Pipeline:

  * Median Imputer
  * StandardScaler

* Categorical Pipeline:

  * Most frequent imputer
  * One-Hot Encoding

### 4. Target Transformation

The price distribution was right-skewed.

Applied:

```
log(price + 1)
```

This improved regression stability and performance.

### 5. Model Training

Model: **Ridge Regression**

Reason:

* Prevent overfitting on small dataset
* Handle multicollinearity from one-hot encoded features

Train/Test Split:

```
80% Training
20% Testing
```

### 6. Model Evaluation

Performance:

* R² Score: ~0.90
* Approximate prediction error: ~15%

This means predicted car price is typically within 15% of the true value.

### 7. Model Saving

The full pipeline (preprocessing + model) is saved using:

```
joblib
```

So the same preprocessing automatically applies during prediction.

### 8. Inference (Prediction)

A separate script allows predicting price for a new car by entering specifications.

The output is converted:

* USD
* INR
* INR (Lakhs)

---

## Feature Importance (Model Interpretation)

Top pricing factors learned by the model:

* Brand (Mercedes-Benz increases value)
* Horsepower increases price
* Fuel efficiency (higher MPG lowers price)
* Small vehicle type lowers price

The model learned both **technical features** and **brand premium effects**.

---

## Project Structure

```
car_price_project/
│
├── data/
│   └── cars.csv
│
├── models/
│   └── car_price_model.pkl
│
├── notebooks/
│   └── exploration.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies

```
pip install -r requirements.txt
```

### 2. Train model

```
python src/train.py
```

### 3. Predict car price

```
python src/predict.py
```

---

## Example Output

```
Predicted Price (USD): 18760
Predicted Price (INR): ₹ 1557093
Predicted Price (INR in Lakhs): ₹ 15.57 Lakh
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib / Seaborn
* Joblib

---

## Key Concepts Demonstrated

* Data preprocessing pipelines
* Handling missing data
* Preventing target leakage
* Feature encoding
* Model persistence
* Inference pipeline
* Model interpretability

---

## Future Improvements

* Hyperparameter tuning (GridSearchCV)
* Remove multicollinearity (drop redundant features)
* Deploy as a web app (Flask or Streamlit)
* Replace Ridge with Gradient Boosting / XGBoost

---

## Author

Machine Learning Portfolio Project
