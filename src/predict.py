import pandas as pd
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "car_price_model.pkl")

# load trained model
model = joblib.load(MODEL_PATH)

DATA_PATH = os.path.join(BASE_DIR, "..", "data", "cars.csv")
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

# remove leakage columns exactly like training
df = df[df["Price"].notna()]
X_template = df.drop(["Price", "Min.Price", "Max.Price"], axis=1)

# create empty row with same columns
new_car = pd.DataFrame(columns=X_template.columns)
new_car.loc[0] = 0
new_car["Manufacturer"] = "Acura"
new_car["Model"] = "Integra"
new_car["Type"] = "Small"
new_car["AirBags"] = "None"
new_car["DriveTrain"] = "Front"
new_car["Cylinders"] = 4
new_car["Horsepower"] = 140
new_car["MPG.city"] = 25
new_car["MPG.highway"] = 31
new_car["Weight"] = 2705
new_car["Wheelbase"] = 102
new_car["Length"] = 177
new_car["Width"] = 68
new_car["Turn.circle"] = 37
new_car["Rear.seat.room"] = 26.5
new_car["Luggage.room"] = np.nan
new_car["Fuel.tank.capacity"] = 13.2
new_car["Passengers"] = 5
new_car["Origin"] = "non-USA"
new_car["Make"] = "Acura Integra"
new_car["EngineSize"] = 1.8
new_car["RPM"] = 6300
new_car["Rev.per.mile"] = 2890
new_car["Man.trans.avail"] = "Yes"

# predict (log price)
log_price = model.predict(new_car)[0]

# convert back to real price
predicted_price = np.expm1(log_price)

usd_price = predicted_price * 1000
inr_price = usd_price * 83  # approx conversion

print("Predicted Price (USD):", round(usd_price, 2))
print("Predicted Price (INR): ₹", round(inr_price, 2))
print("Predicted Price (INR in Lakhs): ₹", round(inr_price/100000, 2), "Lakh")