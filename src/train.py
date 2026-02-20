import pandas as pd 
import numpy as np 
import joblib
import os 

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error,r2_score

from data_preprocessing import create_preprocessor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "cars.csv")

df = pd.read_csv(DATA_PATH)

# clean headers
df.columns = df.columns.str.strip()

# remove rows where target is missing
df = df[df["Price"].notna()]

# fix data types
df["Cylinders"] = pd.to_numeric(df["Cylinders"], errors="coerce")

# target
y = df["Price"]

# remove leakage columns
X = df.drop(["Price", "Min.Price", "Max.Price"], axis=1)

# log transform
y = np.log1p(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# detect column types using ONLY training data
num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
cat_cols = X_train.select_dtypes(exclude=np.number).columns.tolist()

preprocessor = create_preprocessor(num_cols, cat_cols)

model = Pipeline([
    ("preprocessor",preprocessor),
    ("regressor",Ridge(alpha=1.0))
])

model.fit(X_train,y_train)

y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,y_pred))
r2 = r2_score(y_test,y_pred)

print("RMSE (log scale):", rmse)
print("R2 Score:", r2)

MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "car_price_model.pkl")
joblib.dump(model, MODEL_PATH)




# -------- Feature Importance --------
import numpy as np

ridge = model.named_steps["regressor"]

# IMPORTANT: get the FITTED preprocessor
fitted_preprocessor = model.named_steps["preprocessor"]

# numeric feature names
num_features = num_cols

# categorical feature names after one-hot encoding
cat_encoder = fitted_preprocessor.named_transformers_["cat"].named_steps["encode"]
cat_features = cat_encoder.get_feature_names_out(cat_cols)

# combine
all_features = np.concatenate([num_features, cat_features])

coefficients = ridge.coef_

feature_importance = sorted(
    zip(all_features, coefficients),
    key=lambda x: abs(x[1]),
    reverse=True
)

print("\nTop 10 Features Influencing Car Price:\n")
for name, coef in feature_importance[:10]:
    print(f"{name:30} {coef:.4f}")