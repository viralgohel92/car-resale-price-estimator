import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder

def create_preprocessor(num_cols,cat_cols):

    num_pipeline = Pipeline([
        ("imputer",SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("encode",OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor =ColumnTransformer(transformers=[
        ("num",num_pipeline,num_cols),
        ("cat",cat_pipeline,cat_cols)
    ])

    return preprocessor