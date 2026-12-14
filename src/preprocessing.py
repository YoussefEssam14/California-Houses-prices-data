""""Clenaing and feature preprocessing."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import  config

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Drop duplicate rows and rows with missing target value
    df = df.drop_duplicates().dropna(subset=[config.TARGET])
    return df.reset_index(drop=True)

def build_preprocessor() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    ).set_output(transform="pandas")
