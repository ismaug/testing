# model_pipeline/preprocess.py
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Load Data
def load_data(path=r"C:\Users\rafae\OneDrive\Documents\Assement\Food_Delivery_Times.csv"):
    return pd.read_csv(path)

# Clean null values
def clean_missing(df):
    df = df.copy()

    #Mode for categorical
    df['Weather'] = df['Weather'].fillna(df['Weather'].mode()[0])
    df['Traffic_Level'] = df['Traffic_Level'].fillna(df['Traffic_Level'].mode()[0])
    df['Time_of_Day'] = df['Time_of_Day'].fillna(df['Time_of_Day'].mode()[0])

    #Median for discrete numeric
    df['Courier_Experience_yrs'] = df['Courier_Experience_yrs'].fillna(df['Courier_Experience_yrs'].median())
    return df


# Handle Outliers (Tukey Method)
def handle_outliers(df, drop=False):

    # Identify outliers using the IQR method option to drop. Depends on the dataset behavior.
    df = df.copy()
    outlier_idx = set()

    for col in df.select_dtypes(include=[np.number]).columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        floor = Q1 - 1.5 * IQR
        ceiling = Q3 + 1.5 * IQR
        col_outliers = df[(df[col] < floor) | (df[col] > ceiling)]
        outlier_idx.update(col_outliers.index)

    if drop and len(outlier_idx) > 0:
        df = df.drop(index=outlier_idx).copy()

    return df

# Features to drop
FEATURES_TO_DROP = ['Time_of_Day', 'Order_ID', 'Vehicle_Type']

# Drop Irrelevant Features
def select_features(df):

    df = df.copy()
    drop_cols = [c for c in FEATURES_TO_DROP if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    return df


# Column Transformer
def preprocessor():
    num_features = ['Distance_km', 'Preparation_Time_min', 'Courier_Experience_yrs']
    cat_features = ['Traffic_Level', 'Weather']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', num_features),   # no scaling for numeric features
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
        ]
    )
    return preprocessor

# Full Preprocessing Pipeline
def full_preprocess(path, drop_outliers=False):
    df = load_data(path)
    df = clean_missing(df)
    df = handle_outliers(df, drop=drop_outliers)
    df = select_features(df)
    return df
