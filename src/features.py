import pandas as pd

def add_features(df):
    df = df.copy()

    df["area_per_room"] = df["area"] / (df["bedrooms"] + 1)
    df["bath_per_room"] = df["bathrooms"] / (df["bedrooms"] + 1)

    return df