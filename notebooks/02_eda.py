import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("data/houses_clean.csv")

# Log transform
df["log_price"] = np.log1p(df["price"])

# Remove outliers
df = df[df["area"] < df["area"].quantile(0.99)]

df.to_csv("data/houses_final.csv", index=False)

print(df.describe())