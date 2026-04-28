import pandas as pd

df = pd.read_csv("data/Housing.csv")

# Convert types
df["price"] = df["price"].astype(float)

# Save cleaned version
df.to_csv("data/houses_clean.csv", index=False)

print("Data Shape:", df.shape)
print(df.head())