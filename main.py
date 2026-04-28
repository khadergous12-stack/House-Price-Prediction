import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from src.features import add_features
from src.pipeline import preprocessor
from src.evaluate import evaluate
from src.train_baselines import train_models


# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/houses_final.csv")

print("Preview:\n", df.head())


# ---------------- CROSS VALIDATION ----------------
train_models(df)


# ---------------- FEATURE ENGINEERING ----------------
df = add_features(df)


# ---------------- SPLIT ----------------
X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ---------------- MODEL ----------------
model = Pipeline([
    ("pre", preprocessor),
    ("rf", RandomForestRegressor(n_estimators=200, random_state=42))
])


# ---------------- TRAIN ----------------
model.fit(X_train, y_train)


# ---------------- PREDICT ----------------
pred = model.predict(X_test)


# ---------------- EVALUATION (🔥 ALL GRAPHS HERE) ----------------
print("\nFinal Model Performance:")
evaluate(y_test, pred, df)


# ---------------- SAVE MODEL ----------------
joblib.dump(model, "models/model.pkl")

print("\n✅ Model + graphs generated successfully!")