import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, make_scorer

from src.features import add_features
from src.pipeline import preprocessor


# Correct RMSE function (FIXED)
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def train_models(df):

    df = add_features(df)

    X = df.drop("price", axis=1)
    y = df["price"]

    models = {
        "Linear": Pipeline([
            ("pre", preprocessor),
            ("m", LinearRegression())
        ]),
        "Ridge": Pipeline([
            ("pre", preprocessor),
            ("m", Ridge(alpha=5.0))
        ]),
        "Lasso": Pipeline([
            ("pre", preprocessor),
            ("m", Lasso(alpha=0.001, max_iter=10000))
        ]),
        "RF": Pipeline([
            ("pre", preprocessor),
            ("m", RandomForestRegressor(n_estimators=200, random_state=42))
        ])
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    print("\nCross Validation Results:")
    for name, model in models.items():
        scores = cross_val_score(
            model,
            X,
            y,
            cv=kf,
            scoring=make_scorer(rmse, greater_is_better=False)
        )

        print(f"{name} RMSE: {round(-scores.mean(), 2)}")