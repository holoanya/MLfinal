# model_training.py

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.metrics import mean_absolute_error, r2_score


def train_models(data):

    X = data.drop(columns=["price", "id"])
    y = data["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    print("X shape:", X.shape)
    print("Train:", X_train.shape, " Test:", X_test.shape)

    # ----------------------------
    # Random Forest
    # ----------------------------

    model_rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=5,
        random_state=42,
    )

    model_rf.fit(X_train, y_train)
    pred_rf = model_rf.predict(X_test)

    imp = pd.Series(
        model_rf.feature_importances_,
        index=X.columns,
    )

    print("\nRandom Forest")
    print(imp.sort_values(ascending=False).head(15))

    print("MAE:", mean_absolute_error(y_test, pred_rf))
    print("R2:", r2_score(y_test, pred_rf))

    mape_rf = np.mean(
        np.abs((y_test - pred_rf) / y_test)
    ) * 100

    print(f"MAPE: {mape_rf:.2f}%")
    print("Train R2:", model_rf.score(X_train, y_train))
    print("Test R2:", model_rf.score(X_test, y_test))

    eval_df = pd.DataFrame(
        {
            "true": y_test,
            "pred": pred_rf,
        }
    )

    eval_df["error"] = abs(
        eval_df["true"] - eval_df["pred"]
    )

    print(
        eval_df.groupby(
            pd.cut(
                eval_df["true"],
                bins=[0, 200, 500, 1000, 2000, 5000, np.inf],
            )
        )["error"].mean()
    )

    # ----------------------------
    # Gradient Boosting
    # ----------------------------

    model_gb = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
    )

    model_gb.fit(X_train, y_train)
    pred_gb = model_gb.predict(X_test)

    print("\nGradient Boosting")
    print("MAE:", mean_absolute_error(y_test, pred_gb))
    print("R2:", r2_score(y_test, pred_gb))

    mape_gb = np.mean(
        np.abs((y_test - pred_gb) / y_test)
    ) * 100

    print(f"MAPE: {mape_gb:.2f}%")
    print("Train R2:", model_gb.score(X_train, y_train))
    print("Test R2:", model_gb.score(X_test, y_test))


    return (
        X_train,
        X_test,
        y_train,
        y_test,
        model_rf,
        pred_rf,
        model_gb,
        pred_gb
    )
