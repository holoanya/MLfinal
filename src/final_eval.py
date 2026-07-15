from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np


def model_scores(model, pred, X_train, X_test, y_train, y_test):
    train_r2 = model.score(X_train, y_train)
    test_r2 = r2_score(y_test, pred)
    return {
        "Train R2": train_r2,
        "Test R2": test_r2,
        "Train-Test Diff": train_r2 - test_r2,
        "MAE": mean_absolute_error(y_test, pred),
        "MAPE (%)": np.mean(np.abs((y_test - pred) / y_test)) * 100,
    }
