import pandas as pd

from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)


def tune_models(X_train, y_train):

    rf_param_grid = {
        "n_estimators": [200, 300, 400],
        "max_depth": [10, 20, None],
        "min_samples_leaf": [2, 5],
    }

    gb_param_grid = {
        "n_estimators": [200, 300],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
    }

    # Random Forest
    rf_search = GridSearchCV(
        RandomForestRegressor(
            random_state=42,
            n_jobs=-1
        ),
        rf_param_grid,
        cv=3,
        scoring="r2",
        n_jobs=1
    )

    rf_search.fit(X_train, y_train)

    # Gradient Boosting
    gb_search = GridSearchCV(
        GradientBoostingRegressor(
            random_state=42
        ),
        gb_param_grid,
        cv=3,
        scoring="r2",
        n_jobs=1
    )

    gb_search.fit(X_train, y_train)

    for name, search in [
        ("Random Forest", rf_search),
        ("Gradient Boosting", gb_search),
    ]:

        res = (
            pd.DataFrame(search.cv_results_)
            .sort_values("rank_test_score")
        )

        print(
            f"===== {name}: {len(res)} combinations "
            f"tried (3-fold CV, scoring = R2) ====="
        )

        for _, r in res.iterrows():

            print(
                f"CV R2 = {r['mean_test_score']:.4f} "
                f"(+/- {r['std_test_score']:.4f}) "
                f"{r['params']}"
            )

        print(
            f"-> best: {search.best_params_} "
            f"CV R2 = {search.best_score_:.4f}\n"
        )

    return rf_search, gb_search
