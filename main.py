import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from src.clean_data import clean_data
from src.feature_engineering import create_review_features
from src.model import train_models
from src.hyperparameter_tuning import tune_models
from src.final_eval import model_scores

raw = pd.read_csv("data/listings.csv")
data = clean_data(raw.copy())




'''
In which the review data is read
'''
# clean_data drops the id column, but we need it to merge the review features.
# We add it back (aligned by row index) and drop it again before training.
data["id"] = raw["id"]

print(data.shape)


reviews = pd.read_csv("data/reviews.csv")
print("Reviews shape:", reviews.shape)




listing_reviews = create_review_features(reviews)



print("\nAggregated review activity per listing:")
print(listing_reviews.describe().round(2))



data = data.merge(listing_reviews, on="id", how="left")

data["review_count"]      = data["review_count"].fillna(0)
data["days_since_review"] = data["days_since_review"].fillna(9999)
data["listing_age_days"]  = data["listing_age_days"].fillna(0)
data["reviews_per_day"]   = data["reviews_per_day"].fillna(0)




(
    X_train,
    X_test,
    y_train,
    y_test,
    model_rf,
    pred_rf,
    model_gb,
    pred_gb
) = train_models(data)

X = data.drop(columns=["price", "id"])
y = data["price"]


rf_search, gb_search = tune_models(
    X_train,
    y_train
)





comparison = pd.DataFrame({
    "Random Forest": model_scores(
    model_rf,
    pred_rf,
    X_train,
    X_test,
    y_train,
    y_test
    ),"Gradient Boosting": model_scores(
    model_gb,
    pred_gb,
    X_train,
    X_test,
    y_train,
    y_test
    ),
})
print(comparison.round(4))
