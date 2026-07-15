import pandas as pd
import numpy as np

def create_review_features(reviews: pd.DataFrame) -> pd.DataFrame:
    """
    Generate review-based features for each listing.

    Features:
    - review_count: Total number of reviews.
    - days_since_review: Days since the most recent review.
    - listing_age_days: Days since the first recorded review.
    - reviews_per_day: Average review frequency over the listing's lifetime.

    Parameters
    ----------
    reviews : pd.DataFrame
        DataFrame containing at least:
        - listing_id
        - date

    Returns
    -------
    pd.DataFrame
        One row per listing with engineered review features.
    """

    reviews = reviews.copy()
    reviews["date"] = pd.to_datetime(reviews["date"], errors="coerce")

    reference_date = pd.Timestamp.today()

    listing_reviews = (
        reviews.groupby("listing_id")["date"]
        .agg(
            review_count="count",
            last_review_date="max",
            first_review_date="min",
        )
        .reset_index()
        .rename(columns={"listing_id": "id"})
    )

    # Days since most recent review (lower = more recently booked)
    listing_reviews["days_since_review"] = (
        reference_date - listing_reviews["last_review_date"]
    ).dt.days

    # Lifetime of the listing based on review history
    listing_reviews["listing_age_days"] = (
        reference_date - listing_reviews["first_review_date"]
    ).dt.days

    # Avoid division by zero for listings with only one review today
    listing_reviews["reviews_per_day"] = (
        listing_reviews["review_count"]
        / listing_reviews["listing_age_days"].clip(lower=1)
    )

    # Replace any remaining invalid values
    listing_reviews["reviews_per_day"] = (
        listing_reviews["reviews_per_day"]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
    )

    # Remove datetime columns before modeling
    listing_reviews = listing_reviews.drop(
        columns=["last_review_date", "first_review_date"]
    )

    return listing_reviews
