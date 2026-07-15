import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random

def clean_data(data):

    print(data.shape)

    data.head()

    d = data['price'].unique()

    
   

    drop_arrays1 = ["availability_90", "minimum_nights_avg_ntm", "availability_60", "availability_30", "maximum_minimum_nights", "minimum_minimum_nights", "price_quote_total_price", "price_quote_price_per_night", "id", "host_id", "calculated_host_listings_count_private_rooms", "calculated_host_listings_count", "host_profile_id", "estimated_revenue_l365d", "estimated_occupancy_l365d"]
    
 
    for col in drop_arrays1:
        data = data.drop(col, axis=1)       


    # In a previously downloaded listings.csv the price and many more numeric columns were incapsulated in object type cells, making conversion necessary
    mask = ~data["price"].astype(str).str.match(r'^\$\s?\d+(\.\d{2})?$')

    invalid = data.loc[mask, "price"]

   
    data["price"] = (
        data["price"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
    )

    data["price"] = pd.to_numeric(data["price"], errors="coerce")
   

    '''
    Listings oberhalb des 99. Perzentils (≈4619) wurden als Ausreißer entfernen    
    Listings above the 99.5th percentile (7455) ignored as statistical outliers
    '''

    print()    

    data = data[data["price"] <= 7455.34800]

    '''

    '''
    invalid = data.loc[data["price"].isna(), "price"] # used for estimating invalid samples
    

    missing_pct = data.isna().mean() * 100

    data = data.dropna(axis=1, thresh=len(data)*0.2)



    data = data.dropna(subset=["price"])
    
    '''
    Conversion of string type to numerically processable data
    '''
    data["host_is_superhost"] = (
        data["host_is_superhost"]
        .replace({"t": 1, "f": 0})
    )

    data["host_is_superhost"] = pd.to_numeric(
        data["host_is_superhost"],
        errors="coerce"
    )

    data["n_amenities"] = (
        data["amenities"]
        .str.count(",")
        .fillna(0)
        + 1
    )
    data["host_total_time"] = (12 * data["hosts_time_as_host_years"] + data["hosts_time_as_host_months"])
    data = data.drop('hosts_time_as_host_years', axis=1)
    data = data.drop('hosts_time_as_host_months', axis=1)

    bool_cols = [
        "host_is_superhost",
        "host_has_profile_pic",
        "host_identity_verified",
        "has_availability",
    ]

    for col in bool_cols:
        data[col] = (
        data[col]
        .replace({"t": 1, "f": 0})
        )

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    ob_cols1 = ["host_listings_count", "accommodates", "bathrooms", "minimum_nights", "maximum_nights", "maximum_maximum_nights", "maximum_nights_avg_ntm", "number_of_reviews", "number_of_reviews_ltm", "review_scores_rating", "bedrooms", "beds", "latitude", "longitude"]

    for col in ob_cols1:
         data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )



    data["host_identity_verified"] = data["host_identity_verified"].replace({"t" : 1,"f": 0}).astype("float")
    data["host_has_profile_pic"] = data["host_has_profile_pic"].replace({"t" : 1,"f": 0}).astype("float")

    data["has_availability"] = data["has_availability"].replace({"t" : 1,"f": 0}).astype("float")



    # 22.283, 114.1585 -- latitude and longditute, for Haversine formula calculation


    '''
    Using geospatial data for price estimation, distance to city/real estate center


    '''
    CENTER_LAT = 22.283
    CENTER_LON = 114.1585

    R = 6371  # Erdradius  

    lat1 = np.radians(data["latitude"])
    lon1 = np.radians(data["longitude"])
    lat2 = np.radians(CENTER_LAT)
    lon2 = np.radians(CENTER_LON)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )

    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    data["distance_to_center"] = R * c
    
    '''
    One hot encoding für neighbourhood_cleansed, property_type, room type
    pd.get_dummies()
    '''

    
    valid = [
    "Entire home/apt",
    "Private room",
    "Shared room",
    "Hotel room"
    ]
    
    data = data[data["room_type"].isin(valid)]

    data = pd.get_dummies(
        data,
        columns=["room_type"],
        drop_first=True
    )

    
    data = pd.get_dummies(
        data,
        columns=["neighbourhood_cleansed"],
        drop_first=True
    )
    
    
    data = pd.get_dummies(
        data,
        columns=["property_type"],
        drop_first=True
    )

    # Applying the len(data.columns) before and after one-hot encoding show a more than doubling
    
    
    
    # seed
    random.seed(42)
   
    '''
    host_response_time non existence

    '''


    data = data.drop("bathrooms_text", axis=1)
    drop_list1 = data.select_dtypes(include="object").columns.tolist()
    for i in drop_list1:
        data = data.drop(columns=[i])

  

    drop_list1 = data.select_dtypes(include="object").columns.tolist()
    for i in drop_list1:
        data.drop(columns=[i])


    print()


    for col in data.columns:
        data[col] = data[col].fillna(data[col].median())
    

    return data
    
    

#data = pd.read_csv('listings.csv')
#clean_data(data)
    
