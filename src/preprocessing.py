"""Reusable feature engineering and preprocessing for tornado damage prediction."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

metro_anchors = {
    'New York': (40.71, -74.01),
    'Los Angeles': (34.05, -118.24),
    'Chicago': (41.88, -87.63),
    'Houston': (29.76, -95.37),
    'Dallas': (32.78, -96.80),
    'Atlanta': (33.75, -84.39),
    'Miami': (25.76, -80.19),
    'Phoenix': (33.45, -112.07),
    'Denver': (39.74, -104.99),
    'Seattle': (47.61, -122.33),
    'Minneapolis': (44.98, -93.27),
    'Kansas City': (39.10, -94.58),
    'Oklahoma City': (35.47, -97.52),
    'Tulsa': (36.15, -95.99),
    'St Louis': (38.63, -90.20),
    'Memphis': (35.15, -90.05),
    'Nashville': (36.16, -86.78),
    'New Orleans': (29.95, -90.07),
    'Birmingham': (33.52, -86.80),
    'Charlotte': (35.23, -80.84),
    'Washington DC': (38.91, -77.04),
    'Boston': (42.36, -71.06),
    'Detroit': (42.33, -83.05),
    'San Francisco': (37.77, -122.42),
    'Portland': (45.52, -122.68),
    'Anchorage': (61.22, -149.90),
    'Honolulu': (21.31, -157.86),
    'San Juan': (18.47, -66.11)
}

def distance_to_metro(lat, lon):

    lat = np.radians(lat)
    lon = np.radians(lon)

    distances = []

    for city_lat, city_lon in metro_anchors.values():

        city_lat = np.radians(city_lat)
        city_lon = np.radians(city_lon)

        a = (
            np.sin((city_lat - lat) / 2)**2
            + np.cos(lat) * np.cos(city_lat)
            * np.sin((city_lon - lon) / 2)**2
        )

        distance = 6371 * 2 * np.arcsin(
            np.sqrt(np.clip(a, 0, 1))
        )

        distances.append(distance)

    return pd.concat(distances, axis=1).min(axis=1)

valid_ranges = {
    'YEAR': (2007, 2024),
    'BEGIN_HOUR': (0, 23),
    'BEGIN_LAT': (-90, 90),
    'BEGIN_LON': (-180, 180)
}

def engineer_features(raw, exposure_column=None):
    base_features = ["YEAR", "MONTH_NAME", "BEGIN_HOUR", "STATE", "WFO", "BEGIN_LAT", "BEGIN_LON"]
    if exposure_column is not None:
        base_features.append(exposure_column)

    x = raw[base_features].copy()
    for col in valid_ranges:
        low, high = valid_ranges[col]

        x[col] = pd.to_numeric(x[col], errors='coerce')
        x[col] = x[col].where(x[col].between(low, high))
    x['HOUR_SIN'] = np.sin(2 * np.pi * x['BEGIN_HOUR'] / 24)
    x['HOUR_COS'] = np.cos(2 * np.pi * x['BEGIN_HOUR'] / 24)

    x = x.drop(columns=['BEGIN_HOUR'])
    if exposure_column is None:
        x['DIST_TO_REFERENCE_METRO_KM'] = distance_to_metro(
            x['BEGIN_LAT'], x['BEGIN_LON']
        )
    else:
        x[exposure_column] = pd.to_numeric(
            x[exposure_column], errors='coerce'
        )
    for col in ['MONTH_NAME', 'STATE', 'WFO']:
        x[col] = x[col].str.strip().str.upper()
        x[col] = x[col].replace('', np.nan)
        x[col] = x[col].astype(object).where(
            x[col].notna(), np.nan
        )

    return x

def build_preprocessor(X_train):
    """Construct the same unfitted transformer used within each CV fold."""
    numeric_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(
            handle_unknown='ignore',
            sparse_output=False
        ))
    ])
    cat_features = ['MONTH_NAME', 'STATE', 'WFO']

    num_features = X_train.select_dtypes(
        include='number'
    ).columns.tolist()
    preprocessor = ColumnTransformer([
        ('numeric', numeric_pipeline, num_features),
        ('categorical', categorical_pipeline, cat_features)
    ])
    return preprocessor
