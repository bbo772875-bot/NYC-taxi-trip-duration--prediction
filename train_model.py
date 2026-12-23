"""
AI-ML-042: NYC Taxi Trip Duration Prediction
Run: python train_model.py
The script reads train.csv from the same folder, cleans it, trains two regressors,
prints metrics, and saves fitted pipelines to models.pkl.
"""
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

DATA_FILE = "train.csv"
df = pd.read_csv(DATA_FILE)
df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce")
numeric = ["passenger_count","pickup_longitude","pickup_latitude",
           "dropoff_longitude","dropoff_latitude","trip_duration"]
for col in numeric:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["pickup_datetime"] + numeric + ["vendor_id","store_and_fwd_flag"])
df = df[
    df["trip_duration"].between(60,1800) &
    df["passenger_count"].between(1,6) &
    df["pickup_longitude"].between(-74.5,-72.8) &
    df["dropoff_longitude"].between(-74.5,-72.8) &
    df["pickup_latitude"].between(40.3,41.2) &
    df["dropoff_latitude"].between(40.3,41.2)
].copy()

p = df["pickup_datetime"]
df["hour_of_day"] = p.dt.hour
df["day_of_week"] = p.dt.dayofweek
df["month"] = p.dt.month
df["day_of_year"] = p.dt.dayofyear
lat1, lat2 = np.radians(df["pickup_latitude"]), np.radians(df["dropoff_latitude"])
dlat = lat2-lat1
dlon = np.radians(df["dropoff_longitude"]-df["pickup_longitude"])
a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
df["haversine_distance_km"] = 6371*2*np.arcsin(np.sqrt(np.clip(a,0,1)))

# speed_kmh and trip_duration_min are target-derived descriptive fields;
# they are deliberately excluded from model inputs to avoid target leakage.
features = ["vendor_id","store_and_fwd_flag","passenger_count",
 "pickup_longitude","pickup_latitude","dropoff_longitude","dropoff_latitude",
 "hour_of_day","day_of_week","month","day_of_year","haversine_distance_km"]
target = "trip_duration"
sample_n = min(250000, len(df))
df = df.sample(n=sample_n, random_state=42)
df["duration_bin"] = pd.qcut(df[target], q=10, labels=False, duplicates="drop")
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df[target], test_size=0.20, random_state=42,
    stratify=df["duration_bin"])

cat = ["vendor_id","store_and_fwd_flag"]
num = [c for c in features if c not in cat]
tree_prep = ColumnTransformer([
    ("cat",OneHotEncoder(handle_unknown="ignore"),cat),
    ("num","passthrough",num)])
ridge_prep = ColumnTransformer([
    ("cat",OneHotEncoder(handle_unknown="ignore"),cat),
    ("num",StandardScaler(),num)])
tree = Pipeline([("preprocess",tree_prep),
    ("model",DecisionTreeRegressor(max_depth=10,min_samples_split=5,
                                   min_samples_leaf=2,random_state=42))])
ridge = Pipeline([("preprocess",ridge_prep),
    ("model",Ridge(alpha=1.0,solver="auto",max_iter=1000))])
tree.fit(X_train,y_train)
ridge.fit(X_train,y_train)

def evaluate(model, X, y):
    pred = model.predict(X)
    return {"R2": float(r2_score(y,pred)),
            "RMSE_seconds": float(np.sqrt(mean_squared_error(y,pred))),
            "MAE_seconds": float(mean_absolute_error(y,pred))}
results = {"decision_tree":evaluate(tree,X_test,y_test),
           "ridge":evaluate(ridge,X_test,y_test)}
print("Clean rows:",len(df),"Train:",len(X_train),"Test:",len(X_test))
print(results)
with open("models.pkl","wb") as f:
    pickle.dump({"decision_tree":tree,"ridge":ridge,"features":features,
                 "metrics":results},f)
