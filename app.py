from flask import Flask, render_template, request, send_file, flash
import pandas as pd
import numpy as np
import pickle, io, csv
from datetime import datetime

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

with open("models.pkl","rb") as f:
    saved = pickle.load(f)
MODELS = {"Decision Tree": saved["decision_tree"], "Ridge Regression": saved["ridge"]}
FEATURES = saved["features"]

def make_features(row):
    pickup = pd.to_datetime(row["pickup_datetime"])
    lat1, lat2 = np.radians(float(row["pickup_latitude"])), np.radians(float(row["dropoff_latitude"]))
    dlat = lat2-lat1
    dlon = np.radians(float(row["dropoff_longitude"])-float(row["pickup_longitude"]))
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    distance = 6371*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
    return {
        "vendor_id": str(row.get("vendor_id","2")),
        "store_and_fwd_flag": str(row.get("store_and_fwd_flag","N")),
        "passenger_count": int(row["passenger_count"]),
        "pickup_longitude": float(row["pickup_longitude"]),
        "pickup_latitude": float(row["pickup_latitude"]),
        "dropoff_longitude": float(row["dropoff_longitude"]),
        "dropoff_latitude": float(row["dropoff_latitude"]),
        "hour_of_day": pickup.hour,
        "day_of_week": pickup.dayofweek,
        "month": pickup.month,
        "day_of_year": pickup.dayofyear,
        "haversine_distance_km": float(distance)
    }

@app.route("/", methods=["GET","POST"])
def index():
    prediction = None
    if request.method == "POST":
        try:
            row = make_features(request.form)
            model_name = request.form.get("model","Decision Tree")
            seconds = max(0, float(MODELS[model_name].predict(pd.DataFrame([row])[FEATURES])[0]))
            prediction = {"model":model_name,"seconds":round(seconds,1),
                          "minutes":round(seconds/60,2)}
        except Exception as e:
            flash("Please check the entered values. " + str(e))
    return render_template("index.html", prediction=prediction)

@app.route("/batch", methods=["POST"])
def batch():
    uploaded = request.files.get("file")
    model_name = request.form.get("model","Decision Tree")
    if not uploaded or not uploaded.filename.lower().endswith(".csv"):
        flash("Please upload a CSV file.")
        return render_template("index.html", prediction=None)
    try:
        data = pd.read_csv(uploaded)
        required = ["pickup_datetime","passenger_count","pickup_longitude",
                    "pickup_latitude","dropoff_longitude","dropoff_latitude"]
        missing = [c for c in required if c not in data.columns]
        if missing:
            raise ValueError("Missing columns: " + ", ".join(missing))
        rows = [make_features(r) for r in data.to_dict(orient="records")]
        X = pd.DataFrame(rows)[FEATURES]
        data["predicted_duration_seconds"] = MODELS[model_name].predict(X)
        data["predicted_duration_minutes"] = data["predicted_duration_seconds"]/60
        output = io.BytesIO(data.to_csv(index=False).encode("utf-8"))
        output.seek(0)
        return send_file(output,mimetype="text/csv",as_attachment=True,
                         download_name="taxi_predictions.csv")
    except Exception as e:
        flash("Batch prediction failed: " + str(e))
        return render_template("index.html", prediction=None)

if __name__ == "__main__":
    app.run(debug=True)
