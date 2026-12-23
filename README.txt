AI-ML-042 NYC Taxi Trip Duration Prediction

Files:
- train_model.py: cleans the supplied train.csv and trains Decision Tree and Ridge Regression.
- app.py: Flask app for single and batch predictions.
- templates/index.html: responsive user interface.
- models.pkl: fitted model pipelines from this project run.
- requirements.txt: Python dependencies.

Setup:
1. Copy train.csv into this Source_Code folder.
2. Open terminal in this folder.
3. Install dependencies: python -m pip install -r requirements.txt
4. Train models: python train_model.py
5. Start app: python app.py
6. Open http://127.0.0.1:5000

Batch CSV must contain pickup_datetime, passenger_count, pickup_longitude,
pickup_latitude, dropoff_longitude and dropoff_latitude. Optional columns
vendor_id and store_and_fwd_flag default to 2 and N.

The fitted model was trained on a reproducible random sample of 250,000 valid
records (200,000 train / 50,000 test) after filtering the full dataset.
