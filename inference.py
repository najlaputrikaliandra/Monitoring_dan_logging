import requests
import time
import argparse
import pandas as pd
import joblib
import random

# Configuration
EXPORTER_URL = "http://localhost:5001"
CSV_PATH = "data_testing.csv"
PREPROCESSOR_PATH = "scaler.pkl"

# Load preprocessing tools
preprocessor = joblib.load(PREPROCESSOR_PATH)

# Read CSV data
df = pd.read_csv(CSV_PATH)

# Feature columns (SESUIAI DATASET)
feature_columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

# Label column (numerik 0 / 1)
label_column = "target"
y = df[label_column].astype(int).tolist()

# Prepare feature matrix
X = df[feature_columns].copy()

# Standard scaling (HANYA NUMERIK)
numerical_cols = X.select_dtypes(include=["number"]).columns
X[numerical_cols] = preprocessor.transform(X[numerical_cols])

# Convert to list for inference
X_list = X.values.tolist()

print(f"Total data untuk inferensi: {len(X_list)}")

# Send prediction request
for i in range(len(X_list)):
    data_row = [float(x) for x in X_list[i]]
    label_int = int(y[i])

    payload = {
        "data": [data_row],
        "label": [label_int]
    }

    response = requests.post(EXPORTER_URL + "/predict", json=payload)

    if response.status_code == 200:
        result = response.json()
        print(f"\n=== Row {i+1} ===")
        print(f"True Label: {label_int}")
        print(f"Prediction: {result['predictions']}")
        print(f"Latency: {result['latency']}")
    else:
        print(f"\nError row {i+1}: {response.text}")
        print(f"Payload: {payload}")