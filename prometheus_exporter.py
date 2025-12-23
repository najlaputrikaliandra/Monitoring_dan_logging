from prometheus_client import start_http_server, Counter, Gauge
from flask import Flask, request, jsonify
import psutil
import time
import requests
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# 1. Request count
REQUEST_COUNT = Counter("request_count", "Total inference request diterima exporter")

# 2. Average latency
REQUEST_LATENCY_AVG = Gauge("request_latency_avg_seconds", "Rata-rata latency inferensi detik")

# 3. CPU usage
CPU_USAGE = Gauge("cpu_usage_percent", "CPU usage exporter host (%)")

# 4. RAM usage
RAM_USAGE = Gauge("ram_usage_percent", "RAM usage exporter host (%)")

# 5. Disk usage
DISK_USAGE = Gauge("disk_usage_percent", "Disk usage root (%)")

# 6. SLA breach count
SLA_BREACH = Counter("sla_breach_count", "Jumlah request lambat > 1 detik")

# 7. Error count
ERROR_COUNT = Counter("error_count", "Total error selama inferensi")

# 8. Payload size
PAYLOAD_SIZE = Gauge("payload_size_bytes", "Ukuran payload request terakhir (bytes)")

# 9. Model accuracy
MODEL_ACCURACY = Gauge("model_accuracy", "Akurasi runtime model")

# 10. Model F1 score
MODEL_F1 = Gauge("model_f1_score", "F1-score runtime model")

# 11. Model precision
MODEL_PRECISION = Gauge("model_precision", "Precision runtime model")

# 12. Model recall
MODEL_RECALL = Gauge("model_recall", "Recall runtime model")

# Runtime tracking metrics
CORRECT_PRED = Counter("correct_predictions", "Total prediksi benar")
TOTAL_PRED = Counter("total_predictions", "Total prediksi dengan label")

# Store lists for cumulative metrics
y_true_history = []
y_pred_history = []

# Latency tracking
total_latency = 0.0
latency_count = 0

# =========================
# FLASK APP
# =========================
app = Flask(__name__)

# MLflow model serving (tanpa MLServer) menggunakan endpoint /invocations
MLFLOW_MODEL_URL = "http://model-service:8080/invocations"

# Feature columns for Sleep Disorder model (from dataset)
FEATURE_COLUMNS = [
    'age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal'
]


def update_system_metrics():
    """Update system resource metrics"""
    CPU_USAGE.set(psutil.cpu_percent(interval=None))
    RAM_USAGE.set(psutil.virtual_memory().percent)
    try:
        DISK_USAGE.set(psutil.disk_usage("/").percent)
    except:
        DISK_USAGE.set(psutil.disk_usage("C:\\").percent)


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "dashboard": "aqul15"})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Prediction endpoint that forwards to MLflow model and records metrics.
    
    Expected input format:
    {
        "data": [[feature_values...]],  # Shape: [n_samples, 12]
        "label": [optional_true_labels]  # For runtime evaluation
    }
    """
    global total_latency, latency_count

    try:
        input_json = request.get_json()
        payload_bytes = len(request.data)
        PAYLOAD_SIZE.set(payload_bytes)

        REQUEST_COUNT.inc()
        start_time = time.time()

        # Prepare MLflow model serving request format (dataframe_split)
        data = input_json.get("data", [])
        
        # MLflow standard serving format
        mlflow_payload = {
            "dataframe_split": {
                "columns": FEATURE_COLUMNS,
                "data": data
            }
        }

        model_response = requests.post(
            MLFLOW_MODEL_URL,
            json=mlflow_payload,
            headers={"Content-Type": "application/json"},
            timeout=30
        )

        latency = time.time() - start_time

        # Update average latency
        total_latency += latency
        latency_count += 1
        avg_latency = total_latency / latency_count
        REQUEST_LATENCY_AVG.set(avg_latency)

        if latency > 1:
            SLA_BREACH.inc()

        if model_response.status_code != 200:
            ERROR_COUNT.inc()
            return jsonify({
                "error": "Model service error",
                "details": model_response.text
            }), 500

        # Parse MLflow response - returns {"predictions": [...]}
        result = model_response.json()
        predictions = result.get("predictions", [])

        # Runtime evaluation if labels provided
        if "label" in input_json:
            y_true = [int(x) for x in input_json["label"]]
            y_pred = []
            for p in predictions:
                if isinstance(p, (int, float)):
                    y_pred.append(int(p))
                else:
                    # kalau string numeric
                    y_pred.append(int(float(p)))

            for t, p in zip(y_true, y_pred):
                TOTAL_PRED.inc()
                y_true_history.append(t)
                y_pred_history.append(p)
                if t == p:
                    CORRECT_PRED.inc()

            if len(set(y_true_history)) > 1:
                MODEL_ACCURACY.set(accuracy_score(y_true_history, y_pred_history))
                MODEL_PRECISION.set(precision_score(y_true_history, y_pred_history, average="macro", zero_division=0))
                MODEL_RECALL.set(recall_score(y_true_history, y_pred_history, average="macro", zero_division=0))
                MODEL_F1.set(f1_score(y_true_history, y_pred_history, average="macro", zero_division=0))

        update_system_metrics()

        return jsonify({
            "predictions": predictions,
            "latency": latency,
            "payload_bytes": payload_bytes
        })

    except Exception as e:
        ERROR_COUNT.inc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("=" * 50)
    print(" Prometheus Exporter - Sleep Disorder Model")
    print(" Dashboard: aqul15")
    print("=" * 50)
    print(" Model endpoint: /invocations (MLflow standard)")
    print(" Prometheus metrics: http://localhost:8000")
    print(" Prediction endpoint: http://localhost:5001/predict")
    print("=" * 50)
    
    # Initialize Gauge metrics
    REQUEST_LATENCY_AVG.set(0)
    PAYLOAD_SIZE.set(0)
    MODEL_ACCURACY.set(0)
    MODEL_F1.set(0)
    MODEL_PRECISION.set(0)
    MODEL_RECALL.set(0)
    update_system_metrics()
    
    print(" ✓ Gauge metrics initialized")
    print(" ℹ Counter metrics appear after first increment")
    
    # Start Prometheus metrics server on port 8000
    start_http_server(8000)
    
    # Start Flask app on port 5001
    app.run(host="0.0.0.0", port=5001)