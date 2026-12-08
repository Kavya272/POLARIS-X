
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

# Project paths
DATA_PATH = Path("backend/data/processed/cleaned_energy_data.csv")
MODEL_DIR = Path("backend/models")
OUTPUT_DIR = Path("backend/data/processed")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load preprocessed energy data
df = pd.read_csv(DATA_PATH)

features = [
    "temperature",
    "occupancy",
    "hour",
    "heating_kwh",
    "lighting_kwh",
    "lab_kwh",
    "communication_kwh",
    "total_energy_kwh"
]

# Check required columns
missing = [col for col in features if col not in df.columns]
if missing:
    raise ValueError(f"Missing columns in dataset: {missing}")

X = df[features].fillna(df[features].median())

# Train using the first 80% of chronological records
split_index = int(len(df) * 0.8)
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

model = IsolationForest(
    contamination=0.01,
    random_state=42
)

model.fit(X_train)

# Predict anomalies in the test data
predictions = model.predict(X_test)

# Isolation Forest: -1 = anomaly, 1 = normal
results = df.iloc[split_index:].copy()
results["anomaly_prediction"] = (predictions == -1).astype(int)

# Save model and results
joblib.dump(model, MODEL_DIR / "isolation_forest.pkl")
results.to_csv(OUTPUT_DIR / "anomaly_detection_results.csv", index=False)

print("ISOLATION FOREST ANOMALY DETECTION")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Detected anomalies:", int(results["anomaly_prediction"].sum()))

# Evaluate only when synthetic reference labels are available
if "anomaly_flag" in results.columns:
    print("\nEvaluation against synthetic anomaly labels:")
    print(confusion_matrix(
        results["anomaly_flag"],
        results["anomaly_prediction"]
    ))
    print(classification_report(
        results["anomaly_flag"],
        results["anomaly_prediction"],
        zero_division=0
    ))

print("\nModel saved: backend/models/isolation_forest.pkl")
print("Results saved: backend/data/processed/anomaly_detection_results.csv")
