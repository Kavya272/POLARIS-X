
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


def detect_anomalies():

    # Locate project directory
    project_root = Path(__file__).resolve().parents[4]

    data_path = (
        project_root / "backend" / "data" / "processed"
        / "cleaned_energy_data.csv"
    )

    model_path = (
        project_root / "backend" / "models"
        / "isolation_forest.pkl"
    )

    results_path = (
        project_root / "backend" / "data" / "processed"
        / "anomaly_detection_results.csv"
    )

    # Load processed dataset
    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Features used for anomaly detection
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

    X = df[features]

    # Keep actual synthetic labels only for evaluation
    actual_labels = df["anomaly_flag"]

    # Chronological training and testing split
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_test = actual_labels.iloc[split_index:]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # Build Isolation Forest model
    model = IsolationForest(
        n_estimators=100,
        contamination=0.01,
        random_state=42
    )

    # Train without using anomaly labels
    model.fit(X_train)

    # Predict test records
    # Isolation Forest: -1 = anomaly, 1 = normal
    test_predictions = model.predict(X_test)

    predicted_labels = (test_predictions == -1).astype(int)

    # Evaluate against synthetic test labels
    precision = precision_score(
        y_test, predicted_labels, zero_division=0
    )

    recall = recall_score(
        y_test, predicted_labels, zero_division=0
    )

    f1 = f1_score(
        y_test, predicted_labels, zero_division=0
    )

    print("\nIsolation Forest Evaluation")
    print("----------------------------")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1 Score:  {f1:.3f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predicted_labels,
        zero_division=0
    ))

    # Detect unusual records across the full dataset
    all_predictions = model.predict(X)
    all_scores = model.decision_function(X)

    results = df.copy()
    results["anomaly_prediction"] = (
        all_predictions == -1
    ).astype(int)

    results["anomaly_score"] = all_scores

    results["status"] = results["anomaly_prediction"].map({
        0: "Normal",
        1: "Anomaly"
    })

    # Save detection results
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)

    # Save trained model
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {"model": model, "features": features},
        model_path
    )

    print("\nAnomaly Detection Summary")
    print("--------------------------")
    print("Total records:", len(results))
    print(
        "Detected anomalies:",
        int(results["anomaly_prediction"].sum())
    )
    print(
        "Results saved at:",
        results_path
    )
    print("Model saved at:", model_path)


if __name__ == "__main__":
    detect_anomalies()
