
import pandas as pd
from pathlib import Path

INPUT_PATH = Path(
    "backend/data/processed/anomaly_detection_results.csv"
)

OUTPUT_PATH = Path(
    "backend/data/processed/energy_recommendations.csv"
)

df = pd.read_csv(INPUT_PATH)

if "anomaly_prediction" not in df.columns:
    raise ValueError("Run anomaly detection before generating recommendations.")

anomalies = df[df["anomaly_prediction"] == 1].copy()

recommendations = []

for _, row in anomalies.iterrows():
    suggestions = []

    if "lighting_kwh" in df.columns:
        if row["lighting_kwh"] > df["lighting_kwh"].quantile(0.90):
            suggestions.append(
                "Check lighting in unoccupied areas and switch off unnecessary lights."
            )

    if "heating_kwh" in df.columns:
        if row["heating_kwh"] > df["heating_kwh"].quantile(0.90):
            suggestions.append(
                "Inspect heating controls, insulation and thermostat settings."
            )

    if "lab_kwh" in df.columns:
        if row["lab_kwh"] > df["lab_kwh"].quantile(0.90):
            suggestions.append(
                "Review laboratory equipment schedules where operationally safe."
            )

    if not suggestions:
        suggestions.append(
            "Review equipment readings and operating schedules to identify the cause."
        )

    recommendations.append({
        "timestamp": row.get("timestamp", ""),
        "total_energy_kwh": row.get("total_energy_kwh", None),
        "recommendation": " ".join(suggestions),
        "review_required": True
    })

result = pd.DataFrame(recommendations)
result.to_csv(OUTPUT_PATH, index=False)

print("ENERGY RECOMMENDATION MODULE")
print("Anomalies reviewed:", len(anomalies))
print("Recommendations generated:", len(result))
print("Saved to:", OUTPUT_PATH)

if not result.empty:
    print("\nSample recommendations:")
    print(result.head(5).to_string(index=False))
else:
    print("No anomalies detected. No recommendations generated.")
