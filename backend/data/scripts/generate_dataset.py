
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible sample data
np.random.seed(42)

# Generate 180 days of hourly records
hours = 180 * 24
timestamps = pd.date_range(
    start="2026-01-01",
    periods=hours,
    freq="h"
)

# Weather and station conditions
temperature = np.random.normal(-15, 7, hours)
temperature = np.clip(temperature, -45, 5)

occupancy = np.random.randint(5, 31, hours)

# Equipment consumption (kWh per hour)
heating_kwh = (
    18 + (abs(temperature) * 0.9)
    + np.random.normal(0, 3, hours)
)

lighting_kwh = np.where(
    (timestamps.hour >= 6) & (timestamps.hour <= 20),
    8,
    4
) + np.random.normal(0, 1, hours)

lab_kwh = np.where(
    (timestamps.hour >= 8) & (timestamps.hour <= 18),
    20,
    8
) + np.random.normal(0, 2, hours)

communication_kwh = (
    5 + np.random.normal(0, 0.7, hours)
)

# Ensure consumption is non-negative
heating_kwh = np.maximum(heating_kwh, 0)
lighting_kwh = np.maximum(lighting_kwh, 0)
lab_kwh = np.maximum(lab_kwh, 0)
communication_kwh = np.maximum(communication_kwh, 0)

# Total energy consumption
total_energy_kwh = (
    heating_kwh
    + lighting_kwh
    + lab_kwh
    + communication_kwh
)

# Add a few simulated abnormal consumption events
anomaly_flag = np.zeros(hours, dtype=int)

anomaly_indices = np.random.choice(
    hours, size=30, replace=False
)

lighting_kwh[anomaly_indices] *= 2.5
anomaly_flag[anomaly_indices] = 1

# Recalculate total after anomalies
total_energy_kwh = (
    heating_kwh
    + lighting_kwh
    + lab_kwh
    + communication_kwh
)

# Create dataset
df = pd.DataFrame({
    "timestamp": timestamps,
    "temperature": np.round(temperature, 2),
    "occupancy": occupancy,
    "heating_kwh": np.round(heating_kwh, 2),
    "lighting_kwh": np.round(lighting_kwh, 2),
    "lab_kwh": np.round(lab_kwh, 2),
    "communication_kwh": np.round(communication_kwh, 2),
    "total_energy_kwh": np.round(total_energy_kwh, 2),
    "anomaly_flag": anomaly_flag
})

# Save dataset
output_path = (
    Path(__file__).resolve().parent.parent
    / "raw"
    / "polar_station_energy.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print("POLARIS-X dataset generated successfully!")
print("Total records:", len(df))
print("Anomalous records:", int(df["anomaly_flag"].sum()))
print("Dataset saved at:", output_path)
print("\nFirst five records:")
print(df.head())
