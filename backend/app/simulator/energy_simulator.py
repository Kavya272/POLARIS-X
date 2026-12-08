
import pandas as pd
from pathlib import Path

DATA_PATH = Path(
    "backend/data/processed/cleaned_energy_data.csv"
)

OUTPUT_PATH = Path(
    "backend/data/processed/simulation_results.csv"
)

df = pd.read_csv(DATA_PATH)

# Calculate average energy consumption
baseline = {
    "heating_kwh": df["heating_kwh"].mean(),
    "lighting_kwh": df["lighting_kwh"].mean(),
    "lab_kwh": df["lab_kwh"].mean(),
    "communication_kwh": df["communication_kwh"].mean()
}

# Example scenario:
# Reduce flexible lighting usage by 20%.
# Critical heating and communication remain unchanged.
scenario = {
    "heating_kwh": 1.0,
    "lighting_kwh": 0.80,
    "lab_kwh": 1.0,
    "communication_kwh": 1.0
}

baseline_total = sum(baseline.values())

simulated_total = sum(
    baseline[key] * scenario[key]
    for key in baseline
)

estimated_saving = baseline_total - simulated_total
saving_percentage = (
    estimated_saving / baseline_total * 100
    if baseline_total > 0 else 0
)

result = pd.DataFrame([
    {
        "scenario": "Baseline",
        "estimated_energy_kwh": round(baseline_total, 2),
        "estimated_saving_kwh": 0,
        "saving_percentage": 0
    },
    {
        "scenario": "Reduce flexible lighting by 20%",
        "estimated_energy_kwh": round(simulated_total, 2),
        "estimated_saving_kwh": round(estimated_saving, 2),
        "saving_percentage": round(saving_percentage, 2)
    }
])

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT_PATH, index=False)

print("\nPOLARIS-X WHAT-IF SIMULATION")
print(result.to_string(index=False))
print("\nResults saved to:", OUTPUT_PATH)
print("\nNote: These are simulated estimates, not measured energy savings.")
print("Heating and communication consumption are kept unchanged.")
