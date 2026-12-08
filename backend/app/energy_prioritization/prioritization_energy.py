
import pandas as pd
from pathlib import Path

INPUT_PATH = Path(
    "backend/data/processed/cleaned_energy_data.csv"
)

OUTPUT_PATH = Path(
    "backend/data/processed/energy_priority_report.csv"
)

df = pd.read_csv(INPUT_PATH)

# Mission-based priority policy
# These are initial policy settings and should be reviewed
# by station administrators.

priority_policy = {
    "heating_kwh": {
        "priority": "CRITICAL",
        "action": "Protect heating supply to maintain safe indoor temperatures."
    },
    "communication_kwh": {
        "priority": "CRITICAL",
        "action": "Maintain communication and emergency connectivity."
    },
    "lab_kwh": {
        "priority": "HIGH",
        "action": "Review laboratory schedules without interrupting essential experiments."
    },
    "lighting_kwh": {
        "priority": "FLEXIBLE",
        "action": "Review lighting in unoccupied areas and adjust where safe."
    }
}

report = []

for column, policy in priority_policy.items():
    if column not in df.columns:
        print(f"Skipping missing column: {column}")
        continue

    report.append({
        "equipment_category": column.replace("_kwh", "").title(),
        "average_consumption_kwh": round(df[column].mean(), 2),
        "maximum_consumption_kwh": round(df[column].max(), 2),
        "mission_priority": policy["priority"],
        "recommended_action": policy["action"]
    })

result = pd.DataFrame(report)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT_PATH, index=False)

print("\nPOLARIS-X ENERGY PRIORITY REPORT")
print(result.to_string(index=False))
print("\nReport saved to:", OUTPUT_PATH)
print("\nNote: This module provides decision support.")
print("It does not automatically switch off any equipment.")
