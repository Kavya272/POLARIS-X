
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Model evaluation results
# Update these values with the actual test results
# printed by your training scripts.

results = {
    "Model": ["Random Forest", "XGBoost"],
    "MAE": [3.349, None],
    "RMSE": [4.180, None],
    "R2": [0.840, None]
}

df = pd.DataFrame(results)

print("\nPOLARIS-X MODEL COMPARISON")
print(df.to_string(index=False))

# Save comparison results
output_dir = Path("backend/data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(output_dir / "model_comparison.csv", index=False)

# Plot metrics with available values
metrics = ["MAE", "RMSE", "R2"]

for metric in metrics:
    valid = df.dropna(subset=[metric])

    if not valid.empty:
        plt.figure(figsize=(7, 4))
        plt.bar(valid["Model"], valid[metric])
        plt.title(f"Model Comparison - {metric}")
        plt.ylabel(metric)
        plt.tight_layout()
        plt.savefig(output_dir / f"{metric.lower()}_comparison.png")
        plt.close()

print("\nComparison files saved in backend/data/processed/")
