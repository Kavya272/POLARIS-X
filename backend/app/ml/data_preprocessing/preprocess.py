
import pandas as pd
from pathlib import Path


def preprocess_energy_data():
    # Locate the project directory
    project_root = Path(__file__).resolve().parents[4]

    # Input and output files
    input_file = (
        project_root / "backend" / "data" / "raw"
        / "polar_station_energy.csv"
    )

    output_file = (
        project_root / "backend" / "data" / "processed"
        / "cleaned_energy_data.csv"
    )

    # Load dataset
    df = pd.read_csv(input_file)

    print("Original dataset shape:", df.shape)

    # Convert timestamp into datetime format
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Remove duplicate records
    df = df.drop_duplicates()

    # Handle missing values
    numeric_columns = df.select_dtypes(include="number").columns
    df[numeric_columns] = df[numeric_columns].fillna(
        df[numeric_columns].median()
    )

    # Extract useful time-based features
    df["hour"] = df["timestamp"].dt.hour
    df["day"] = df["timestamp"].dt.day
    df["month"] = df["timestamp"].dt.month
    df["day_of_week"] = df["timestamp"].dt.dayofweek

    # Sort records chronologically
    df = df.sort_values("timestamp")

    # Save processed dataset
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    print("\nPreprocessing completed successfully!")
    print("Processed dataset shape:", df.shape)
    print("Saved to:", output_file)
    print("\nFirst five rows:")
    print(df.head())


if __name__ == "__main__":
    preprocess_energy_data()
