
import pandas as pd
from pathlib import Path


def merge_weather_energy():

    project_root = Path(__file__).resolve().parents[4]

    energy_path = (
        project_root / "backend" / "data" / "processed"
        / "cleaned_energy_data.csv"
    )

    weather_path = (
        project_root / "backend" / "data" / "raw"
        / "era5_weather_data.csv"
    )

    output_path = (
        project_root / "backend" / "data" / "processed"
        / "energy_weather_dataset.csv"
    )

    # Check input files
    if not energy_path.exists():
        raise FileNotFoundError(
            "Energy dataset not found. Run preprocessing first."
        )

    if not weather_path.exists():
        raise FileNotFoundError(
            "ERA5 dataset not found. Run fetch_era5_weather.py first."
        )

    # Load datasets
    energy_df = pd.read_csv(energy_path)
    weather_df = pd.read_csv(weather_path)

    # Standardise timestamps
    energy_df["timestamp"] = pd.to_datetime(
        energy_df["timestamp"], utc=True
    )

    weather_df["timestamp"] = pd.to_datetime(
        weather_df["timestamp"], utc=True
    )

    # Check for duplicate timestamps
    if energy_df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps in energy dataset.")

    if weather_df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps in weather dataset.")

    # Merge datasets using matching timestamps
    merged_df = pd.merge(
        energy_df,
        weather_df,
        on="timestamp",
        how="left",
        validate="one_to_one"
    )

    # Check weather data availability
    weather_columns = [
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "snowfall",
        "cloud_cover",
        "shortwave_radiation"
    ]

    missing_count = merged_df[weather_columns].isnull().any(axis=1).sum()

    print("Energy records:", len(energy_df))
    print("Weather records:", len(weather_df))
    print("Merged records:", len(merged_df))
    print("Records without complete weather data:", missing_count)

    # Save merged dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(output_path, index=False)

    print("\nEnergy and weather integration completed!")
    print("Output:", output_path)

    print("\nMerged dataset columns:")
    print(merged_df.columns.tolist())

    print("\nFirst five records:")
    print(merged_df.head())


if __name__ == "__main__":
    merge_weather_energy()
