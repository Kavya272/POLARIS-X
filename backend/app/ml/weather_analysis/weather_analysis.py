
import pandas as pd
from pathlib import Path


def analyse_weather_energy():

    # Locate project directory
    project_root = Path(__file__).resolve().parents[4]

    input_path = (
        project_root / "backend" / "data" / "processed"
        / "cleaned_energy_data.csv"
    )

    output_path = (
        project_root / "backend" / "data" / "processed"
        / "weather_energy_analysis.csv"
    )

    # Load dataset
    df = pd.read_csv(input_path)

    # Calculate heating degree value using 18.3°C base
    df["heating_degree_value"] = (
        18.3 - df["temperature"]
    ).clip(lower=0)

    # Categorise outdoor temperature
    df["weather_condition"] = pd.cut(
        df["temperature"],
        bins=[-float("inf"), -30, -15, 0, float("inf")],
        labels=[
            "Extremely Cold",
            "Very Cold",
            "Cold",
            "Mild"
        ]
    )

    # Analyse average heating consumption by weather condition
    weather_summary = (
        df.groupby("weather_condition", observed=False)
        .agg(
            average_temperature=("temperature", "mean"),
            average_heating_kwh=("heating_kwh", "mean"),
            average_total_energy_kwh=("total_energy_kwh", "mean"),
            record_count=("temperature", "count")
        )
        .reset_index()
    )

    # Calculate relationship between temperature and heating usage
    correlation = df["temperature"].corr(df["heating_kwh"])

    # Save detailed weather analysis
    df.to_csv(output_path, index=False)

    print("\nPOLARIS-X Weather Analysis")
    print("--------------------------")

    print("\nTemperature and Heating Correlation:")
    print(round(correlation, 3))

    print("\nWeather Condition Summary:")
    print(weather_summary.to_string(index=False))

    print("\nWeather analysis completed successfully!")
    print("Total records analysed:", len(df))
    print("Saved at:", output_path)


if __name__ == "__main__":
    analyse_weather_energy()
