
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


def fetch_era5_weather():

    # Maitri Research Station coordinates
    latitude = -70.7668
    longitude = 11.7308

    project_root = Path(__file__).resolve().parents[4]

    energy_file = (
        project_root / "backend" / "data" / "processed"
        / "cleaned_energy_data.csv"
    )

    output_file = (
        project_root / "backend" / "data" / "raw"
        / "era5_weather_data.csv"
    )

    # Get date range from our energy dataset
    energy_df = pd.read_csv(energy_file)
    energy_df["timestamp"] = pd.to_datetime(
        energy_df["timestamp"]
    )

    start_date = energy_df["timestamp"].min().strftime("%Y-%m-%d")
    end_date = energy_df["timestamp"].max().strftime("%Y-%m-%d")

    print("Fetching ERA5 weather data for Maitri...")
    print("Start date:", start_date)
    print("End date:", end_date)

    # API request parameters
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "wind_speed_10m,"
            "snowfall,"
            "cloud_cover,"
            "shortwave_radiation"
        ),
        "models": "era5",
        "timezone": "GMT",
        "cell_selection": "nearest"
    }

    base_url = "https://archive-api.open-meteo.com/v1/archive"
    url = base_url + "?" + urllib.parse.urlencode(params)

    # Download weather data
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "POLARIS-X/1.0"}
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        weather_data = json.loads(response.read().decode("utf-8"))

    if "hourly" not in weather_data:
        raise ValueError(
            "Hourly weather data was not returned: "
            + str(weather_data)
        )

    hourly = weather_data["hourly"]

    # Convert API response into a DataFrame
    df = pd.DataFrame({
        "timestamp": hourly["time"],
        "temperature_2m": hourly["temperature_2m"],
        "relative_humidity_2m": hourly["relative_humidity_2m"],
        "wind_speed_10m": hourly["wind_speed_10m"],
        "snowfall": hourly["snowfall"],
        "cloud_cover": hourly["cloud_cover"],
        "shortwave_radiation": hourly["shortwave_radiation"]
    })

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Add source information
    df["weather_source"] = "Open-Meteo ERA5 Reanalysis"
    df["station_reference"] = "Maitri, Antarctica"

    # Save downloaded weather data
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    print("\nWeather data downloaded successfully!")
    print("Total weather records:", len(df))
    print("Returned latitude:", weather_data["latitude"])
    print("Returned longitude:", weather_data["longitude"])
    print("Output file:", output_file)

    print("\nFirst five records:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())


if __name__ == "__main__":
    fetch_era5_weather()
