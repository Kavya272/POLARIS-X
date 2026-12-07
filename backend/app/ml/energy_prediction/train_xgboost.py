
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_xgboost():

    project_root = Path(__file__).resolve().parents[4]

    data_path = (
        project_root / "backend" / "data" / "processed"
        / "cleaned_energy_data.csv"
    )

    model_path = (
        project_root / "backend" / "models"
        / "energy_xgboost.pkl"
    )

    # Load dataset
    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Create historical energy features
    df["previous_hour_energy"] = df["total_energy_kwh"].shift(1)
    df["previous_day_energy"] = df["total_energy_kwh"].shift(24)
    df["previous_24h_average"] = (
        df["total_energy_kwh"].shift(1).rolling(24).mean()
    )

    df = df.dropna().copy()

    features = [
        "temperature",
        "occupancy",
        "hour",
        "day",
        "month",
        "day_of_week",
        "previous_hour_energy",
        "previous_day_energy",
        "previous_24h_average"
    ]

    target = "total_energy_kwh"

    X = df[features]
    y = df[target]

    # Chronological 80:20 split
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # Create XGBoost model
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)

    # Evaluate model
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("\nXGBoost Model Evaluation")
    print("-------------------------")
    print(f"MAE:  {mae:.3f} kWh")
    print(f"RMSE: {rmse:.3f} kWh")
    print(f"R2 Score: {r2:.3f}")

    # Save model
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {"model": model, "features": features},
        model_path
    )

    print("\nXGBoost model trained and saved successfully!")
    print("Model location:", model_path)


if __name__ == "__main__":
    train_xgboost()
