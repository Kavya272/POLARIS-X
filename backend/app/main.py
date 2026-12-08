
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="POLARIS-X API",
    description="AI-Based Energy Management System for Polar Research Stations",
    version="1.0.0"
)

# Allow the React frontend to communicate with this backend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def load_report(filename: str):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"{filename} not found. Run its corresponding module first."
        )

    try:
        df = pd.read_csv(file_path)
        return df.where(pd.notna(df), None).to_dict(orient="records")
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/")
def home():
    return {
        "message": "Welcome to POLARIS-X Energy Management API",
        "status": "running"
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "application": "POLARIS-X"
    }


@app.get("/api/energy")
def get_energy_data():
    return load_report("cleaned_energy_data.csv")


@app.get("/api/anomalies")
def get_anomalies():
    return load_report("anomaly_detection_results.csv")


@app.get("/api/recommendations")
def get_recommendations():
    return load_report("energy_recommendations.csv")


@app.get("/api/priorities")
def get_priorities():
    return load_report("energy_priority_report.csv")


@app.get("/api/simulation")
def get_simulation():
    return load_report("simulation_results.csv")
