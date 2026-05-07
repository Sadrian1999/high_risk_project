import json
from pathlib import Path

from app.prediction_service import predict_risk
from app.schemas import PredictionRequest, PredictionResponse
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "model_artifacts"
PLOT_DIR = ARTIFACT_DIR / "plots"

app = FastAPI(title="High Risk Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://127.0.0.1:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    return predict_risk(payload.model_dump())


@app.get("/model/metrics")
def get_metrics():
    path = ARTIFACT_DIR / "metrics.json"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@app.get("/model/feature-importance")
def get_feature_importance():
    path = ARTIFACT_DIR / "feature_importance.json"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Feature importance file not found")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@app.get("/plots/{plot_name}")
def get_plot(plot_name: str):
    path = PLOT_DIR / f"{plot_name}.png"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Plot not found")

    return FileResponse(path)
