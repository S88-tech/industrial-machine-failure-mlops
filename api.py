import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from src.config import ARTIFACTS
from src.features import build_features

app = FastAPI(title="Industrial Machine Failure Risk API")
MODEL_PATH = ARTIFACTS / "production_model.joblib"
model = None

class MachineInput(BaseModel):
    temperature_c: float = Field(ge=0, le=180)
    vibration_mm_s: float = Field(ge=0, le=30)
    pressure_bar: float = Field(gt=0, le=30)
    operating_hours_since_service: float = Field(ge=0, le=20000)
    workload_pct: float = Field(ge=0, le=100)
    days_since_maintenance: float = Field(ge=0, le=1000)

    class Config:
        extra = "forbid"

@app.on_event("startup")
def load_model():
    global model
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)

def ensure_model_loaded():
    global model
    if model is None and MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    ensure_model_loaded()
    return {"status": "ok", "model_loaded": model is not None}

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.post("/predict")
def predict(data: MachineInput):
    ensure_model_loaded()
    if model is None:
        raise HTTPException(status_code=503, detail="Train model first: python -m src.train_pipeline")
    payload = data.model_dump() if hasattr(data, "model_dump") else data.dict()
    x = build_features(pd.DataFrame([payload]))
    label = str(model.predict(x)[0])
    result = {"failure_risk": label, "prediction": label}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x)[0]
        result["probability"] = {str(k): round(float(v), 4) for k, v in zip(model.classes_, probs)}
    return result
