from fastapi import FastAPI, HTTPException
from .schemas import HeartFeatures, PredictResponse
from .utils import load_model, to_feature_vector
from .config import FEATURE_ORDER

app = FastAPI(title="Heart Disease Prediction API", version="1.0.0", description="FastAPI service for heart disease classification.")

@app.on_event("startup")
def _load():
    load_model()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/info")
def info():
    _, meta = load_model()
    return {"model_name": meta.get("model_name"),"feature_order": FEATURE_ORDER,"sklearn_version": meta.get("sklearn_version"),"holdout_accuracy": meta.get("holdout_accuracy")}

@app.post("/predict", response_model=PredictResponse)
def predict(payload: HeartFeatures):
    model, _ = load_model()
    X = to_feature_vector(payload.model_dump())
    try:
        prob = None
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(X)[0, 1])
        y = int(model.predict(X)[0])
        return {"heart_disease": bool(y), "probability": prob}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference error: {e}")