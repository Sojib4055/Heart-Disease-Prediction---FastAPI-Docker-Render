from pydantic import BaseModel, Field

class HeartFeatures(BaseModel):
    age: float = Field(..., ge=0)
    sex: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

class PredictResponse(BaseModel):
    heart_disease: bool
    probability: float | None = None