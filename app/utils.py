import json, joblib, numpy as np
from functools import lru_cache
from .config import MODEL_PATH, META_PATH, FEATURE_ORDER

@lru_cache(maxsize=1)
def load_model():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r") as f:
        meta = json.load(f)
    return model, meta

def to_feature_vector(payload: dict) -> np.ndarray:
    row = [payload[name] for name in FEATURE_ORDER]
    return np.array(row, dtype=float).reshape(1, -1)