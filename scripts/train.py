import json, time, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_fscore_support
from pathlib import Path
import sklearn

FEATURE_ORDER = ["age","sex","cp","trestbps","chol","fbs","restecg",
                 "thalach","exang","oldpeak","slope","ca","thal"]
DATA_PATH = Path("data/heart.csv")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True, parents=True)
MODEL_PATH = MODEL_DIR / "heart_model.joblib"
META_PATH = MODEL_DIR / "metadata.json"

def main():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna()
    X = df[FEATURE_ORDER].astype(float)
    y = df["target"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_iter=500,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    acc = float(accuracy_score(y_test, y_pred))
    auc = float(roc_auc_score(y_test, y_proba)) if y_proba is not None else None
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)
    joblib.dump(model, MODEL_PATH)
    meta = {
        "model_name": "HistGradientBoostingClassifier",
        "feature_order": FEATURE_ORDER,
        "sklearn_version": sklearn.__version__,
        "trained_at": int(time.time()),
        "holdout_accuracy": acc,
        "holdout_auc": auc,
        "holdout_precision": float(precision),
        "holdout_recall": float(recall),
        "holdout_f1": float(f1),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    metrics_msg = f"accuracy={acc:.3f}"
    if auc is not None:
        metrics_msg += f", auc={auc:.3f}, f1={f1:.3f}"
    print(f"Saved model to {MODEL_PATH} with {metrics_msg}")

if __name__ == "__main__":
    main()
