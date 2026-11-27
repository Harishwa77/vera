import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.calibrator import Calibrator
from src.models.feature_builder import build_features
from src.models.ranker import FEATURE_ORDER, feature_vector

DATA_PATH = ROOT / "data" / "processed" / "synthetic_claims.jsonl"
MODEL_PATH = ROOT / "data" / "models" / "ranker.joblib"
CALIBRATOR_PATH = ROOT / "data" / "models" / "calibrator.joblib"


def load_rows() -> list[dict]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"missing dataset: {DATA_PATH}. Run generate_dataset.py first.")
    rows = []
    with DATA_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def to_matrix(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []
    for row in rows:
        label_name = str(row.get("label_name") or "entailment")
        candidate = {
            "answer": row.get("answer", ""),
            "claims": row.get("claims", []),
            "claim_checks": [
                {"label": label_name, "score": float(row.get("score", row.get("label", 0.0)))}
            ],
            "score": float(row.get("score", row.get("label", 0.0))),
            "latency_ms": float(row.get("latency_ms", 0.0)),
            "cost_usd": float(row.get("cost_usd", 0.0)),
            "samples": row.get("samples", []),
            "offline": bool(row.get("offline", False)),
            "error": row.get("error"),
        }
        built = build_features(
            str(row.get("question", "")),
            candidate,
            row.get("evidence", []),
            str(row.get("domain", "general")),
        )
        features.append(feature_vector(built)[0])
        labels.append(int(row.get("label", 0)))
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=int)


def raw_scores(model: Pipeline, matrix: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(matrix), dtype=float)
    return np.asarray(model.predict_proba(matrix)[:, 1], dtype=float)


def main() -> None:
    rows = load_rows()
    matrix, labels = to_matrix(rows)
    if len(np.unique(labels)) < 2:
        print("need at least two label classes to train a ranker")
        return
    if len(rows) >= 12:
        train_x, test_x, train_y, test_y = train_test_split(
            matrix, labels, test_size=0.25, random_state=42, stratify=labels
        )
    else:
        train_x, test_x, train_y, test_y = matrix, matrix, labels, labels
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    model.fit(train_x, train_y)
    probabilities = model.predict_proba(test_x)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    accuracy = accuracy_score(test_y, predictions)
    try:
        auc = roc_auc_score(test_y, probabilities)
    except ValueError:
        auc = float("nan")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(FEATURE_ORDER)}, str(MODEL_PATH))
    Calibrator.fit(raw_scores(model, matrix), labels, method="logistic").save(CALIBRATOR_PATH)
    print(f"trained on {len(train_y)} rows, evaluated on {len(test_y)} rows")
    print(f"accuracy={accuracy:.4f} auc={auc:.4f}")
    print(f"saved {MODEL_PATH}")
    print(f"saved {CALIBRATOR_PATH}")


if __name__ == "__main__":
    main()
