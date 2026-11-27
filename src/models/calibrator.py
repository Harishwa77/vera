import os
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = Path(
    os.getenv("VERA_CALIBRATOR_PATH", str(BASE_DIR / "data" / "models" / "calibrator.joblib"))
)


class Calibrator:
    def __init__(self, model: Any, method: str = "logistic"):
        self.model = model
        self.method = method

    @classmethod
    def fit(
        cls,
        scores: list[float] | np.ndarray,
        labels: list[int] | np.ndarray,
        method: str = "logistic",
    ) -> "Calibrator":
        values = np.asarray(scores, dtype=float).reshape(-1, 1)
        targets = np.asarray(labels, dtype=int)
        if len(values) == 0 or len(values) != len(targets):
            raise ValueError("scores and labels must have equal non-zero length")
        if len(np.unique(targets)) < 2:
            return cls(float(np.mean(targets)), "constant")
        if method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(values.ravel(), targets)
            return cls(model, "isotonic")
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(max_iter=1000, class_weight="balanced")
        model.fit(values, targets)
        return cls(model, "logistic")

    def predict_proba(self, scores: list[float] | np.ndarray) -> list[float]:
        values = np.asarray(scores, dtype=float).reshape(-1, 1)
        if values.size == 0:
            return []
        if self.method == "constant":
            return [round(float(self.model), 6)] * len(values)
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(values)
            if getattr(probabilities, "ndim", 1) == 2 and probabilities.shape[1] > 1:
                result = probabilities[:, 1]
            else:
                result = probabilities.ravel()
        elif hasattr(self.model, "predict"):
            result = np.asarray(self.model.predict(values), dtype=float)
        else:
            result = 1.0 / (1.0 + np.exp(-values.ravel()))
        return [round(float(min(max(value, 0.0), 1.0)), 6) for value in result]

    def save(self, path: str | Path | None = None) -> Path:
        import joblib

        target = Path(path) if path is not None else DEFAULT_MODEL_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "method": self.method}, str(target))
        return target

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Calibrator | None":
        target = Path(path) if path is not None else DEFAULT_MODEL_PATH
        if not target.exists():
            return None
        try:
            import joblib

            payload = joblib.load(str(target))
            if isinstance(payload, dict) and "model" in payload:
                return cls(payload["model"], str(payload.get("method", "logistic")))
            return cls(payload, "logistic")
        except Exception:
            return None
