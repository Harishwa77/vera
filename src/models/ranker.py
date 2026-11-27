import os
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = Path(
    os.getenv("VERA_RANKER_PATH", str(BASE_DIR / "data" / "models" / "ranker.joblib"))
)

FEATURE_ORDER = (
    "claim_count",
    "mean_nli_score",
    "mean_entail_score",
    "mean_contra_score",
    "mean_neutral_score",
    "max_entail_score",
    "max_contra_score",
    "entail_ratio",
    "contra_ratio",
    "neutral_ratio",
    "supported_claim_ratio",
    "contradicted_claim_ratio",
    "mean_claim_length",
    "answer_length",
    "answer_char_length",
    "query_answer_overlap",
    "answer_evidence_overlap",
    "query_evidence_overlap",
    "latency_ms",
    "cost_usd",
    "sample_count",
    "sample_disagreement",
    "evidence_count",
    "evidence_score_mean",
    "evidence_length",
    "offline",
    "has_error",
    "domain_health",
    "domain_geography",
    "domain_ai",
    "domain_general",
)


def feature_vector(features: dict[str, Any]) -> np.ndarray:
    return np.asarray([[float(features.get(name, 0.0)) for name in FEATURE_ORDER]], dtype=float)


def feature_matrix(candidates: list[dict[str, Any]]) -> np.ndarray:
    rows = []
    for candidate in candidates:
        features = candidate.get("features") or {}
        rows.append([float(features.get(name, 0.0)) for name in FEATURE_ORDER])
    if not rows:
        return np.empty((0, len(FEATURE_ORDER)), dtype=float)
    return np.asarray(rows, dtype=float)


def _heuristic_scores(candidates: list[dict[str, Any]]) -> list[float]:
    scores = []
    for candidate in candidates:
        features = candidate.get("features") or {}
        base = float(candidate.get("score") or 0.0)
        score = (
            1.3 * float(features.get("supported_claim_ratio", 0.0))
            - 1.7 * float(features.get("contradicted_claim_ratio", 0.0))
            + 0.7 * float(features.get("mean_entail_score", 0.0))
            - 0.8 * float(features.get("mean_contra_score", 0.0))
            + 0.4 * float(features.get("max_entail_score", 0.0))
            - 0.5 * float(features.get("max_contra_score", 0.0))
            + 0.3 * float(features.get("answer_evidence_overlap", 0.0))
            + 0.1 * float(features.get("query_answer_overlap", 0.0))
            - 0.3 * float(features.get("sample_disagreement", 0.0))
            - 0.1 * min(float(features.get("latency_ms", 0.0)) / 2000.0, 1.0)
            - 0.2 * min(float(features.get("cost_usd", 0.0)) / 0.02, 1.0)
            - 0.4 * float(features.get("offline", 0.0))
            - 0.3 * float(features.get("has_error", 0.0))
        )
        scores.append(round(base + score, 6))
    return scores


def _predict_with_model(matrix: np.ndarray, path: Path) -> list[float] | None:
    if not path.exists() or matrix.size == 0:
        return None
    try:
        if path.suffix == ".txt":
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(path))
            return [float(value) for value in booster.predict(matrix)]
        import joblib

        payload = joblib.load(str(path))
        model = payload.get("model") if isinstance(payload, dict) else payload
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(matrix)
            if getattr(probabilities, "ndim", 1) == 2 and probabilities.shape[1] > 1:
                return [float(value) for value in probabilities[:, 1]]
            return [float(value) for value in probabilities]
        return [float(value) for value in model.predict(matrix)]
    except Exception:
        return None


def rank_candidates(
    candidates: list[dict[str, Any]],
    model_path: str | Path | None = None,
) -> list[float]:
    if not candidates:
        return []
    matrix = feature_matrix(candidates)
    target = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    predicted = _predict_with_model(matrix, target)
    if predicted is not None and len(predicted) == len(candidates):
        return predicted
    if matrix.size and np.allclose(matrix.sum(axis=1), 0.0):
        return [float(candidate.get("score") or 0.0) for candidate in candidates]
    return _heuristic_scores(candidates)
