import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_STATS_PATH = Path(
    os.getenv("VERA_ROUTER_STATS_PATH", str(BASE_DIR / "data" / "models" / "router_stats.json"))
)
MODELS = ("gemini", "grok", "gpt")
DIM = 12


def _context_vector(context: dict[str, Any]) -> np.ndarray:
    question = str(context.get("question") or "").lower()
    words = re.findall(r"[a-z0-9]+", question)
    domain = str(context.get("domain") or "general").lower()
    intent = str(context.get("intent") or "").lower()
    tool_needs = context.get("tool_needs") or []
    vector = [
        1.0,
        min(len(words) / 40.0, 1.0),
        1.0 if "?" in question else 0.0,
        1.0 if any(token in question for token in ("why", "cause", "effect", "does ")) else 0.0,
        1.0 if any(token in question for token in ("compare", "difference", "versus", " vs ")) else 0.0,
        1.0 if domain == "health" else 0.0,
        1.0 if domain == "geography" else 0.0,
        1.0 if domain == "ai" else 0.0,
        1.0 if domain not in {"health", "geography", "ai"} else 0.0,
        min(len(question) / 200.0, 1.0),
        1.0 if re.search(r"\d", question) else 0.0,
        min(len(tool_needs) / 5.0, 1.0) + (0.1 if intent else 0.0),
    ]
    return np.asarray(vector[:DIM], dtype=float)


def _empty_record() -> dict[str, Any]:
    return {
        "A": np.eye(DIM).tolist(),
        "b": np.zeros(DIM).tolist(),
        "n": 0,
        "reward_sum": 0.0,
    }


def _load_stats(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_STATS_PATH
    try:
        with target.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_stats(stats: dict[str, Any], path: str | Path | None = None) -> None:
    target = Path(path) if path is not None else DEFAULT_STATS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)


def _as_record(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return _empty_record()
    try:
        matrix = np.asarray(payload.get("A"), dtype=float)
        vector = np.asarray(payload.get("b"), dtype=float)
        if matrix.shape != (DIM, DIM) or vector.shape != (DIM,):
            return _empty_record()
        return {
            "A": matrix.tolist(),
            "b": vector.tolist(),
            "n": int(payload.get("n", 0)),
            "reward_sum": float(payload.get("reward_sum", 0.0)),
        }
    except (TypeError, ValueError):
        return _empty_record()


def choose_models(
    context: dict[str, Any],
    n: int = 2,
    path: str | Path | None = None,
) -> list[str]:
    if n <= 0:
        return []
    vector = _context_vector(context)
    stats = _load_stats(path)
    scored = []
    for model in MODELS:
        record = _as_record(stats.get(model))
        matrix = np.asarray(record["A"], dtype=float)
        reward_vector = np.asarray(record["b"], dtype=float)
        inverse = np.linalg.pinv(matrix)
        theta = inverse @ reward_vector
        uncertainty = float(np.sqrt(max(vector @ inverse @ vector, 0.0)))
        score = float(theta @ vector) + 0.35 * uncertainty
        scored.append((score, model))
    ranked = [model for _, model in sorted(scored, key=lambda item: item[0], reverse=True)]
    return ranked[: min(n, len(ranked))]


def update_reward(
    model: str,
    reward: float,
    context: dict[str, Any],
    path: str | Path | None = None,
) -> None:
    key = str(model).lower()
    if key not in MODELS:
        raise ValueError(f"unknown model: {model}")
    vector = _context_vector(context)
    stats = _load_stats(path)
    record = _as_record(stats.get(key))
    matrix = np.asarray(record["A"], dtype=float) + np.outer(vector, vector)
    reward_vector = np.asarray(record["b"], dtype=float) + float(reward) * vector
    stats[key] = {
        "A": matrix.tolist(),
        "b": reward_vector.tolist(),
        "n": int(record["n"]) + 1,
        "reward_sum": float(record["reward_sum"]) + float(reward),
    }
    _save_stats(stats, path)
