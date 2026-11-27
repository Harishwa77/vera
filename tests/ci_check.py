import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.calibrator import Calibrator
from src.models.feature_builder import build_features
from src.models.ranker import rank_candidates
from src.models.router import MODELS, choose_models
from src.retrieval.hybrid import HybridRetriever


def main() -> None:
    candidates = [
        {
            "answer": "Current evidence does not show that knuckle cracking causes arthritis.",
            "claims": ["Knuckle cracking has not been shown to cause arthritis."],
            "claim_checks": [{"label": "entailment", "score": 0.91}],
            "score": 0.91,
            "latency_ms": 12.0,
            "cost_usd": 0.0,
            "samples": [],
            "offline": False,
            "error": None,
        },
        {
            "answer": "Knuckle cracking definitely causes arthritis.",
            "claims": ["Knuckle cracking definitely causes arthritis."],
            "claim_checks": [{"label": "contradiction", "score": 0.88}],
            "score": -0.88,
            "latency_ms": 18.0,
            "cost_usd": 0.0,
            "samples": [],
            "offline": False,
            "error": None,
        },
    ]
    retriever = HybridRetriever(dense=False)
    evidence = retriever.retrieve("Does cracking your knuckles cause arthritis?", top_k=2)
    assert evidence
    for candidate in candidates:
        candidate["features"] = build_features(
            "Does cracking your knuckles cause arthritis?", candidate, evidence, "health"
        )
    scores = rank_candidates(candidates)
    assert len(scores) == len(candidates)
    assert scores[0] > scores[1]
    calibrator = Calibrator.fit([-1.0, 0.0, 1.0, 2.0], [0, 0, 1, 1])
    probabilities = calibrator.predict_proba([0.0, 1.0])
    assert len(probabilities) == 2
    assert all(0.0 <= value <= 1.0 for value in probabilities)
    selected = choose_models(
        {"question": "Does cracking your knuckles cause arthritis?", "domain": "health"}, n=2
    )
    assert len(selected) == 2
    assert all(model in MODELS for model in selected)
    print("CI checks passed")


if __name__ == "__main__":
    main()
