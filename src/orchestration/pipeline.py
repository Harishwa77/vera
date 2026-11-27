import math
import os
import re
import time
from functools import lru_cache
from typing import Any

from src.models.adapters import ask_many
from src.models.claim_extractor import extract_claims
from src.models.nli_verifier import verify_claims

MODELS = ["gemini", "grok"]
ABSTAIN_THRESHOLD = float(os.getenv("VERA_ABSTAIN_THRESHOLD", "0.45"))


@lru_cache(maxsize=1)
def get_retriever(dense: bool = True):
    from src.retrieval.hybrid import HybridRetriever

    return HybridRetriever(dense=dense)


def analyze_question(question: str) -> dict:
    text = str(question).lower()
    words = re.findall(r"[a-z]+", text)
    if any(k in text for k in ("knuckle", "arthritis", "health", "disease", "medical")):
        domain = "health"
    elif any(k in text for k in ("coimbatore", "tamil nadu", "india", "city", "state")):
        domain = "geography"
    elif any(k in text for k in ("gemini", "grok", "gpt", "model", "llm")):
        domain = "ai"
    else:
        domain = "general"
    if any(k in text for k in ("cause", "why", "does ", "is it true", "effect")):
        intent = "causal"
    elif any(k in text for k in ("compare", "difference", "versus", "vs ")):
        intent = "comparison"
    else:
        intent = "factual"
    if len(words) > 18 or intent == "comparison":
        difficulty = "hard"
    elif len(words) > 9:
        difficulty = "medium"
    else:
        difficulty = "easy"
    return {
        "intent": intent,
        "domain": domain,
        "difficulty": difficulty,
        "tool_needs": ["retrieval", "nli"],
    }


def _heuristic_score(checks: list[dict]) -> float:
    if not checks:
        return 0.0
    entail = sum(c["score"] for c in checks if c["label"] == "entailment") / len(checks)
    contra = sum(c["score"] for c in checks if c["label"] == "contradiction") / len(checks)
    return round(entail - contra, 4)


def _sigmoid(value: float) -> float:
    return round(1.0 / (1.0 + math.exp(-3.0 * value)), 4)


def _token_set(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", str(text).lower()) if len(w) > 3}


def _jaccard(left: str, right: str) -> float:
    a, b = _token_set(left), _token_set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _disagreement(answers: list[str]) -> dict:
    pairs = [_jaccard(a, b) for i, a in enumerate(answers) for b in answers[i + 1 :]]
    if not pairs:
        return {"score": 0.0, "note": "Only one candidate answer.", "pairwise_similarity": []}
    minimum = min(pairs)
    if minimum < 0.35:
        note = "Models disagree materially; prefer the evidence-backed answer and inspect citations."
    elif minimum < 0.6:
        note = "Models agree on the main point but differ in wording or emphasis."
    else:
        note = "Model answers are largely consistent."
    return {
        "score": round(minimum, 4),
        "note": note,
        "pairwise_similarity": [round(p, 4) for p in pairs],
    }


def _select_models(question: str, analysis: dict, requested: list[str] | None) -> list[str]:
    if requested:
        return [str(m).lower() for m in requested]
    try:
        from src.models.router import choose_models

        context = {"question": question, **analysis}
        selected = choose_models(context, n=len(MODELS))
        if selected:
            return selected
    except Exception:
        pass
    return list(MODELS)


def run_pipeline(
    question: str,
    models: list[str] | None = None,
    top_k: int = 5,
    samples: int = 1,
    use_ml: bool = True,
    dense: bool = True,
) -> dict:
    started = time.perf_counter()
    analysis = analyze_question(question)
    retriever = get_retriever(dense=dense)
    evidence = retriever.retrieve(question, top_k=top_k)
    selected_models = _select_models(question, analysis, models)
    responses = ask_many(selected_models, question, retriever.as_context(evidence), samples=samples)

    candidates = []
    for name, response in responses.items():
        answer = response.get("answer") or ""
        claims = response.get("claims") or extract_claims(answer)
        checks = verify_claims(claims, evidence)
        candidate = {
            "model": name,
            "used_model": response.get("used_model"),
            "answer": answer,
            "claims": claims,
            "claim_checks": checks,
            "score": _heuristic_score(checks),
            "latency_ms": response.get("latency_ms", 0.0),
            "cost_usd": response.get("cost_usd", 0.0),
            "samples": response.get("samples", []),
            "offline": response.get("offline", True),
            "error": response.get("error"),
            "features": {},
            "confidence": 0.0,
        }
        if use_ml:
            try:
                from src.models.feature_builder import build_features

                candidate["features"] = build_features(
                    question, candidate, evidence, domain=analysis["domain"]
                )
            except Exception:
                candidate["features"] = {}
        candidates.append(candidate)

    if use_ml:
        final_scores = None
        try:
            from src.models.ranker import rank_candidates

            final_scores = rank_candidates(candidates)
        except Exception:
            final_scores = None
        if final_scores is not None and len(final_scores) == len(candidates):
            for candidate, score in zip(candidates, final_scores):
                candidate["final_score"] = round(float(score), 4)
        else:
            for candidate in candidates:
                candidate["final_score"] = candidate["score"]
    else:
        for candidate in candidates:
            candidate["final_score"] = candidate["score"]

    try:
        from src.models.calibrator import Calibrator

        calibrator = Calibrator.load()
        if calibrator is not None:
            probs = calibrator.predict_proba([c["final_score"] for c in candidates])
            for candidate, prob in zip(candidates, probs):
                candidate["confidence"] = round(float(prob), 4)
        else:
            raise ValueError("no fitted calibrator")
    except Exception:
        for candidate in candidates:
            candidate["confidence"] = _sigmoid(candidate["final_score"])

    best = max(candidates, key=lambda c: c["final_score"]) if candidates else {}
    disagreement = _disagreement([c["answer"] for c in candidates])
    abstain = bool(best) and best.get("confidence", 0.0) < ABSTAIN_THRESHOLD
    total_cost = round(sum(c["cost_usd"] for c in candidates), 6)
    return {
        "question": question,
        "analysis": analysis,
        "retrieval": {
            "dense": retriever.dense_enabled,
            "documents": len(evidence),
            "mode": "bm25+dense" if retriever.dense_enabled else "bm25",
        },
        "evidence": evidence,
        "candidates": candidates,
        "best": best,
        "disagreement": disagreement,
        "abstain": abstain,
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "cost_usd": total_cost,
    }
