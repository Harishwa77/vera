import math
import re
from typing import Any


def _number(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _tokens(text: Any) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(word) > 2}


def _jaccard(left: Any, right: Any) -> float:
    first = _tokens(left)
    second = _tokens(right)
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def _evidence_items(evidence: Any) -> list[dict]:
    if isinstance(evidence, str):
        return [{"text": evidence, "score": 0.0}]
    items = []
    for doc in evidence or []:
        if isinstance(doc, str):
            items.append({"text": doc, "score": 0.0})
        elif isinstance(doc, dict):
            text = doc.get("text") or doc.get("content") or ""
            if text:
                items.append({"text": str(text), "score": _number(doc.get("score"))})
    return items


def _sample_disagreement(samples: Any) -> float:
    if not isinstance(samples, list) or len(samples) < 2:
        return 0.0
    pairs = [_jaccard(a, b) for index, a in enumerate(samples) for b in samples[index + 1 :]]
    return 1.0 - (sum(pairs) / len(pairs)) if pairs else 0.0


def build_features(
    question: str,
    candidate: dict[str, Any],
    evidence: Any,
    domain: str = "general",
) -> dict[str, float]:
    claims = candidate.get("claims") or []
    checks = candidate.get("claim_checks") or []
    answer = str(candidate.get("answer") or "")
    docs = _evidence_items(evidence)
    labels = [str(check.get("label", "neutral")).lower() for check in checks if isinstance(check, dict)]
    scores = [_number(check.get("score")) for check in checks if isinstance(check, dict)]
    entail_scores = [
        score for label, score in zip(labels, scores) if label == "entailment"
    ]
    contra_scores = [
        score for label, score in zip(labels, scores) if label == "contradiction"
    ]
    neutral_scores = [
        score for label, score in zip(labels, scores) if label == "neutral"
    ]
    claim_count = max(len(claims), 1)
    evidence_text = " ".join(str(doc.get("text") or "") for doc in docs)
    evidence_scores = [doc.get("score", 0.0) for doc in docs]
    claim_lengths = [len(_tokens(claim)) for claim in claims]
    features = {
        "claim_count": float(min(len(claims), 20)),
        "mean_nli_score": sum(scores) / len(scores) if scores else 0.0,
        "mean_entail_score": sum(entail_scores) / len(entail_scores) if entail_scores else 0.0,
        "mean_contra_score": sum(contra_scores) / len(contra_scores) if contra_scores else 0.0,
        "mean_neutral_score": sum(neutral_scores) / len(neutral_scores) if neutral_scores else 0.0,
        "max_entail_score": max(entail_scores, default=0.0),
        "max_contra_score": max(contra_scores, default=0.0),
        "entail_ratio": len(entail_scores) / claim_count,
        "contra_ratio": len(contra_scores) / claim_count,
        "neutral_ratio": len(neutral_scores) / claim_count,
        "supported_claim_ratio": len(entail_scores) / claim_count,
        "contradicted_claim_ratio": len(contra_scores) / claim_count,
        "mean_claim_length": sum(claim_lengths) / len(claim_lengths) if claim_lengths else 0.0,
        "answer_length": float(min(len(answer.split()), 300)),
        "answer_char_length": float(min(len(answer), 2000)),
        "query_answer_overlap": _jaccard(question, answer),
        "answer_evidence_overlap": _jaccard(answer, evidence_text),
        "query_evidence_overlap": _jaccard(question, evidence_text),
        "latency_ms": _number(candidate.get("latency_ms")),
        "cost_usd": _number(candidate.get("cost_usd")),
        "sample_count": float(len(candidate.get("samples") or [])),
        "sample_disagreement": _sample_disagreement(candidate.get("samples")),
        "evidence_count": float(len(docs)),
        "evidence_score_mean": sum(evidence_scores) / len(evidence_scores) if evidence_scores else 0.0,
        "evidence_length": float(min(len(evidence_text.split()), 1000)),
        "offline": 1.0 if candidate.get("offline") else 0.0,
        "has_error": 1.0 if candidate.get("error") else 0.0,
        "domain_health": 1.0 if str(domain).lower() == "health" else 0.0,
        "domain_geography": 1.0 if str(domain).lower() == "geography" else 0.0,
        "domain_ai": 1.0 if str(domain).lower() == "ai" else 0.0,
        "domain_general": 1.0 if str(domain).lower() not in {"health", "geography", "ai"} else 0.0,
    }
    return {key: round(float(value), 6) for key, value in features.items()}
