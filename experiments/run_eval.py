import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.orchestration.pipeline import run_pipeline

QUESTIONS = [
    "Does cracking your knuckles cause arthritis?",
    "Which city is known as the Manchester of South India?",
    "Who developed Gemini and Grok?",
]


def main() -> None:
    results = []
    for question in QUESTIONS:
        result = run_pipeline(question, top_k=2, dense=False, use_ml=True)
        best = result.get("best") or {}
        results.append(
            {
                "question": question,
                "answer": best.get("answer", ""),
                "confidence": float(best.get("confidence", 0.0)),
                "rank_score": float(best.get("final_score", 0.0)),
                "abstain": bool(result.get("abstain")),
                "latency_ms": float(result.get("latency_ms", 0.0)),
                "cost_usd": float(result.get("cost_usd", 0.0)),
            }
        )
    metrics = {
        "samples": len(results),
        "mean_confidence": round(sum(item["confidence"] for item in results) / max(len(results), 1), 6),
        "abstention_rate": round(sum(item["abstain"] for item in results) / max(len(results), 1), 6),
        "mean_latency_ms": round(sum(item["latency_ms"] for item in results) / max(len(results), 1), 2),
        "p95_latency_ms": round(sorted(item["latency_ms"] for item in results)[int(0.95 * (len(results) - 1))], 2) if results else 0.0,
        "total_cost_usd": round(sum(item["cost_usd"] for item in results), 6),
        "results": results,
    }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
