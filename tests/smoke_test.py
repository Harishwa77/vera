import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.router import MODELS, choose_models
from src.orchestration.pipeline import run_pipeline


def main() -> None:
    selected = choose_models({"question": "Does cracking your knuckles cause arthritis?", "domain": "health"}, n=2)
    assert len(selected) == 2
    assert all(model in MODELS for model in selected)
    result = run_pipeline(
        "Does cracking your knuckles cause arthritis?",
        models=selected,
        dense=False,
        use_ml=True,
    )
    assert result["question"]
    assert result["evidence"]
    assert len(result["candidates"]) == 2
    assert result["best"]["answer"]
    assert 0.0 <= result["best"]["confidence"] <= 1.0
    print(f"smoke test passed: {selected}, confidence={result['best']['confidence']}")


if __name__ == "__main__":
    main()
