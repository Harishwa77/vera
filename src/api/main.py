import asyncio
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.models.router import update_reward
from src.orchestration.pipeline import analyze_question, run_pipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    models: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    samples: int = Field(default=1, ge=1, le=5)
    use_ml: bool = True


app = FastAPI(title="VERA", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=1)
    model: str = Field(min_length=1)
    reward: float = Field(ge=-1.0, le=1.0)
    context: dict[str, Any] | None = None


@app.post("/ask")
async def ask(request: AskRequest) -> dict[str, Any]:
    return await asyncio.to_thread(
        run_pipeline,
        request.question,
        request.models,
        request.top_k,
        request.samples,
        request.use_ml,
    )


@app.post("/feedback")
async def feedback(request: FeedbackRequest) -> dict[str, Any]:
    context = request.context or {
        "question": request.question,
        **analyze_question(request.question),
    }
    await asyncio.to_thread(update_reward, request.model, request.reward, context)
    return {"status": "ok", "model": request.model}
