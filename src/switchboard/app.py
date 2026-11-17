from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from switchboard.config import Settings
from switchboard.gateway import (
    BudgetExceededError,
    RateLimitExceededError,
    SwitchboardGateway,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatMessageInput(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "switchboard-auto"
    messages: list[ChatMessageInput]
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    bypass_cache: bool = False
    cache_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    route_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class ChatChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: Literal["stop"] = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class SwitchboardMetadata(BaseModel):
    route: Literal["CACHE_HIT", "SLM", "LLM"]
    similarity: float
    frontier_prob: float
    cost_usd: float
    saved_usd: float
    latency_ms: float
    stage_latencies_ms: dict[str, float]


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: UsageInfo
    switchboard: SwitchboardMetadata


class ThresholdUpdateRequest(BaseModel):
    cache_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    route_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


def create_app(
    settings: Settings | None = None,
    gateway: SwitchboardGateway | None = None,
) -> FastAPI:
    app_settings = settings or Settings()
    gw = gateway or SwitchboardGateway(settings=app_settings)

    app = FastAPI(title="Switchboard", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.gateway = gw

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "provider_mode": gw.settings.provider_mode,
            "router_trained": gw.router.trained,
            "slm_model": gw.settings.slm_model,
            "llm_model": gw.settings.llm_model,
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return gw.metrics()

    @app.post("/v1/cache/clear")
    def clear_cache() -> dict[str, str]:
        gw.cache.clear()
        return {"status": "cleared"}

    @app.post("/v1/config/thresholds")
    def update_thresholds(payload: ThresholdUpdateRequest) -> dict[str, float]:
        if payload.cache_threshold is not None:
            gw.settings.cache_threshold = payload.cache_threshold
        if payload.route_threshold is not None:
            gw.settings.route_threshold = payload.route_threshold
        return {
            "cache_threshold": gw.settings.cache_threshold,
            "route_threshold": gw.settings.route_threshold,
        }

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    def chat_completions(
        request: ChatCompletionRequest,
        response: Response,
        x_client_id: str = Header(default="default"),
    ) -> ChatCompletionResponse:
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        try:
            result = gw.handle_chat(
                messages=messages,
                client_id=x_client_id,
                cache_threshold=request.cache_threshold,
                route_threshold=request.route_threshold,
                bypass_cache=request.bypass_cache,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except (BudgetExceededError, RateLimitExceededError) as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

        response.headers["X-Switchboard-Route"] = result.route
        response.headers["X-Switchboard-Similarity"] = f"{result.similarity:.4f}"
        response.headers["X-Switchboard-Frontier-Prob"] = f"{result.frontier_prob:.4f}"
        response.headers["X-Switchboard-Cost-Usd"] = f"{result.cost_usd:.6f}"
        response.headers["X-Switchboard-Saved-Usd"] = f"{result.saved_usd:.6f}"
        response.headers["X-Switchboard-Latency-Ms"] = f"{result.latency_ms:.2f}"

        return ChatCompletionResponse(
            id=result.id,
            created=result.created,
            model=result.model,
            choices=[ChatChoice(message=ChatChoiceMessage(content=result.content))],
            usage=UsageInfo(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
            switchboard=SwitchboardMetadata(
                route=result.route,
                similarity=result.similarity,
                frontier_prob=result.frontier_prob,
                cost_usd=result.cost_usd,
                saved_usd=result.saved_usd,
                latency_ms=result.latency_ms,
                stage_latencies_ms=result.stage_latencies_ms,
            ),
        )

    return app
