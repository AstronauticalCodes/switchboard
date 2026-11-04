from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "qwen2.5:1.5b": (0.02, 0.05),
    "granite3.3:2b": (0.03, 0.08),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SWITCHBOARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider_mode: Literal["replay", "gemini", "openai"] = "replay"
    slm_model: str = "gemini-2.5-flash-lite"
    llm_model: str = "gemini-2.5-flash"

    embedding_backend: Literal["sentence_transformers", "hash"] = "sentence_transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    cache_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    cache_max_entries: int = Field(default=2048, ge=1)
    cache_db_path: Path = Path("artifacts/cache.db")

    route_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    router_weights_path: Path = Path("artifacts/router.pt")

    max_session_budget_usd: float = Field(default=1.0, gt=0.0)
    max_requests_per_minute: int = Field(default=60, ge=1)

    train_data_path: Path = Path("data/routing_train.jsonl")
    eval_data_path: Path = Path("data/eval_suite.jsonl")
    results_dir: Path = Path("results")

    gemini_api_key: str | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")

    def estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        input_rate, output_rate = MODEL_PRICING_PER_1M.get(model, (0.30, 2.50))
        return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
