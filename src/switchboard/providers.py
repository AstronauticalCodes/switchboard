import hashlib
import time
from dataclasses import dataclass
from typing import Any, Protocol, cast

from switchboard.config import Settings


@dataclass
class ProviderResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class ModelProvider(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> ProviderResponse: ...


class ReplayProvider:
    def __init__(self, slm_model: str, llm_model: str) -> None:
        self.slm_model = slm_model
        self.llm_model = llm_model

    def generate(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> ProviderResponse:
        start = time.perf_counter()
        prompt = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        is_slm = model == self.slm_model
        simulated_sleep_s = 0.012 if is_slm else 0.045
        time.sleep(simulated_sleep_s)

        prompt_tokens = max(8, int(len(prompt.split()) * 1.35))
        if is_slm:
            content = f"[{model} | {digest}] Concise answer for: {prompt[:96]}"
            completion_tokens = min(max_tokens, 36)
        else:
            content = (
                f"[{model} | {digest}] Detailed reasoning analysis for: {prompt[:96]}. "
                "Evaluated constraints, edge cases, complexity bounds, and verification steps."
            )
            completion_tokens = min(max_tokens, 118)

        latency_ms = (time.perf_counter() - start) * 1000.0
        return ProviderResponse(
            content=content,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )


class GeminiProvider:
    def __init__(self, api_key: str) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)

    def generate(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> ProviderResponse:
        from google.genai import types as genai_types

        start = time.perf_counter()
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        response = self._client.models.generate_content(
            model=model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        usage = response.usage_metadata
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ProviderResponse(
            content=response.text or "",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )


class OpenAICompatibleProvider:
    def __init__(self, api_key: str, base_url: str | None = None) -> None:
        import openai

        self._client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def generate(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> ProviderResponse:
        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=model,
            messages=cast(Any, messages),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = response.choices[0].message.content or ""
        usage = response.usage
        prompt_tokens = int(usage.prompt_tokens) if usage else 0
        completion_tokens = int(usage.completion_tokens) if usage else 0
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ProviderResponse(
            content=choice,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )


def build_provider(settings: Settings) -> ModelProvider:
    if settings.provider_mode == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when provider_mode='gemini'")
        return GeminiProvider(api_key=settings.gemini_api_key)
    if settings.provider_mode == "openai":
        api_key = settings.openai_api_key or "ollama"
        return OpenAICompatibleProvider(api_key=api_key, base_url=settings.openai_base_url)
    return ReplayProvider(slm_model=settings.slm_model, llm_model=settings.llm_model)
