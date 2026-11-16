import time
import uuid
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from switchboard.cache import SemanticCache
from switchboard.config import Settings
from switchboard.embeddings import EmbeddingEncoder
from switchboard.providers import ModelProvider, build_provider
from switchboard.router import PromptRouter


class BudgetExceededError(Exception):
    pass


class RateLimitExceededError(Exception):
    pass


class BudgetGuard:
    def __init__(self, max_budget_usd: float, max_rpm: int) -> None:
        self.max_budget_usd = max_budget_usd
        self.max_rpm = max_rpm
        self._spend_by_client: dict[str, float] = defaultdict(float)
        self._timestamps_by_client: dict[str, deque[float]] = defaultdict(deque)

    def check_rate_limit(self, client_id: str) -> None:
        now = time.time()
        window = self._timestamps_by_client[client_id]
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= self.max_rpm:
            raise RateLimitExceededError(f"Rate limit exceeded for client '{client_id}'")
        window.append(now)

    def check_budget(self, client_id: str) -> None:
        if self._spend_by_client[client_id] >= self.max_budget_usd:
            raise BudgetExceededError(
                f"Session budget ${self.max_budget_usd:.4f} exceeded for client '{client_id}'"
            )

    def record_spend(self, client_id: str, amount_usd: float) -> None:
        self._spend_by_client[client_id] += amount_usd

    def client_spend(self, client_id: str) -> float:
        return self._spend_by_client[client_id]


@dataclass
class RequestRecord:
    timestamp: float
    client_id: str
    prompt_preview: str
    route: Literal["CACHE_HIT", "SLM", "LLM"]
    model: str
    similarity: float
    frontier_prob: float
    embed_ms: float
    cache_ms: float
    route_ms: float
    model_ms: float
    total_ms: float
    cost_usd: float
    saved_usd: float


@dataclass
class GatewayResponse:
    id: str
    created: int
    model: str
    content: str
    route: Literal["CACHE_HIT", "SLM", "LLM"]
    similarity: float
    frontier_prob: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    baseline_cost_usd: float
    saved_usd: float
    latency_ms: float
    stage_latencies_ms: dict[str, float]


class SwitchboardGateway:
    def __init__(
        self,
        settings: Settings | None = None,
        encoder: EmbeddingEncoder | None = None,
        cache: SemanticCache | None = None,
        router: PromptRouter | None = None,
        provider: ModelProvider | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.encoder = encoder or EmbeddingEncoder(
            backend=self.settings.embedding_backend,
            model_name=self.settings.embedding_model,
            dim=self.settings.embedding_dim,
        )
        self.cache = cache or SemanticCache(
            db_path=self.settings.cache_db_path,
            dim=self.encoder.dim,
            ttl_seconds=self.settings.cache_ttl_seconds,
            max_entries=self.settings.cache_max_entries,
        )
        self.router = router or PromptRouter(
            encoder=self.encoder,
            weights_path=self.settings.router_weights_path,
        )
        self.provider = provider or build_provider(self.settings)
        self.guard = BudgetGuard(
            max_budget_usd=self.settings.max_session_budget_usd,
            max_rpm=self.settings.max_requests_per_minute,
        )
        self._records: deque[RequestRecord] = deque(maxlen=200)
        self._latencies_ms: list[float] = []
        self._slm_calls = 0
        self._llm_calls = 0
        self._total_cost_usd = 0.0
        self._baseline_cost_usd = 0.0

    def _extract_prompt(self, messages: list[dict[str, str]]) -> str:
        user_messages = [m["content"] for m in messages if m.get("role") == "user" and m.get("content")]
        if user_messages:
            return user_messages[-1]
        return "\n".join(m.get("content", "") for m in messages)

    def handle_chat(
        self,
        messages: list[dict[str, str]],
        client_id: str = "default",
        cache_threshold: float | None = None,
        route_threshold: float | None = None,
        bypass_cache: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> GatewayResponse:
        total_start = time.perf_counter()
        self.guard.check_rate_limit(client_id)

        prompt = self._extract_prompt(messages)
        eff_cache_threshold = (
            self.settings.cache_threshold if cache_threshold is None else cache_threshold
        )
        eff_route_threshold = (
            self.settings.route_threshold if route_threshold is None else route_threshold
        )

        embed_start = time.perf_counter()
        embedding = self.encoder.encode(prompt)
        embed_ms = (time.perf_counter() - embed_start) * 1000.0

        cache_ms = 0.0
        similarity = 0.0
        if not bypass_cache:
            lookup = self.cache.lookup(embedding, threshold=eff_cache_threshold)
            cache_ms = lookup.latency_ms
            similarity = lookup.similarity
            if lookup.hit and lookup.entry is not None:
                entry = lookup.entry
                baseline_cost = self.settings.estimate_cost(
                    self.settings.llm_model,
                    entry.prompt_tokens,
                    entry.completion_tokens,
                )
                total_ms = (time.perf_counter() - total_start) * 1000.0
                self._baseline_cost_usd += baseline_cost
                self._latencies_ms.append(total_ms)
                self._records.appendleft(
                    RequestRecord(
                        timestamp=time.time(),
                        client_id=client_id,
                        prompt_preview=prompt[:80],
                        route="CACHE_HIT",
                        model=entry.model,
                        similarity=round(similarity, 4),
                        frontier_prob=0.0,
                        embed_ms=round(embed_ms, 2),
                        cache_ms=round(cache_ms, 2),
                        route_ms=0.0,
                        model_ms=0.0,
                        total_ms=round(total_ms, 2),
                        cost_usd=0.0,
                        saved_usd=round(baseline_cost, 6),
                    )
                )
                return GatewayResponse(
                    id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    created=int(time.time()),
                    model=f"cache:{entry.model}",
                    content=entry.response,
                    route="CACHE_HIT",
                    similarity=round(similarity, 4),
                    frontier_prob=0.0,
                    prompt_tokens=entry.prompt_tokens,
                    completion_tokens=entry.completion_tokens,
                    cost_usd=0.0,
                    baseline_cost_usd=baseline_cost,
                    saved_usd=baseline_cost,
                    latency_ms=round(total_ms, 2),
                    stage_latencies_ms={
                        "embed_ms": round(embed_ms, 2),
                        "cache_ms": round(cache_ms, 2),
                        "route_ms": 0.0,
                        "model_ms": 0.0,
                    },
                )

        self.guard.check_budget(client_id)

        decision = self.router.route(
            prompt,
            threshold=eff_route_threshold,
            embedding=embedding,
        )
        route_label: Literal["SLM", "LLM"] = "LLM" if decision.use_frontier else "SLM"
        target_model = (
            self.settings.llm_model if decision.use_frontier else self.settings.slm_model
        )

        provider_resp = self.provider.generate(
            messages=messages,
            model=target_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        cost_usd = self.settings.estimate_cost(
            target_model,
            provider_resp.prompt_tokens,
            provider_resp.completion_tokens,
        )
        baseline_cost = self.settings.estimate_cost(
            self.settings.llm_model,
            provider_resp.prompt_tokens,
            provider_resp.completion_tokens,
        )
        saved_usd = max(0.0, baseline_cost - cost_usd)

        self.guard.record_spend(client_id, cost_usd)
        self.cache.put(
            prompt=prompt,
            embedding=embedding,
            response=provider_resp.content,
            model=target_model,
            prompt_tokens=provider_resp.prompt_tokens,
            completion_tokens=provider_resp.completion_tokens,
        )

        if route_label == "SLM":
            self._slm_calls += 1
        else:
            self._llm_calls += 1
        self._total_cost_usd += cost_usd
        self._baseline_cost_usd += baseline_cost

        total_ms = (time.perf_counter() - total_start) * 1000.0
        self._latencies_ms.append(total_ms)
        self._records.appendleft(
            RequestRecord(
                timestamp=time.time(),
                client_id=client_id,
                prompt_preview=prompt[:80],
                route=route_label,
                model=target_model,
                similarity=round(similarity, 4),
                frontier_prob=round(decision.probability, 4),
                embed_ms=round(embed_ms, 2),
                cache_ms=round(cache_ms, 2),
                route_ms=round(decision.latency_ms, 2),
                model_ms=round(provider_resp.latency_ms, 2),
                total_ms=round(total_ms, 2),
                cost_usd=round(cost_usd, 6),
                saved_usd=round(saved_usd, 6),
            )
        )

        return GatewayResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=target_model,
            content=provider_resp.content,
            route=route_label,
            similarity=round(similarity, 4),
            frontier_prob=round(decision.probability, 4),
            prompt_tokens=provider_resp.prompt_tokens,
            completion_tokens=provider_resp.completion_tokens,
            cost_usd=cost_usd,
            baseline_cost_usd=baseline_cost,
            saved_usd=saved_usd,
            latency_ms=round(total_ms, 2),
            stage_latencies_ms={
                "embed_ms": round(embed_ms, 2),
                "cache_ms": round(cache_ms, 2),
                "route_ms": round(decision.latency_ms, 2),
                "model_ms": round(provider_resp.latency_ms, 2),
            },
        )

    def metrics(self) -> dict[str, Any]:
        cache_stats = self.cache.stats()
        total_requests = len(self._latencies_ms)
        p50 = float(np.percentile(self._latencies_ms, 50)) if self._latencies_ms else 0.0
        p95 = float(np.percentile(self._latencies_ms, 95)) if self._latencies_ms else 0.0
        saved_usd = max(0.0, self._baseline_cost_usd - self._total_cost_usd)
        savings_pct = (
            (saved_usd / self._baseline_cost_usd) * 100.0
            if self._baseline_cost_usd > 0.0
            else 0.0
        )
        return {
            "total_requests": total_requests,
            "cache": cache_stats,
            "slm_calls": self._slm_calls,
            "llm_calls": self._llm_calls,
            "total_cost_usd": round(self._total_cost_usd, 6),
            "baseline_cost_usd": round(self._baseline_cost_usd, 6),
            "total_saved_usd": round(saved_usd, 6),
            "savings_pct": round(savings_pct, 2),
            "p50_latency_ms": round(p50, 2),
            "p95_latency_ms": round(p95, 2),
            "thresholds": {
                "cache_threshold": self.settings.cache_threshold,
                "route_threshold": self.settings.route_threshold,
            },
            "recent_requests": [asdict(r) for r in list(self._records)[:25]],
        }
