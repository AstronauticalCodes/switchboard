from pathlib import Path

from fastapi.testclient import TestClient

from switchboard.app import create_app
from switchboard.config import Settings
from switchboard.train import train_router


def _make_test_client(tmp_path: Path, max_budget: float = 1.0) -> TestClient:
    weights_path = tmp_path / "router.pt"
    settings = Settings(
        provider_mode="replay",
        embedding_backend="hash",
        embedding_dim=128,
        cache_db_path=tmp_path / "cache.db",
        router_weights_path=weights_path,
        train_data_path=Path("data/routing_train.jsonl"),
        max_session_budget_usd=max_budget,
    )
    train_router(settings, epochs=20, batch_size=32, lr=3e-3, seed=7)
    app = create_app(settings=settings)
    return TestClient(app)


def test_dashboard_and_routing_lifecycle(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    page = client.get("/")
    assert page.status_code == 200
    assert "Switchboard" in page.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["router_trained"] is True

    simple_resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "What does DNS stand for?"}]},
    )
    assert simple_resp.status_code == 200
    assert simple_resp.headers["X-Switchboard-Route"] == "SLM"
    body1 = simple_resp.json()
    assert body1["object"] == "chat.completion"
    assert body1["choices"][0]["message"]["content"]
    assert body1["switchboard"]["route"] == "SLM"

    repeat_resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "What does DNS stand for?"}]},
    )
    assert repeat_resp.status_code == 200
    assert repeat_resp.headers["X-Switchboard-Route"] == "CACHE_HIT"
    assert repeat_resp.json()["switchboard"]["cost_usd"] == 0.0

    hard_resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Design a distributed rate limiter step by step and debug this asyncio race condition.",
                }
            ]
        },
    )
    assert hard_resp.status_code == 200
    assert hard_resp.headers["X-Switchboard-Route"] == "LLM"

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    data = metrics.json()
    assert data["total_requests"] == 3
    assert data["cache"]["hits"] == 1
    assert data["slm_calls"] == 1
    assert data["llm_calls"] == 1
    assert data["savings_pct"] > 0.0


def test_budget_circuit_breaker_returns_429(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path, max_budget=1e-7)

    first = client.post(
        "/v1/chat/completions",
        headers={"X-Client-Id": "burst-user"},
        json={"messages": [{"role": "user", "content": "Explain TCP TIME_WAIT step by step."}]},
    )
    assert first.status_code == 200

    blocked = client.post(
        "/v1/chat/completions",
        headers={"X-Client-Id": "burst-user"},
        json={"messages": [{"role": "user", "content": "Prove Dijkstra fails on negative edges."}]},
    )
    assert blocked.status_code == 429
