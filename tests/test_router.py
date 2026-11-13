from pathlib import Path

from switchboard.config import Settings
from switchboard.embeddings import EmbeddingEncoder
from switchboard.router import PromptRouter, extract_structural_features
from switchboard.train import train_router


def test_structural_features_distinguish_complexity() -> None:
    simple = extract_structural_features("What is the capital of France?")
    complex_prompt = extract_structural_features(
        "Design a distributed lock manager step by step; prove deadlock freedom and compare trade-offs with Raft?\n"
        "```python\nasync def acquire_lock():\n    pass\n```"
    )
    assert complex_prompt[2] > simple[2]
    assert complex_prompt[4] > simple[4]


def test_router_training_and_reload(tmp_path: Path) -> None:
    weights_path = tmp_path / "router.pt"
    settings = Settings(
        embedding_backend="hash",
        embedding_dim=128,
        train_data_path=Path("data/routing_train.jsonl"),
        router_weights_path=weights_path,
    )
    metrics = train_router(settings, epochs=20, batch_size=32, lr=3e-3, seed=7)
    assert weights_path.exists()
    assert (tmp_path / "router_metrics.json").exists()
    assert metrics.samples_total == 220
    assert metrics.test_roc_auc >= 0.85
    assert metrics.test_accuracy >= 0.80

    encoder = EmbeddingEncoder(backend="hash", dim=128)
    router = PromptRouter(encoder=encoder, weights_path=weights_path)
    assert router.trained is True

    easy_decision = router.route("What does DNS stand for?", threshold=0.5)
    hard_decision = router.route(
        "Debug this asyncio race condition and prove why optimistic locking prevents lost updates step by step.",
        threshold=0.5,
    )
    assert 0.0 <= easy_decision.probability <= 1.0
    assert 0.0 <= hard_decision.probability <= 1.0
    assert hard_decision.probability > easy_decision.probability
