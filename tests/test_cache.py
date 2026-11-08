import time
from pathlib import Path

import numpy as np

from switchboard.cache import SemanticCache
from switchboard.embeddings import EmbeddingEncoder


def test_semantic_cache_hit_and_miss(tmp_path: Path) -> None:
    encoder = EmbeddingEncoder(backend="hash", dim=128)
    cache = SemanticCache(db_path=tmp_path / "cache.db", dim=128, ttl_seconds=60, max_entries=10)

    emb1 = encoder.encode("What is the capital of Portugal?")
    cache.put("What is the capital of Portugal?", emb1, "Lisbon.", "gemini-2.5-flash-lite", 8, 2)

    hit = cache.lookup(encoder.encode("What is the capital of Portugal?"), threshold=0.90)
    assert hit.hit is True
    assert hit.entry is not None
    assert hit.entry.response == "Lisbon."
    assert hit.similarity >= 0.99

    miss = cache.lookup(encoder.encode("Design a distributed rate limiter in Redis"), threshold=0.90)
    assert miss.hit is False
    assert miss.entry is None


def test_semantic_cache_lru_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.db"
    encoder = EmbeddingEncoder(backend="hash", dim=64)
    cache = SemanticCache(db_path=db_path, dim=64, ttl_seconds=60, max_entries=2)

    p1 = "first prompt alpha"
    p2 = "second prompt beta"
    p3 = "third prompt gamma"

    cache.put(p1, encoder.encode(p1), "r1", "slm", 5, 2)
    cache.put(p2, encoder.encode(p2), "r2", "slm", 5, 2)
    cache.lookup(encoder.encode(p1), threshold=0.95)
    cache.put(p3, encoder.encode(p3), "r3", "slm", 5, 2)

    reloaded = SemanticCache(db_path=db_path, dim=64, ttl_seconds=60, max_entries=2)
    assert reloaded.stats()["entries"] == 2
    assert reloaded.lookup(encoder.encode(p1), threshold=0.95).hit is True
    assert reloaded.lookup(encoder.encode(p2), threshold=0.95).hit is False


def test_semantic_cache_ttl_expiration(tmp_path: Path) -> None:
    cache = SemanticCache(db_path=tmp_path / "cache.db", dim=4, ttl_seconds=1, max_entries=5)
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cache.put("hello", vec, "world", "slm", 2, 1)
    assert cache.lookup(vec, threshold=0.9).hit is True

    time.sleep(1.1)
    expired = cache.lookup(vec, threshold=0.9)
    assert expired.hit is False
    assert cache.stats()["entries"] == 0
