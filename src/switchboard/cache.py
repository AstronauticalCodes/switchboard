import sqlite3
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class CacheEntry:
    id: int
    prompt: str
    response: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    created_at: float
    last_accessed: float


@dataclass
class CacheLookupResult:
    hit: bool
    entry: CacheEntry | None
    similarity: float
    latency_ms: float


class SemanticCache:
    def __init__(
        self,
        db_path: Path,
        dim: int = 384,
        ttl_seconds: int = 3600,
        max_entries: int = 2048,
    ) -> None:
        self.db_path = db_path
        self.dim = dim
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: OrderedDict[int, CacheEntry] = OrderedDict()
        self._vectors: dict[int, np.ndarray] = {}
        self._id_order: list[int] = []
        self._matrix = np.zeros((0, dim), dtype=np.float32)
        self._hits = 0
        self._misses = 0
        self._init_db()
        self._load_from_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    last_accessed REAL NOT NULL
                )
                """
            )

    def _load_from_db(self) -> None:
        now = time.time()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, prompt, response, model, prompt_tokens, completion_tokens,
                       embedding, created_at, last_accessed
                FROM semantic_cache
                ORDER BY last_accessed ASC
                """
            ).fetchall()

        expired_ids: list[int] = []
        for row in rows:
            entry_id, prompt, response, model, p_tok, c_tok, blob, created_at, last_accessed = row
            if now - float(created_at) > self.ttl_seconds:
                expired_ids.append(int(entry_id))
                continue
            vec = np.frombuffer(blob, dtype=np.float32).copy()
            if vec.shape[0] != self.dim:
                continue
            entry = CacheEntry(
                id=int(entry_id),
                prompt=str(prompt),
                response=str(response),
                model=str(model),
                prompt_tokens=int(p_tok),
                completion_tokens=int(c_tok),
                created_at=float(created_at),
                last_accessed=float(last_accessed),
            )
            self._entries[entry.id] = entry
            self._vectors[entry.id] = vec

        if expired_ids:
            with self._connect() as conn:
                conn.executemany("DELETE FROM semantic_cache WHERE id = ?", [(i,) for i in expired_ids])

        self._enforce_capacity()
        self._rebuild_matrix()

    def _rebuild_matrix(self) -> None:
        self._id_order = list(self._entries.keys())
        if not self._id_order:
            self._matrix = np.zeros((0, self.dim), dtype=np.float32)
            return
        self._matrix = np.stack([self._vectors[entry_id] for entry_id in self._id_order], axis=0)

    def _enforce_capacity(self) -> None:
        evicted: list[int] = []
        while len(self._entries) > self.max_entries:
            oldest_id, _ = self._entries.popitem(last=False)
            self._vectors.pop(oldest_id, None)
            evicted.append(oldest_id)
        if evicted:
            with self._connect() as conn:
                conn.executemany("DELETE FROM semantic_cache WHERE id = ?", [(i,) for i in evicted])

    def _purge_expired(self, now: float) -> None:
        expired = [
            entry_id
            for entry_id, entry in self._entries.items()
            if now - entry.created_at > self.ttl_seconds
        ]
        if not expired:
            return
        for entry_id in expired:
            self._entries.pop(entry_id, None)
            self._vectors.pop(entry_id, None)
        with self._connect() as conn:
            conn.executemany("DELETE FROM semantic_cache WHERE id = ?", [(i,) for i in expired])
        self._rebuild_matrix()

    def lookup(self, embedding: np.ndarray, threshold: float) -> CacheLookupResult:
        start = time.perf_counter()
        now = time.time()
        self._purge_expired(now)

        if self._matrix.shape[0] == 0:
            self._misses += 1
            return CacheLookupResult(
                hit=False,
                entry=None,
                similarity=0.0,
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        query_vec = np.asarray(embedding, dtype=np.float32)
        norm = float(np.linalg.norm(query_vec))
        if norm > 0.0:
            query_vec = query_vec / norm

        scores = self._matrix @ query_vec
        best_idx = int(np.argmax(scores))
        best_sim = float(scores[best_idx])

        if best_sim >= threshold:
            entry_id = self._id_order[best_idx]
            entry = self._entries[entry_id]
            entry.last_accessed = now
            self._entries.move_to_end(entry_id)
            with self._connect() as conn:
                conn.execute(
                    "UPDATE semantic_cache SET last_accessed = ? WHERE id = ?",
                    (now, entry_id),
                )
            self._hits += 1
            return CacheLookupResult(
                hit=True,
                entry=entry,
                similarity=best_sim,
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        self._misses += 1
        return CacheLookupResult(
            hit=False,
            entry=None,
            similarity=best_sim,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    def put(
        self,
        prompt: str,
        embedding: np.ndarray,
        response: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> CacheEntry:
        now = time.time()
        vec = np.asarray(embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO semantic_cache (
                    prompt, response, model, prompt_tokens, completion_tokens,
                    embedding, created_at, last_accessed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prompt,
                    response,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    vec.tobytes(),
                    now,
                    now,
                ),
            )
            entry_id = int(cursor.lastrowid or 0)

        entry = CacheEntry(
            id=entry_id,
            prompt=prompt,
            response=response,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            created_at=now,
            last_accessed=now,
        )
        self._entries[entry_id] = entry
        self._vectors[entry_id] = vec
        self._entries.move_to_end(entry_id)
        self._enforce_capacity()
        self._rebuild_matrix()
        return entry

    def clear(self) -> None:
        self._entries.clear()
        self._vectors.clear()
        self._id_order.clear()
        self._matrix = np.zeros((0, self.dim), dtype=np.float32)
        self._hits = 0
        self._misses = 0
        with self._connect() as conn:
            conn.execute("DELETE FROM semantic_cache")

    def stats(self) -> dict[str, float | int]:
        total = self._hits + self._misses
        hit_rate = (self._hits / total) if total > 0 else 0.0
        return {
            "entries": len(self._entries),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
        }
