import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from switchboard.embeddings import EmbeddingEncoder, resolve_torch_device

STRUCTURAL_FEATURE_DIM = 6

CODE_KEYWORDS = (
    "def ",
    "class ",
    "import ",
    "select ",
    "async ",
    "function ",
    "```",
    "traceback",
    "mutex",
    "deadlock",
    "sql",
    "regex",
    "algorithm",
    "big-o",
)

REASONING_KEYWORDS = (
    "step by step",
    "prove",
    "derive",
    "trade-off",
    "tradeoff",
    "design",
    "optimize",
    "debug",
    "complexity",
    "compare",
    "architecture",
    "edge case",
    "race condition",
    "probability",
    "constraint",
)


def extract_structural_features(prompt: str) -> np.ndarray:
    lower = prompt.lower()
    char_len = min(math.log1p(len(prompt)) / 8.0, 1.0)
    word_count = min(len(prompt.split()) / 120.0, 1.0)
    code_hits = sum(1 for kw in CODE_KEYWORDS if kw in lower)
    code_score = min(code_hits / 3.0, 1.0)
    math_hits = len(re.findall(r"[=+\-*/^<>]|\b(?:sum|integral|matrix|eigen|modulo)\b", lower))
    math_score = min(math_hits / 5.0, 1.0)
    reasoning_hits = sum(1 for kw in REASONING_KEYWORDS if kw in lower)
    reasoning_score = min(reasoning_hits / 3.0, 1.0)
    depth_hits = prompt.count("?") + prompt.count(";") + len(re.findall(r"\b[1-9]\.", prompt))
    depth_score = min(depth_hits / 4.0, 1.0)
    return np.array(
        [char_len, word_count, code_score, math_score, reasoning_score, depth_score],
        dtype=np.float32,
    )


def build_feature_vector(embedding: np.ndarray, prompt: str) -> np.ndarray:
    structural = extract_structural_features(prompt)
    return np.concatenate([np.asarray(embedding, dtype=np.float32), structural], axis=0)


class RouterNet(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class RouteDecision:
    use_frontier: bool
    probability: float
    latency_ms: float


class PromptRouter:
    def __init__(
        self,
        encoder: EmbeddingEncoder,
        weights_path: Path | None = None,
        device: str | None = None,
    ) -> None:
        self.encoder = encoder
        self.device = device or resolve_torch_device()
        self.input_dim = encoder.dim + STRUCTURAL_FEATURE_DIM
        self.model = RouterNet(self.input_dim).to(self.device)
        self.metrics: dict[str, Any] = {}
        self.trained = False
        if weights_path is not None and weights_path.exists():
            self.load(weights_path)
        self.model.eval()

    def load(self, weights_path: Path) -> None:
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        ckpt_dim = int(checkpoint["input_dim"])
        if ckpt_dim != self.input_dim:
            self.input_dim = ckpt_dim
            self.model = RouterNet(self.input_dim).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.trained = True

    def predict_proba(self, prompt: str, embedding: np.ndarray | None = None) -> float:
        emb = embedding if embedding is not None else self.encoder.encode(prompt)
        features = build_feature_vector(emb, prompt)
        tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logit = self.model(tensor)
            prob = torch.sigmoid(logit).item()
        return float(prob)

    def route(
        self,
        prompt: str,
        threshold: float = 0.50,
        embedding: np.ndarray | None = None,
    ) -> RouteDecision:
        start = time.perf_counter()
        prob = self.predict_proba(prompt, embedding=embedding)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return RouteDecision(
            use_frontier=prob >= threshold,
            probability=prob,
            latency_ms=latency_ms,
        )
