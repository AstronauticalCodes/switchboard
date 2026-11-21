import json
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

from switchboard.cache import SemanticCache
from switchboard.config import Settings
from switchboard.embeddings import EmbeddingEncoder
from switchboard.router import PromptRouter

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class EvalSample:
    id: str
    cluster_id: str
    category: str
    prompt: str
    needs_frontier: int
    slm_correct: bool
    llm_correct: bool
    prompt_tokens: int
    completion_tokens: int


@dataclass
class StrategyConfig:
    name: str
    mode: Literal["always_llm", "always_slm", "heuristic", "cache_only", "router_only", "switchboard"]
    cache_threshold: float | None
    route_threshold: float | None


@dataclass
class StrategyResult:
    strategy: str
    cache_threshold: str
    route_threshold: str
    total_prompts: int
    accuracy_pct: float
    accuracy_retention_pct: float
    cost_usd: float
    cost_savings_pct: float
    cache_hit_rate_pct: float
    slm_rate_pct: float
    llm_rate_pct: float
    false_cache_hits: int
    p50_latency_ms: float
    p95_latency_ms: float


DEFAULT_STRATEGIES: list[StrategyConfig] = [
    StrategyConfig("always_llm", "always_llm", None, None),
    StrategyConfig("always_slm", "always_slm", None, None),
    StrategyConfig("length_heuristic", "heuristic", None, None),
    StrategyConfig("cache_only", "cache_only", 0.86, None),
    StrategyConfig("router_only", "router_only", None, 0.50),
    StrategyConfig("switchboard", "switchboard", 0.86, 0.50),
]


def load_eval_suite(path: Path) -> list[EvalSample]:
    samples: list[EvalSample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            samples.append(
                EvalSample(
                    id=str(raw["id"]),
                    cluster_id=str(raw["cluster_id"]),
                    category=str(raw["category"]),
                    prompt=str(raw["prompt"]),
                    needs_frontier=int(raw["needs_frontier"]),
                    slm_correct=bool(raw["slm_correct"]),
                    llm_correct=bool(raw["llm_correct"]),
                    prompt_tokens=int(raw["prompt_tokens"]),
                    completion_tokens=int(raw["completion_tokens"]),
                )
            )
    return samples


def _simulated_model_latency_ms(is_slm: bool, completion_tokens: int) -> float:
    base = 115.0 if is_slm else 580.0
    per_token = 1.1 if is_slm else 3.4
    return base + completion_tokens * per_token


def run_ablation(
    settings: Settings,
    eval_path: Path | None = None,
    output_csv: Path | None = None,
    chart_path: Path | None = None,
    backend_override: Literal["sentence_transformers", "hash"] | None = None,
) -> pd.DataFrame:
    target_eval = eval_path or settings.eval_data_path
    target_csv = output_csv or (settings.results_dir / "ablation_summary.csv")
    samples = load_eval_suite(target_eval)

    backend = backend_override or settings.embedding_backend
    encoder = EmbeddingEncoder(
        backend=backend,
        model_name=settings.embedding_model,
        dim=settings.embedding_dim,
    )
    embeddings = encoder.encode_batch([s.prompt for s in samples])
    router = PromptRouter(encoder=encoder, weights_path=settings.router_weights_path)

    llm_baseline_cost = sum(
        settings.estimate_cost(settings.llm_model, s.prompt_tokens, s.completion_tokens)
        for s in samples
    )
    llm_baseline_acc = sum(1 for s in samples if s.llm_correct) / len(samples) * 100.0

    rows: list[StrategyResult] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for cfg in DEFAULT_STRATEGIES:
            cache = SemanticCache(
                db_path=tmp_root / f"{cfg.name}.db",
                dim=encoder.dim,
                ttl_seconds=settings.cache_ttl_seconds,
                max_entries=settings.cache_max_entries,
            )
            cached_meta: dict[int, tuple[str, bool]] = {}

            correct_count = 0
            total_cost = 0.0
            cache_hits = 0
            false_cache_hits = 0
            slm_calls = 0
            llm_calls = 0
            latencies: list[float] = []

            use_cache = cfg.mode in ("cache_only", "switchboard") and cfg.cache_threshold is not None
            use_router = cfg.mode in ("router_only", "switchboard")

            for idx, sample in enumerate(samples):
                emb = embeddings[idx]
                overhead_ms = 0.0

                if use_cache and cfg.cache_threshold is not None:
                    embed_t0 = time.perf_counter()
                    _ = float(emb[0])
                    overhead_ms += (time.perf_counter() - embed_t0) * 1000.0 + 3.2
                    lookup = cache.lookup(emb, threshold=cfg.cache_threshold)
                    overhead_ms += lookup.latency_ms
                    if lookup.hit and lookup.entry is not None:
                        cache_hits += 1
                        cached_cluster, cached_correct = cached_meta[lookup.entry.id]
                        if cached_cluster == sample.cluster_id:
                            is_correct = cached_correct
                        else:
                            is_correct = False
                            false_cache_hits += 1
                        correct_count += int(is_correct)
                        latencies.append(overhead_ms)
                        continue

                if cfg.mode in ("always_llm", "cache_only"):
                    use_frontier = True
                elif cfg.mode == "always_slm":
                    use_frontier = False
                elif cfg.mode == "heuristic":
                    use_frontier = len(sample.prompt.split()) > 18
                elif use_router:
                    threshold = cfg.route_threshold if cfg.route_threshold is not None else 0.50
                    decision = router.route(sample.prompt, threshold=threshold, embedding=emb)
                    use_frontier = decision.use_frontier
                    overhead_ms += decision.latency_ms
                else:
                    use_frontier = True

                model_name = settings.llm_model if use_frontier else settings.slm_model
                is_correct = sample.llm_correct if use_frontier else sample.slm_correct
                cost = settings.estimate_cost(
                    model_name,
                    sample.prompt_tokens,
                    sample.completion_tokens,
                )
                model_latency = _simulated_model_latency_ms(
                    is_slm=not use_frontier,
                    completion_tokens=sample.completion_tokens,
                )

                if use_frontier:
                    llm_calls += 1
                else:
                    slm_calls += 1

                if use_cache:
                    entry = cache.put(
                        prompt=sample.prompt,
                        embedding=emb,
                        response=f"{sample.id}:{model_name}",
                        model=model_name,
                        prompt_tokens=sample.prompt_tokens,
                        completion_tokens=sample.completion_tokens,
                    )
                    cached_meta[entry.id] = (sample.cluster_id, is_correct)

                correct_count += int(is_correct)
                total_cost += cost
                latencies.append(overhead_ms + model_latency)

            n = len(samples)
            acc_pct = (correct_count / n) * 100.0
            retention_pct = (acc_pct / llm_baseline_acc) * 100.0 if llm_baseline_acc > 0 else 0.0
            savings_pct = (
                ((llm_baseline_cost - total_cost) / llm_baseline_cost) * 100.0
                if llm_baseline_cost > 0
                else 0.0
            )
            p50 = float(np.percentile(latencies, 50))
            p95 = float(np.percentile(latencies, 95))

            rows.append(
                StrategyResult(
                    strategy=cfg.name,
                    cache_threshold=(
                        f"{cfg.cache_threshold:.2f}" if cfg.cache_threshold is not None else "-"
                    ),
                    route_threshold=(
                        f"{cfg.route_threshold:.2f}" if cfg.route_threshold is not None else "-"
                    ),
                    total_prompts=n,
                    accuracy_pct=round(acc_pct, 2),
                    accuracy_retention_pct=round(retention_pct, 2),
                    cost_usd=round(total_cost, 6),
                    cost_savings_pct=round(savings_pct, 2),
                    cache_hit_rate_pct=round((cache_hits / n) * 100.0, 2),
                    slm_rate_pct=round((slm_calls / n) * 100.0, 2),
                    llm_rate_pct=round((llm_calls / n) * 100.0, 2),
                    false_cache_hits=false_cache_hits,
                    p50_latency_ms=round(p50, 1),
                    p95_latency_ms=round(p95, 1),
                )
            )

    df = pd.DataFrame([asdict(r) for r in rows])
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_csv, index=False)

    if chart_path is not None:
        generate_pareto_chart(df, chart_path)

    return df


def generate_pareto_chart(df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="darkgrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(color="#334155", linestyle="--", linewidth=0.6, alpha=0.7)

    palette = {
        "always_llm": "#94a3b8",
        "always_slm": "#f97316",
        "length_heuristic": "#eab308",
        "cache_only": "#38bdf8",
        "router_only": "#a855f7",
        "switchboard": "#22c55e",
    }

    offsets = {
        "always_llm": (-4, 10),
        "always_slm": (-58, 12),
        "length_heuristic": (-20, 14),
        "cache_only": (-10, 11),
        "router_only": (-22, -18),
        "switchboard": (12, 4),
    }

    for _, row in df.iterrows():
        name = str(row["strategy"])
        color = palette.get(name, "#38bdf8")
        marker = "*" if name == "switchboard" else "o"
        size = 280 if name == "switchboard" else 115
        ax1.scatter(
            row["cost_savings_pct"],
            row["accuracy_retention_pct"],
            color=color,
            s=size,
            marker=marker,
            edgecolors="#0f172a",
            linewidth=1.2,
            zorder=4,
        )
        dx, dy = offsets.get(name, (8, 8))
        ax1.annotate(
            name,
            (row["cost_savings_pct"], row["accuracy_retention_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.8,
            color="#f8fafc",
            fontweight="bold" if name == "switchboard" else "normal",
        )

    ax1.set_title("Cost Savings vs. Accuracy Retention", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Cost Savings vs. Always-LLM (%)")
    ax1.set_ylabel("Accuracy Retention vs. Always-LLM (%)")
    ax1.set_xlim(-8, 102)
    ax1.set_ylim(58, 108)

    x = np.arange(len(df))
    width = 0.36
    ax2.bar(x - width / 2, df["p50_latency_ms"], width, label="p50 (ms)", color="#38bdf8")
    ax2.bar(x + width / 2, df["p95_latency_ms"], width, label="p95 (ms)", color="#6366f1")
    ax2.set_title("Latency Profile by Strategy", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Latency (ms)")
    ax2.set_ylim(0, 1240)
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [str(s) for s in df["strategy"]],
        rotation=20,
        ha="right",
        fontsize=8.5,
    )
    legend = ax2.legend(
        loc="upper right",
        ncol=2,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#f8fafc",
    )
    legend.get_frame().set_alpha(0.9)

    fig.suptitle(
        "Switchboard Controlled Ablation (120 Held-Out Prompts)",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path
