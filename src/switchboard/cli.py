import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import click
import uvicorn
from rich.console import Console
from rich.table import Table

from switchboard.app import create_app
from switchboard.benchmark import run_ablation
from switchboard.config import Settings
from switchboard.train import train_router

console = Console()


@click.group()
def main() -> None:
    pass


@main.command()
@click.option("--epochs", default=40, type=int, show_default=True)
@click.option("--batch-size", default=32, type=int, show_default=True)
@click.option("--lr", default=2e-3, type=float, show_default=True)
@click.option(
    "--backend",
    type=click.Choice(["sentence_transformers", "hash"]),
    default=None,
)
def train(
    epochs: int,
    batch_size: int,
    lr: float,
    backend: Literal["sentence_transformers", "hash"] | None,
) -> None:
    settings = Settings()
    metrics = train_router(
        settings=settings,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        backend_override=backend,
    )
    console.print_json(json.dumps(asdict(metrics), indent=2))


@main.command(name="eval")
@click.option("--eval-file", type=Path, default=None)
@click.option("--output", type=Path, default=Path("results/ablation_summary.csv"))
@click.option("--chart", type=Path, default=Path("assets/pareto_chart.png"))
@click.option(
    "--backend",
    type=click.Choice(["sentence_transformers", "hash"]),
    default=None,
)
def evaluate(
    eval_file: Path | None,
    output: Path,
    chart: Path,
    backend: Literal["sentence_transformers", "hash"] | None,
) -> None:
    settings = Settings()
    df = run_ablation(
        settings=settings,
        eval_path=eval_file,
        output_csv=output,
        chart_path=chart,
        backend_override=backend,
    )

    table = Table(title="Switchboard Controlled Ablation Benchmark")
    for col in (
        "strategy",
        "accuracy_pct",
        "accuracy_retention_pct",
        "cost_savings_pct",
        "cache_hit_rate_pct",
        "false_cache_hits",
        "p50_latency_ms",
        "p95_latency_ms",
    ):
        table.add_column(col)

    for _, row in df.iterrows():
        table.add_row(
            str(row["strategy"]),
            f"{row['accuracy_pct']:.2f}%",
            f"{row['accuracy_retention_pct']:.2f}%",
            f"{row['cost_savings_pct']:.2f}%",
            f"{row['cache_hit_rate_pct']:.2f}%",
            str(int(row["false_cache_hits"])),
            f"{row['p50_latency_ms']:.1f}",
            f"{row['p95_latency_ms']:.1f}",
        )
    console.print(table)
    console.print(f"Saved summary CSV: {output}")
    console.print(f"Saved Pareto chart: {chart}")


@main.command()
@click.option("--host", default="0.0.0.0", type=str, show_default=True)
@click.option("--port", default=8000, type=int, show_default=True)
def serve(host: str, port: int) -> None:
    app = create_app()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
