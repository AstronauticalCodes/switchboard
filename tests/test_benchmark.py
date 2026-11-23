from pathlib import Path

from switchboard.benchmark import load_eval_suite, run_ablation
from switchboard.config import Settings
from switchboard.train import train_router


def test_eval_suite_size_and_ablation(tmp_path: Path) -> None:
    samples = load_eval_suite(Path("data/eval_suite.jsonl"))
    assert len(samples) == 120

    weights_path = tmp_path / "router.pt"
    csv_path = tmp_path / "ablation.csv"
    chart_path = tmp_path / "pareto.png"

    settings = Settings(
        embedding_backend="hash",
        embedding_dim=128,
        train_data_path=Path("data/routing_train.jsonl"),
        eval_data_path=Path("data/eval_suite.jsonl"),
        router_weights_path=weights_path,
    )
    train_router(settings, epochs=20, batch_size=32, lr=3e-3, seed=42)

    df = run_ablation(settings, output_csv=csv_path, chart_path=chart_path)
    assert csv_path.exists()
    assert chart_path.exists()
    assert len(df) == 6

    sb = df.loc[df["strategy"] == "switchboard"].iloc[0]
    router_only = df.loc[df["strategy"] == "router_only"].iloc[0]
    always_slm = df.loc[df["strategy"] == "always_slm"].iloc[0]
    assert sb["accuracy_pct"] > always_slm["accuracy_pct"]
    assert sb["cost_savings_pct"] >= router_only["cost_savings_pct"]
    assert sb["cost_savings_pct"] >= 15.0

    repeat_eval = tmp_path / "repeat_eval.jsonl"
    first_lines = Path("data/eval_suite.jsonl").read_text(encoding="utf-8").splitlines()[:2]
    repeat_eval.write_text("\n".join([*first_lines, *first_lines]) + "\n", encoding="utf-8")
    repeat_df = run_ablation(settings, eval_path=repeat_eval, output_csv=tmp_path / "r.csv")
    repeat_sb = repeat_df.loc[repeat_df["strategy"] == "switchboard"].iloc[0]
    assert repeat_sb["cache_hit_rate_pct"] == 50.0
