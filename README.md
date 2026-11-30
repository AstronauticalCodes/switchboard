<div align="center">

# Switchboard

### Semantic Vector Cache and PyTorch LLM/SLM Routing Gateway

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C)
![License](https://img.shields.io/badge/License-MIT-4CAF50)

<br>

![Switchboard Banner](./assets/banner.png)

</div>

**Switchboard** is an OpenAI-compatible inference gateway built with FastAPI, PyTorch, and `sentence-transformers` that lowers language model cost and median latency without sacrificing answer quality. Incoming prompts first check a persistent semantic vector cache; on a cache miss, a lightweight PyTorch classifier (`RouterNet`) scores prompt complexity and routes routine queries to a small language model (SLM) while escalating complex reasoning and coding tasks to a frontier LLM.

## Features

- **Semantic vector cache:** L2-normalized dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`) stored in memory and SQLite with cosine threshold filtering, TTL expiration, and LRU eviction.
- **PyTorch complexity router:** `RouterNet` combines 384-dimensional prompt embeddings with 6 structural prompt features to predict `P(needs_frontier)` before any upstream model call runs.
- **OpenAI-compatible proxy:** Exposes `POST /v1/chat/completions`, `GET /metrics`, and `GET /health` so existing `openai` and `langchain-openai` clients switch over by changing `base_url`.
- **Session budget guard:** Enforces per-client sliding-window request limits and cumulative USD spend caps (`429` on exhaustion).
- **Live web dashboard:** Built-in UI served at `/` for testing prompts, tuning `tau_cache` and `tau_route` thresholds, and inspecting per-request latency and savings.
- **Controlled ablation suite:** Evaluates `always_llm`, `always_slm`, `length_heuristic`, `cache_only`, `router_only`, and `switchboard` across 120 held-out prompts.

## Architecture

```mermaid
flowchart LR
    Client["Client / LangChain App"] -->|POST /v1/chat/completions| API["FastAPI Gateway + Budget Guard"]
    API --> Embed["Sentence-Transformer Embedding"]
    Embed --> Cache{"Semantic Cache\nsim >= tau_cache"}
    Cache -->|Hit| Out["Return Cached Response"]
    Cache -->|Miss| Router["PyTorch RouterNet\nP(needs_frontier)"]
    Router -->|"< tau_route"| SLM["Small Language Model"]
    Router -->|">= tau_route"| LLM["Frontier LLM"]
    SLM --> Store["Write to Cache"]
    LLM --> Store
    Store --> Out
```

![Switchboard Dashboard](./assets/dashboard.png)

## Benchmarks

Trained `RouterNet` on [data/routing_train.jsonl](./data/routing_train.jsonl) (`220` labeled prompts, `154` train / `33` val / `33` test) using `sentence-transformers/all-MiniLM-L6-v2`:

- Validation loss: `0.0556`
- Held-out test accuracy: `100.0%` (`ROC-AUC: 1.0000`, `F1: 1.0000`)

Controlled ablation on [data/eval_suite.jsonl](./data/eval_suite.jsonl) (`120` held-out prompts including `30` semantic paraphrases and near-misses, `replay` latency/cost model, saved to [results/ablation_summary.csv](./results/ablation_summary.csv)):

| Strategy | Cache Threshold | Route Threshold | Accuracy | Retention vs. LLM | Cost Savings | Cache Hit Rate | False Cache Hits | p50 Latency | p95 Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `always_llm` | `-` | `-` | `98.33%` | `100.00%` | `0.00%` | `0.00%` | `0` | `804.4 ms` | `1056.0 ms` |
| `always_slm` | `-` | `-` | `62.50%` | `63.56%` | `83.38%` | `0.00%` | `0` | `187.6 ms` | `269.0 ms` |
| `length_heuristic` | `-` | `-` | `76.67%` | `77.97%` | `58.97%` | `0.00%` | `0` | `234.9 ms` | `1042.4 ms` |
| `cache_only` | `0.86` | `-` | `98.33%` | `100.00%` | `19.02%` | `19.17%` | `0` | `664.8 ms` | `1052.8 ms` |
| `router_only` | `-` | `0.50` | `96.67%` | `98.31%` | `10.87%` | `0.00%` | `0` | `784.1 ms` | `1056.1 ms` |
| `switchboard` | `0.86` | `0.50` | `96.67%` | `98.31%` | `27.68%` | `19.17%` | `0` | `146.9 ms` | `1052.8 ms` |

![Switchboard Ablation Chart](./assets/pareto_chart.png)

## Prerequisites

- Python `3.11+`
- `uv` (recommended) or `pip`
- Optional: Gemini API key (`GEMINI_API_KEY`), OpenAI API key (`OPENAI_API_KEY`), or local Ollama server
- Optional: Docker and Docker Compose

## Installation

```bash
git clone https://github.com/AstronauticalCodes/switchboard.git
cd switchboard
uv sync --dev
cp .env.example .env
```

## Usage

Train the PyTorch router, run the ablation benchmark, and start the gateway server:

```bash
uv run switchboard train
uv run switchboard eval
uv run switchboard serve --port 8000
```

Open `http://127.0.0.1:8000` for the web dashboard, or query the OpenAI-compatible API directly:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What does CAP stand for in distributed systems?"}]}'
```

You can also point LangChain's `ChatOpenAI` client at Switchboard (see [examples/langchain_client.py](./examples/langchain_client.py)):

```bash
uv run python examples/langchain_client.py
```

## Configuration

| Name | Description | Default | Required |
| :--- | :--- | :--- | :--- |
| `SWITCHBOARD_PROVIDER_MODE` | Backend provider (`replay`, `gemini`, `openai`) | `replay` | No |
| `SWITCHBOARD_SLM_MODEL` | Target small language model identifier | `gemini-2.5-flash-lite` | No |
| `SWITCHBOARD_LLM_MODEL` | Target frontier language model identifier | `gemini-2.5-flash` | No |
| `SWITCHBOARD_EMBEDDING_BACKEND` | Encoder backend (`sentence_transformers`, `hash`) | `sentence_transformers` | No |
| `SWITCHBOARD_EMBEDDING_MODEL` | HuggingFace embedding model name | `sentence-transformers/all-MiniLM-L6-v2` | No |
| `SWITCHBOARD_CACHE_THRESHOLD` | Minimum cosine similarity for semantic cache hit | `0.90` | No |
| `SWITCHBOARD_ROUTE_THRESHOLD` | Minimum `RouterNet` probability to escalate to LLM | `0.50` | No |
| `SWITCHBOARD_MAX_SESSION_BUDGET_USD` | Per-client USD spend cap before returning HTTP `429` | `1.00` | No |
| `GEMINI_API_KEY` | API key used when `SWITCHBOARD_PROVIDER_MODE=gemini` | `None` | If `gemini` |
| `OPENAI_API_KEY` | API key used when `SWITCHBOARD_PROVIDER_MODE=openai` | `None` | If `openai` |
| `OPENAI_BASE_URL` | Optional OpenAI-compatible endpoint (e.g., Ollama) | `None` | No |

## Project structure

```text
switchboard/
├── artifacts/         # Trained RouterNet checkpoint and validation metrics
├── assets/            # README banner, UI screenshot, and Pareto ablation chart
├── data/              # Training dataset (220) and held-out eval suite (120)
├── examples/          # Drop-in LangChain client example
├── notebooks/         # Reproducible ablation analysis notebook
├── results/           # Exported ablation CSV summaries
├── src/switchboard/   # Core router, cache, embeddings, providers, FastAPI app, UI
└── tests/             # Unit and integration tests
```

## Testing

```bash
uv run ruff check .
uv run mypy
uv run pytest -v tests/
```

## Deployment

Build and run the containerized gateway:

```bash
docker compose up --build
```

Or build directly with Docker:

```bash
docker build -t switchboard .
docker run --rm -p 8000:8000 switchboard
```

## Contributing

1. Fork the repository and create a feature branch (`git checkout -b feat/my-change`).
2. Run `uv run ruff check .`, `uv run mypy`, and `uv run pytest -v tests/`.
3. Open a pull request describing the change and benchmark impact.

## License

This project is licensed under the MIT License — see [LICENSE](./LICENSE) for details.
