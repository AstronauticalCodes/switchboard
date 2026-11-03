.PHONY: sync train eval serve test lint typecheck

sync:
	uv sync --dev

train:
	uv run switchboard train

eval:
	uv run switchboard eval

serve:
	uv run switchboard serve --port 8000

test:
	uv run pytest -v tests/

lint:
	uv run ruff check .

typecheck:
	uv run mypy
