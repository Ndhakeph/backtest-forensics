.PHONY: test lint types mutants stress real-engine recalculation reproduce check

lint:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts

types:
	uv run mypy

test:
	uv run pytest -n auto --cov=btforensics --cov-report=term-missing

mutants:
	uv run btf mutants

stress:
	uv run python scripts/stress.py --out reports/stress.md

real-engine:
	uv run --with backtesting==0.6.6 python scripts/real_engine.py --out reports/real-engine/backtesting-0.6.6.md

recalculation:
	uv run python scripts/recalculation.py

check: lint types test
	uv run python scripts/check_provenance.py --tracked
	uv run python scripts/check_provenance.py --history

reproduce:
	uv run --extra fetch python scripts/fetch_data.py --out .refetch
	uv run python scripts/same_data.py data/manifest.json .refetch/manifest.json
	mkdir -p data/raw && cp .refetch/raw/* data/raw/
	uv run btf mutants --r 32 --seed 0
	uv run btf casestudy --manifest data/manifest.json --out reports/case-study --commit $$(git rev-parse --short HEAD)
	git diff --stat -- reports/
