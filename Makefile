.PHONY: test lint types mutants reproduce check

lint:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts

types:
	uv run mypy

test:
	uv run pytest --cov=btforensics --cov-report=term-missing

mutants:
	uv run btf mutants

check: lint types test
	uv run python scripts/check_provenance.py --tracked
	uv run python scripts/check_provenance.py --history

reproduce:
	@echo "reproduce: available from G4 (needs locally fetched data)"; exit 1
