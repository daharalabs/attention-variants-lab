.DEFAULT_GOAL := help
.PHONY: help setup lint format typecheck test test-unit test-integration test-regression cov figures clean

UV ?= uv
# Extra flags for `uv sync`, e.g. `make setup SYNC_ARGS="--extra cpu"` for a small CPU-only torch.
SYNC_ARGS ?=
RUN := $(UV) run

help: ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

setup: ## Install all dependencies (no gpu/modal extras) and the git hooks
	$(UV) sync --all-groups $(SYNC_ARGS)
	$(RUN) pre-commit install

lint: ## Ruff lint plus format check
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format: ## Auto-fix lint issues and format the code
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

typecheck: ## Static type check with mypy
	$(RUN) mypy

test: ## Run unit, integration and regression tests
	$(RUN) pytest

test-unit: ## Run unit tests only
	$(RUN) pytest -m unit

test-integration: ## Run integration tests only
	$(RUN) pytest -m integration

test-regression: ## Run regression tests only
	$(RUN) pytest -m regression

cov: ## Run all tests with a coverage report (also writes coverage.xml)
	$(RUN) pytest \
		--cov=attnlab --cov-report=term-missing --cov-report=xml

figures: ## Regenerate the README figures in assets/readme (needs the figures dependency group)
	$(RUN) --group figures python scripts/make_figures.py all

clean: ## Remove caches and build artefacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache .hypothesis dist build htmlcov coverage.xml .coverage
	find . -type d -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
	find . -type d -name '*.egg-info' -not -path './.venv/*' -prune -exec rm -rf {} +
