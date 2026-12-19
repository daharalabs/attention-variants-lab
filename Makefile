.DEFAULT_GOAL := help
.PHONY: help setup lint format typecheck test test-unit test-integration test-regression cov clean

UV ?= uv
RUN := $(UV) run

help: ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

setup: ## Install all dependencies (CPU-safe, no gpu/modal extras) and the git hooks
	$(UV) sync --all-groups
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
	$(RUN) pytest tests/unit tests/integration tests/regression

test-unit: ## Run unit tests only
	$(RUN) pytest tests/unit

test-integration: ## Run integration tests only
	$(RUN) pytest tests/integration

test-regression: ## Run regression tests only
	$(RUN) pytest tests/regression

cov: ## Run all tests with a coverage report (also writes coverage.xml)
	$(RUN) pytest tests/unit tests/integration tests/regression \
		--cov=attnlab --cov-report=term-missing --cov-report=xml

clean: ## Remove caches and build artefacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache .hypothesis dist build htmlcov coverage.xml .coverage
	find . -type d -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
	find . -type d -name '*.egg-info' -not -path './.venv/*' -prune -exec rm -rf {} +
