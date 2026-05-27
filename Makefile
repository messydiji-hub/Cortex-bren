.PHONY: help install dev test lint format docs serve docker clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install package
	pip install -e .

dev:  ## Install with dev dependencies
	pip install -e ".[dev]"

test:  ## Run tests
	pytest tests/ -v --tb=short --cov=cortex --cov-report=term-missing

lint:  ## Run linter
	ruff check cortex/ tests/

format:  ## Format code
	ruff format cortex/ tests/

typecheck:  ## Run type checking
	mypy cortex/

docs:  ## Build documentation
	mkdocs build

serve:  ## Start development server
	uvicorn cortex.api.server:create_app --reload --host 0.0.0.0 --port 8000

docker:  ## Build Docker image
	docker-compose build

docker-up:  ## Start Docker services
	docker-compose up -d

docker-down:  ## Stop Docker services
	docker-compose down

clean:  ## Clean build artifacts
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

benchmark:  ## Run benchmarks
	python scripts/benchmark.py

all: lint typecheck test  ## Run all checks
