.PHONY: lint
lint:
	python -m black --check --line-length 100 src
	python -m ruff check src
