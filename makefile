PYTHON = python3
UV = uv

install:
	$(UV) sync

run:
	$(UV) run $(PYTHON) -m src

debug: 
	$(UV) run $(PYTHON) -m pdb -m src/__main__.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

lint:
	$(UV) run flake8 src
	$(UV) run mypy src \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs


lint-strict:
	$(UV) run flake8 src
	$(UV) run mypy src --strict

.PHONY: install run debug clean lint lint-strict