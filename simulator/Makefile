PYTHON ?= python3
OUTPUT ?= results/smoke
WORKERS ?= 2
.DEFAULT_GOAL := help
.PHONY: help smoke full report verify
help:
	@$(PYTHON) reproduce.py --help
smoke:
	$(PYTHON) reproduce.py smoke --output "$(OUTPUT)"
full:
	$(PYTHON) reproduce.py full --output "$(OUTPUT)" --workers "$(WORKERS)"
report:
	$(PYTHON) reproduce.py report --output "$(OUTPUT)"
verify:
	$(PYTHON) reproduce.py verify --output "$(OUTPUT)"

.PHONY: lint format-check
lint:
	ruff check reproduce.py simulator tests tools
format-check:
	black --check reproduce.py simulator tests tools

.PHONY: test
test:
	$(PYTHON) -m unittest discover -s tests -v
