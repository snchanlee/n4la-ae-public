PYTHON ?= python3
OUTPUT ?= results/cache-benchmark
.DEFAULT_GOAL := help
.PHONY: help doctor test benchmark lint format
help:
	@$(PYTHON) reproduce.py --help
doctor:
	$(PYTHON) run.py doctor
test:
	$(PYTHON) -m pytest tests

.PHONY: paper paper-plan paper-check
paper:
	$(PYTHON) reproduce.py
paper-plan:
	$(PYTHON) reproduce.py --profile full --scope all --models all --plan
paper-check:
	$(PYTHON) reproduce.py --check
benchmark:
	$(PYTHON) tools/benchmark_cache.py --output "$(OUTPUT)"

lint:
	black --check n4la_ae tests tools run.py worker.py
	ruff check .
format:
	black n4la_ae tests tools run.py worker.py

.PHONY: lint-backend-modules
lint-backend-modules:
	black --check --force-exclude '/(external|runtime_legacy)/' runtime/sms/pruning runtime/sms/evaluation runtime/sms/cli
	ruff check --isolated --select F401,F821,I runtime/sms/pruning runtime/sms/evaluation runtime/sms/cli

.PHONY: configure quick quick-plan evaluate-all full-plan
configure:
	PYTHON="$(PYTHON)" bash scripts/configure.sh --profile quick --save-config results/evaluation-config.json
quick:
	PYTHON="$(PYTHON)" bash scripts/quickcheck.sh
quick-plan:
	PYTHON="$(PYTHON)" bash scripts/quickcheck.sh --dry-run
full-plan:
	PYTHON="$(PYTHON)" bash scripts/evaluate_all.sh --dry-run
evaluate-all:
	PYTHON="$(PYTHON)" bash scripts/evaluate_all.sh

.PHONY: reasoning-quick reasoning-full reasoning-plan
reasoning-quick:
	PYTHON="$(PYTHON)" bash scripts/reasoning_check.sh quick
reasoning-full:
	PYTHON="$(PYTHON)" bash scripts/reasoning_check.sh full
reasoning-plan:
	PYTHON="$(PYTHON)" bash scripts/reasoning_check.sh quick --dry-run
