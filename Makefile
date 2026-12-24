PYTHON := venv-core/bin/python
RUFF := venv-core/bin/ruff

.PHONY: help test lint fmt vram profile

help:
	@echo "LocalForge targets:"
	@echo "  make test     - Run offline pytest suite inside venv-core"
	@echo "  make lint     - Run ruff linter across src/, tests/, and scripts/"
	@echo "  make fmt      - Check formatting with ruff format --check"
	@echo "  make vram     - Print compact live RTX 2050 VRAM/temp/util snapshot"
	@echo "  make profile  - Re-run hardware baseline profiler -> evals/phase_0/baseline.json"

test:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PYTHON) -m pytest tests -q

lint:
	$(RUFF) check src tests scripts

fmt:
	$(RUFF) format --check src tests scripts

vram:
	nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu --format=csv

profile:
	$(PYTHON) scripts/profile_hw.py --output evals/phase_0/baseline.json
