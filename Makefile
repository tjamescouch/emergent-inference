PYTHON ?= python3
PYTHONPATH := .
MPLCONFIGDIR ?= /tmp/emergent-inference-mpl
ARGS ?=
SEL_ARGS ?=

.PHONY: reproduce sel-reproduce menagerie ablate env check-env test phase1 throughput pilot phase2 phase3 phase4 sel-compile sel-throughput clean

## Single entry point to reproduce the locked Stream 1 (PyTorch) experiment end-to-end.
reproduce: check-env phase1 phase3 phase4

## Create a local virtual environment and install pinned dependencies.
env:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.lock.txt
	.venv/bin/pip install --no-deps -e .

## Verify Python packages and optional sel2metal compiler binary (CPU metadata only).
check-env:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli check-env

## Run full CPU-only unit, property, shortcut-battery, PyTorch, and sel2metal referee tests.
test:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q

## Phase 1: run tests, verify v2 eval-set hashes, BoW check, and 20,000-problem shortcut battery.
phase1: test
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli phase1 $(ARGS)

## Stream 1 (PyTorch): time 100 G-KL game steps on target accelerator and project Phase 3 hours.
throughput:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli throughput $(ARGS)

## Stream 1 (PyTorch): run depth-1 seed-0 budget ladder (1,200 -> 12,000 -> 120,000).
pilot:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli pilot $(ARGS)

## Stream 1 (PyTorch) Phase 2: score P, train N/S on seed 0, and run depth-1 G-KL sweep on seed 0.
phase2:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli phase2 $(ARGS)

## Stream 1 (PyTorch) Phase 3: verify lock hashes and train all 6 arms across 5 seeds.
phase3:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli phase3 $(ARGS)

## Stream 1 (PyTorch) Phase 4: evaluate all arms on the 4 locked sets, plot drift, write RESULTS.md.
phase4:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli phase4 $(ARGS)

## Stream 2 (sel / sel2metal): compile models/emergent_game.sel to standalone Apple Silicon .metal.
sel-compile:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli sel-compile $(SEL_ARGS)

## Stream 2 (sel / sel2metal): time G-KL game steps via sel2metal.
sel-throughput:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli sel-throughput $(SEL_ARGS)

clean:
	rm -rf build dist src/*.egg-info .pytest_cache

## Stream 2 (sel / sel2metal): full 6-arm reproduction writing docs/RESULTS_SEL.md (pass SEL_ARGS="--ckpt ...").
sel-reproduce: check-env phase1
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli sel-run $(SEL_ARGS)

## Menagerie signalling games & ablations (Games 1-3, Hint Ladder, RISC A1-A16 via sel2metal).
menagerie:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli menagerie $(SEL_ARGS)

## Formalized AST ablations over pure Selection Calculus models in src/models/*.sel.
ablate:
	MPLCONFIGDIR=$(MPLCONFIGDIR) PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/ablate_sel.py $(SEL_ARGS)
