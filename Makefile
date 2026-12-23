PYTHON ?= python3
PYTHONPATH := src

.PHONY: reproduce env check-env test phase1 phase2 phase3 phase4 clean

## Single entry point to reproduce the locked experiment end-to-end.
reproduce: check-env phase1 phase3 phase4

## Create a local virtual environment and install pinned dependencies.
env:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.lock.txt
	.venv/bin/pip install --no-deps -e .

## Verify Python and pinned package versions without allocating accelerator memory.
check-env:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli check-env

## Run unit and property tests.
test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q

## Phase 1: run generator/solver tests, bag-of-words artefact check, and verify/generate eval sets.
phase1: test
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli phase1

## Phase 2: score P, train N/S on seed 0, and run depth-1 G-KL sweep on seed 0.
phase2:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli phase2

## Phase 3: verify lock hashes and train all 6 arms across 5 seeds (depths 1-3).
phase3:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli phase3

## Phase 4: evaluate all arms on the 4 locked sets, run drift/shuffle checks, and write docs/RESULTS.md.
phase4:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m emergent_inference.cli phase4

clean:
	rm -rf build dist src/*.egg-info .pytest_cache
