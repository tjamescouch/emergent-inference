# constraints

global rules governing identity, mathematical notation, dual-oracle verification, evaluation locks, and compute hygiene across `emergent-inference`.

## identity

- umbrella studio and research engine: **Thoughtscape** (`https://github.com/tjamescouch/thoughtscape`).
- every specification document inside `owl/` must be reachable from [product.md](product.md) with zero orphan files and zero broken relative links.

## stack

- python 3.11+ (`emergent_inference/`, `scripts/`, `tests/`), PyTorch, HuggingFace `transformers`, `scikit-learn`, `scipy`, `numpy`, and `z3-solver`.
- Selection Calculus (`sel`) and `sel2metal` Apple Silicon Metal shader compilation for native tensor-program training and syntax-tree ablation.
- `src/` contains **only** pure `.sel` Selection Calculus source files ([`src/models/`](../src/models/)). never place `.py` or non-`.sel` files inside `src/`.

## math and sel notation

- every Selection Calculus objective in `owl/` follows the Thoughtscape **TeX-above-SEL** house rule: render a crisp ```` ```math ```` display equation block immediately above its corresponding ```` ```sel ```` program block so symbolic definitions and executable Selection Calculus stay in 1-to-1 correspondence.

## evaluation locks

> locked evaluation files `data/eval/in_distribution.jsonl`, `data/eval/deeper.jsonl`, `data/eval/reworded.jsonl`, and `data/eval/external.jsonl` must match the exact SHA-256 digests recorded in [`data/eval/manifest.json`](../data/eval/manifest.json).

- all training problem seeds must satisfy `seed < 1_000_000` (`TRAIN_SEED_CEILING`), strictly disjoint from evaluation seeds (`>= 1_000_000`).
- never leak ground-truth labels, solver derivations, or evaluation problems into two-player RL episodes (`N`, `G-Ungrounded`, `G-Cold`, `G-free`, `G-KL`).

## dual-oracle standard

- honor the Thoughtscape Universal Dual-Oracle Differential Standard: every deduction audit runs our internal solver ([`emergent_inference/logic.py`](../emergent_inference/logic.py) `forward_chain`) side-by-side against independent reference solvers (`2^m` brute-force Clark-completion truth-table enumeration and `z3.Solver` multi-entity SAT/SMT in [`emergent_inference/dual_oracle.py`](../emergent_inference/dual_oracle.py)).
- any disagreement (`> 0` mismatched verdicts across `forward_chain`, truth-table enumeration, and Z3 SAT) is a blocking defect.

## compute and security hygiene

- batch training and sweep workloads run politely under lowered priority (`nice -n 15`) and bounded thread pools (`OMP_NUM_THREADS=2`), leaving zero orphan worker processes.
- zero secrets, tokens, SSH keys, or personal email addresses may appear in repository files, artifacts, or test outputs (`/opt/homebrew/bin/gitleaks detect` must report `0` leaks).
