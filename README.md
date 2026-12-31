# Emergent Inference

Can a small pretrained language model (~100M parameters) that already knows English acquire **transferable deductive inference** by playing a cooperative split-premise communication game under reinforcement learning, with no labelled reasoning traces?

Part of the [**Thoughtscape**](https://github.com/tjamescouch/thoughtscape) research studio, this repository implements the OWL specification in [**owl/product.md**](owl/product.md), the pre-registered experimental protocol in [docs/PLAN.md](docs/PLAN.md), the compiled study reports in [**results/README.md**](results/README.md) ([**results/deduction_sweep/**](results/deduction_sweep/README.md), [**results/menagerie/**](results/menagerie/README.md), [**results/twins_and_dreams/**](results/twins_and_dreams/README.md), and [**results/big_lily_scaling/**](results/big_lily_scaling/README.md)), the chronological lab notebook in [**docs/RUNNING_LOG.md**](docs/RUNNING_LOG.md), the multi-game Hint-Ladder & RISC signalling specification in [docs/MENAGERIE.md](docs/MENAGERIE.md), and the related-work synthesis in [docs/RELATED.md](docs/RELATED.md).

## Experimental Overview

- **Game (Generator v2):** Two weight-sharing copies of a small pretrained causal LM each receive half of a positive Horn-clause problem with two candidate chains (`chain 1`, `chain 2`) to a `yes`/`no` query. Both halves hold the rules of **both** chains, while each half's fair coin picks which chain its facts support (the other chain is a single-fact near miss reassigned to another entity, alongside firing and near-firing query-entity distractors, closing word-lookup and dangling-antecedent shortcuts). The Bayes-optimal single-agent accuracy is **50%**. Agents exchange 4 short messages (2 rounds, $\le 12$ tokens per message; $\le 24$ outgoing tokens per agent vs. $\ge 80$ premise tokens) before both emit `yes` or `no`.
- **Arms (equal problem budget, 5 seeds each):**
  - `P`: Pretrained base model (no training)
  - `N`: No-communication RL (messages blanked; verifies 50% split floor)
  - `S`: Supervised full-information direct (`yes`/`no` cross-entropy)
  - `S-trace`: Supervised full-information with solver derivation ($\le 48$ tokens + `yes`/`no`)
  - `G-KL`: Cooperative game RL + per-token KL anchor on message tokens
  - `G-free`: Cooperative game RL without KL anchor
- **Transfer Measurement (solo, all premises in view):**
  - Primary: **Scratchpad** ($\le 48$ free-text tokens, then constrained `yes`/`no`)
  - Secondary: **Direct** (immediate constrained `yes`/`no`)
  - Evaluated across four locked sets: **In-distribution** (depths 1–3), **Deeper** (depths 4–5, never played), **Reworded** (new templates + disjoint vocabulary), and **External** (`ProofWriter` CWA positive Horn-clause slice).

## Two-Stream Pre-Registration (Gated on Pretrained)

To test the theory of emergent inference without allowing our custom from-scratch compiler/pretraining stack ([`sel`](https://github.com/tjamescouch/sel) / [`sel2metal`](https://github.com/tjamescouch/sel2metal) / [`bigbabytalk`](https://github.com/tjamescouch/bigbabytalk)) to confound the result—and to avoid multi-day from-scratch RL runs if the game mechanism itself yields a null result—the study is pre-registered in two sequential streams (see [docs/PLAN.md](docs/PLAN.md)):

1. **Stream 1 — Pretrained PyTorch Reference (this repo, `openai-community/gpt2`, 124M):** Runs first across Phases 2–4 on the locked evaluation sets ([data/eval/manifest.json](data/eval/manifest.json)). Published in full in `docs/RESULTS.md` whether the outcome is **positive or null**.
2. **Stream 2 — From-Scratch Selection Calculus (`sel` / `sel2metal` / `bigbabytalk` `r2_08` at $L \ge 384$, $\ge 70\text{M}$ weights):** Strictly **gated on Stream 1**. If Stream 1 fails Gate 2 or fails the locked Phase 4 success criteria, we publish the Stream 1 null result and halt before Stream 2 RL. Stream 2 proceeds only if Stream 1 passes all three pre-registered success criteria (and once the from-scratch `r2_08` checkpoint clears a Step 0 supervised `S >= 60%` format-comprehension check on `in_distribution`).

## Quickstart & One-Command Reproduction

Both experimental streams share the same Generator v2, forward-chaining solver, shortcut battery, and locked evaluation sets (`data/eval/manifest.json`), and both are ready to run out of the box.

### 0. Environment & CPU Verification (No GPU Required)

```bash
# Optional: create isolated .venv with pinned dependencies
make env

# Verify Python packages + sel2metal binary, and run all 44 CPU tests (including 20k shortcut battery & 1e-11 sel2metal referee)
make check-env
make test
```

### 1. Stream 1 — Python / PyTorch (`openai-community/gpt2`, 124M)

```bash
# Step A: Measure 100-step G-KL throughput & run depth-1 seed-0 budget pilot
make throughput ARGS="--reward-mode split_ce_prob"
make pilot ARGS="--reward-mode split_ce_prob --budgets 1200,12000,120000"

# Step B: Run Phase 2 baselines (P, N, S on seed 0) + depth-1 KL sweep
make phase2 ARGS="--reward-mode split_ce_prob --episodes 12000"

# Step C: Commit pre-registration lock (configs/lock.json) with chosen KL & criteria
python3 -m emergent_inference.cli lock \
  --kl-coef 0.05 \
  --episodes 12000 \
  --reward-mode split_ce_prob \
  --depths 1,2,3 \
  --min-deeper-abs 0.6633

# Step D: Full one-command reproduction (Phase 1 check + Phase 3 6-arm x 5-seed training + Phase 4 docs/RESULTS.md)
make reproduce
```

*(Pass `--reward-mode shared_binary` instead of `split_ce_prob`, or `--depths 2,3`, depending on pre-lock sign-off.)*

### 2. Stream 2 & Pure-SEL Models (`src/models/*.sel` via `sel2metal` & `sel_mutator.py`)

Following the pure-SEL project convention, **`src/` contains only `.sel` programs** ([`src/models/emergent_game.sel`](src/models/emergent_game.sel), [`src/models/emergent_game_bpe.sel`](src/models/emergent_game_bpe.sel), [`src/models/menagerie_encoder.sel`](src/models/menagerie_encoder.sel), [`src/models/menagerie_cheap_talk.sel`](src/models/menagerie_cheap_talk.sel), and [`src/models/dream_bpe.sel`](src/models/dream_bpe.sel)), while supporting Python modules live cleanly under [`emergent_inference/`](emergent_inference/), [`sel_mutator.py`](sel_mutator.py), and [`scripts/`](scripts/). Structural AST-level `.sel` ablations (`drop_term`, `drop_stage`, `unrepeat`, `bypass`, `drop_constraint`, `perturb`, `singles`, `ladder`, and named Menagerie knockouts such as `A7_anchor_off`, `A1_no_msg_pg`, `A9_pure_sft`, `cheap_talk_no_anchor`, `dream_anchor_off`, `dream_no_replay`) are formalized and validated in [`sel_mutator.py`](sel_mutator.py) and [`scripts/ablate_sel.py`](scripts/ablate_sel.py):

```bash
# Compile src/models/emergent_game.sel to standalone Apple Silicon .metal shader (f32 or df64)
make sel-compile SEL_ARGS="--preset max_70m --precision f32"

# Enumerate or emit AST-mutated .sel ablations (e.g. A7_anchor_off, singles, ladder)
make ablate ABLATE_ARGS="--model emergent_game_bpe --named A7_anchor_off --diff --validate"

# Measure game-RL step throughput on Metal (or --backend cpu)
make sel-throughput SEL_ARGS="--preset max_70m --backend metal-f32 --steps 20"

# Full 6-arm Stream 2 reproduction (includes Step 0 S >= 60% gate; writes docs/RESULTS_SEL.md)
make sel-reproduce SEL_ARGS="--ckpt /path/to/bigbabytalk/r2_08_best.npz --preset max_70m --backend metal-f32 --reward-mode split_ce_prob"
```

## Phase Status

- [x] **Phase 0:** Repo skeleton, pinned environment, `make reproduce` & `make sel-reproduce` entry points, [docs/RELATED.md](docs/RELATED.md), external benchmark & base model verification
- [ ] **Phase 1:** Generator v2, forward-chaining solver, near-miss splitter, template parser, property tests, bag-of-words check, 20,000-problem relational shortcut battery (`tests/test_shortcuts.py`), and regenerated v2 evaluation sets *(all 44 tests passing; awaiting Gate 1 sign-off)*
- [ ] **Phase 2:** Throughput benchmark, depth-1 budget pilot, baseline `P`, seed-0 `N` and `S`, depth-1 `G-KL` KL-coefficient sweep *(Stream 1 & Stream 2 CPU rehearsals passing; awaiting Mac Studio GPU/Metal clearance)*
- [ ] **Phase 3:** Pre-registration lock commit + full 6-arm $\times$ 5-seed training *(runner & lock verification implemented and CPU-rehearsed for both streams)*
- [ ] **Phase 4:** Full evaluation, lookback reference breakdown, drift & message-shuffle checks, [results/README.md](results/README.md) / `docs/RESULTS.md` *(implemented and CPU-rehearsed)*

## License & Third-Party Attributions

- **Repository code & synthetic generator:** [MIT License](LICENSE) (`Copyright (c) 2026 James Couch`).
- **External evaluation slice (`data/eval/external.jsonl`):** Adapted from **ProofWriter** (Tafjord, Dalvi & Clark, Allen Institute for AI, ACL 2021) under [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/); see [NOTICE.md](NOTICE.md) for full attribution and modification details.
- **Base model & generated dialogues:** Experiments use **OpenAI GPT-2 (124M)** (`openai-community/gpt2`) under OpenAI's **Modified MIT License**; all model messages, scratchpad generations, and sample dialogues reported in this project were generated using GPT-2 or fine-tuned GPT-2 checkpoints (see [NOTICE.md](NOTICE.md)).
