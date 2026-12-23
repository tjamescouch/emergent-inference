# Emergent Inference

Can a small pretrained language model (~100M parameters) that already knows English acquire **transferable deductive inference** by playing a cooperative split-premise communication game under reinforcement learning, with no labelled reasoning traces?

This repository implements the pre-registered experimental protocol in [docs/PLAN.md](docs/PLAN.md) and related-work synthesis in [docs/RELATED.md](docs/RELATED.md).

## Experimental Overview

- **Game:** Two weight-sharing copies of a small pretrained causal LM each receive half of a positive Horn-clause problem with two candidate chains (`chain 1`, `chain 2`) to a `yes`/`no` query. Because each half independently selects chain 1 or chain 2 with probability 0.5 (with randomized entity/attribute names and randomized first-half assignment), the Bayes-optimal single-agent accuracy is **50%**. Agents exchange 4 short messages (2 rounds, $\le 12$ tokens per message; $\le 24$ outgoing tokens per agent vs. $\ge 80$ premise tokens) before both emit `yes` or `no` for a shared reward ($1$ iff both are correct).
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

## Quickstart & One-Command Reproduction

```bash
# Optional: create isolated .venv with pinned dependencies
make env

# Verify environment & run tests (lightweight, CPU-only)
make check-env
make test

# Full end-to-end reproduction (once locked at Phase 3)
make reproduce
```

## Phase Status

- [x] **Phase 0:** Repo skeleton, pinned environment, `make reproduce` entry point, [docs/RELATED.md](docs/RELATED.md), external benchmark & base model verification
- [x] **Phase 1:** Generator, forward-chaining solver, two-chain splitter, template parser, property tests, bag-of-words artefact check, locked evaluation sets
- [ ] **Phase 2:** Baseline `P`, seed-0 `N` and `S`, depth-1 `G-KL` KL-coefficient sweep *(code & CPU rehearsal complete; awaiting Mac Studio MPS clearance to execute)*
- [ ] **Phase 3:** Pre-registration lock commit + full 6-arm $\times$ 5-seed training (depths 1–3) *(runner & lock verification implemented and CPU-rehearsed)*
- [ ] **Phase 4:** Full evaluation, drift & message-shuffle checks, [docs/RESULTS.md](docs/RESULTS.md) *(evaluator, drift plot, and report generator implemented and CPU-rehearsed)*

## License & Third-Party Attributions

- **Repository code & synthetic generator:** [MIT License](LICENSE) (`Copyright (c) 2026 James Couch`).
- **External evaluation slice (`data/eval/external.jsonl`):** Adapted from **ProofWriter** (Tafjord, Dalvi & Clark, Allen Institute for AI, ACL 2021) under [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/); see [NOTICE.md](NOTICE.md) for full attribution and modification details.
- **Base model & generated dialogues:** Experiments use **OpenAI GPT-2 (124M)** (`openai-community/gpt2`) under OpenAI's **Modified MIT License**; all model messages, scratchpad generations, and sample dialogues reported in this project were generated using GPT-2 or fine-tuned GPT-2 checkpoints (see [NOTICE.md](NOTICE.md)).
