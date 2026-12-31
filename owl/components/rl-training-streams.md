# rl-training-streams

unified multi-seed reinforcement learning and evaluation pipelines across PyTorch causal language models, native `sel2metal` Metal kernels, and open-vocabulary relational clause-graph agents.

## state

- Stream 1 PyTorch LM training and evaluation in [`emergent_inference/model.py`](../../emergent_inference/model.py), [`emergent_inference/prompts.py`](../../emergent_inference/prompts.py), [`emergent_inference/training.py`](../../emergent_inference/training.py), [`emergent_inference/evaluation.py`](../../emergent_inference/evaluation.py), and [`emergent_inference/phases.py`](../../emergent_inference/phases.py).
- Stream 2 native Selection Calculus / Metal pipeline in [`emergent_inference/sel_stream.py`](../../emergent_inference/sel_stream.py).
- Multi-seed relational signaling & OOD deduction sweep (`P`, `N`, `G-Ungrounded`, `G-Cold`, `G-free`, `G-KL`, `S`, plus `P-GPT2`) in [`emergent_inference/deduction_sweep.py`](../../emergent_inference/deduction_sweep.py).

## capabilities

- splice canonical `token_ids` verbatim between rollout generation and policy-gradient scoring so zero re-tokenization drift occurs across turns.
- load offline HuggingFace `gpt2` checkpoints cleanly on Apple Silicon `mps` using eager attention (`attn_implementation="eager"`) to prevent left-padding SDPA `NaN` logits.
- train and evaluate 5-seed matched-budget experimental arms (`seeds 0..4`) across `in_distribution`, `deeper`, `reworded`, and `external` (`ProofWriter`) with 95% Student-$t$ confidence intervals, mutual information $I(M; C_1)$, message entropy $H(M)$, and `A1`/`A3`/`A6`/`A12` causal knockouts.

## interfaces

exposes:
- CLI entry points in [`emergent_inference/cli.py`](../../emergent_inference/cli.py): `check-env`, `phase1`, `pilot`, `phase2`, `lock`, `phase3`, `phase4`, `sel-compile`, `sel-throughput`, `sel-run`, `dual-oracle`, and `deduction-sweep`
- `run_full_deduction_sweep(...)` in [`emergent_inference/deduction_sweep.py`](../../emergent_inference/deduction_sweep.py)

depends on:
- [deduction-generator](deduction-generator.md), [dual-oracle-and-shortcuts](dual-oracle-and-shortcuts.md), and [signaling-objectives](signaling-objectives.md)

## invariants

- training episodes for seed $s \in \{0, \dots, 9\}$ draw strictly from deterministic namespace $[100000s,\, 100000(s+1)) \subset [0, 1000000)$, never intersecting locked evaluation seeds (`>= 1_000_000`).
- in `G-KL` and `G-free`, Speaker and Listener share identical parameters $\theta$ and receive zero solo full-premise supervision and zero oracle hints during training; solo transfer is evaluated strictly zero-shot by presenting `all_premises_text + "\n" + query_text` without partner messages or route headers.
