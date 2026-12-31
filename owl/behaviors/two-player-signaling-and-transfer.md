# two-player-signaling-and-transfer

multi-seed training and zero-shot out-of-distribution transfer benchmark comparing isolated single-agent baselines against coupled two-player emergent-signaling reinforcement learning.

## flow

1. run pre-dispatch thermal and headroom checks (`pmset -g therm`) and execute under polite scheduling (`nice -n 15`, `OMP_NUM_THREADS=2`).
2. for each independent random seed $s \in \{0, 1, 2, 3, 4\}$, generate a balanced 240-episode split-premise stream across depths `(1, 2, 3)` in `template_family="train"` using seed namespace `100_000 * s + 5_000 + i < 1_000_000`.
3. train matched-budget arms in [`emergent_inference/deduction_sweep.py`](../../emergent_inference/deduction_sweep.py):
   - `P`: untrained initialization (`0` steps),
   - `N` (`A1`): single-agent split-premise training with zero partner communication,
   - `G-Ungrounded`: coupled two-player RL without closed-world conjunctive groundedness,
   - `G-Cold` (`A10`): 1-sample uncoupled Monte-Carlo REINFORCE without variance reduction or curriculum,
   - `G-free` (`A7`): coupled variance-reduced two-player RL + depth `1 -> 2 -> 3` curriculum with $\beta_{\mathrm{KL}} = 0$,
   - `G-KL`: coupled variance-reduced two-player RL + KL bottleneck ($\beta_{\mathrm{KL}} = 0.02$) + depth `1 -> 2 -> 3` curriculum (zero solo supervision, zero oracle hints),
   - `S`: full-information solo supervised ceiling control, plus `P-GPT2` (`openai-community/gpt2` 124M pretrained reference).
4. evaluate every `(arm, seed)` checkpoint on all four locked SHA-256 sets (`in_distribution`, `deeper`, `reworded`, `external`), recording two-player accuracy, `A6` cross-seed stranger intelligibility (`seed s` Speaker to `seed (s+1) mod 5` Listener), `A3` message shuffle, `A1` no-message, `A12` lobotomized listener, mutual information $I(M; C_1)$, message entropy $H(M)$, and zero-shot solo transfer accuracy (raw `all_premises_text + "\n" + query_text`, no partner, no route header).
5. serialize all exact per-seed metrics, 95% Student-$t$ confidence intervals, and dual-oracle audit results to [`results/deduction_sweep/deduction_sweep_5seed.json`](../../results/deduction_sweep/deduction_sweep_5seed.json) and [`results/deduction_sweep/README.md`](../../results/deduction_sweep/README.md).

## failure modes

- **training seed ceiling violation (`seed >= 1_000_000`):** raises `ValueError` to prevent overlap with locked evaluation problems.
- **babbling saddle point or depth-1 parity collapse:** captured explicitly by `G-Ungrounded` and `G-Cold`, where removing closed-world conjunctive groundedness or variance reduction stalls multi-hop transfer near `50.0%`.
- **channel shortcut or label leakage:** detected immediately if `A1` (no message), `A3` (shuffled message), or `A12` (lobotomized listener) deviates significantly above the `50.0%` mirror-invariance floor.
