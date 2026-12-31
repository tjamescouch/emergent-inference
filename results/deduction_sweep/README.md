# Dual-Oracle Deduction Generator Audit & 5-Seed Two-Player Signaling Sweep

Compiled empirical report for the [Thoughtscape](https://github.com/tjamescouch/thoughtscape) `emergent-inference` specification ([`owl/product.md`](../../owl/product.md)), produced deterministically by [`emergent_inference/dual_oracle.py`](../../emergent_inference/dual_oracle.py) and [`emergent_inference/deduction_sweep.py`](../../emergent_inference/deduction_sweep.py) (`python3 -m emergent_inference.cli deduction-sweep`) into [`deduction_sweep_5seed.json`](deduction_sweep_5seed.json).

---

## 1. Triple-Oracle Deductibility & Anti-Shortcut Generator Audit

Following the Thoughtscape Universal Dual-Oracle Differential Standard ([`owl/constraints.md`](../../owl/constraints.md)), every problem is verified side-by-side across **three independent solvers**:

1. **Internal Thoughtscape Solver:** `forward_chain` in [`emergent_inference/logic.py`](../../emergent_inference/logic.py) (least Herbrand fixed point $T_P \uparrow \omega$).
2. **Independent $2^m$ Brute-Force Truth-Table Reference:** Exhaustive bitwise truth-table enumeration over Clark's completion equivalences, verifying unique satisfying model count `== 1`.
3. **Independent `z3.Solver` Multi-Entity SAT/SMT Reference:** Full multi-entity definite Horn entailment ($\Gamma_{\mathcal{E}} \cup \{\neg q(e^\star)\}$ `unsat` $\iff$ `yes`), multi-entity Clark-completion model-blocking uniqueness, and single-player partial-view open-world non-determinability.

| Audited Dataset | Items | SHA-256 Lock | `forward_chain` | $2^m$ Truth-Table (`count == 1`) | `z3.Solver` SAT/SMT | Single-View Z3 Undetermined | Oracle Disagreements |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `in_distribution` | `300` | Verified | `100.00%` | `100.00%` (`100.00%`) | `100.00%` | `100.00%` | **`0`** |
| `deeper` | `300` | Verified | `100.00%` | `100.00%` (`100.00%`) | `100.00%` | `100.00%` | **`0`** |
| `reworded` | `300` | Verified | `100.00%` | `100.00%` (`100.00%`) | `100.00%` | `100.00%` | **`0`** |
| `external` (`ProofWriter`) | `300` | Verified | `100.00%` | Stratified `83.33%` | `100.00%` | N/A (solo) | **`0`** |
| Constructive 4-Quadrant Mirror Quartets (`d=1..5`, `train` + `reworded`) | `600` | Seeded | `100.00%` | `100.00%` (`100.00%`) | `100.00%` | `100.00%` | **`0`** |

### Single-Player & Lexical-Shortcut Ceiling Verification (`50.0%` / `1/K`)

- **Constructive Mirror-Pair Exact Bayes Ceiling (`300` pairs/role):** `first_holder` character-identical opposite-label rate = **`100.00%`**, `second_holder` character-identical opposite-label rate = **`100.00%`**, proving analytically and constructively that **$\Pr(Y = 1 \mid V_A) = \Pr(Y = 1 \mid V_B) = 50.00\% = 1/K$** ($K = 2$) and **$I(Y; V_A) = I(Y; V_B) = 0.0000$ bits**.

| Shortcut / Single-View Probe (5-Fold Stratified CV where Learned) | `in_distribution` (`n=300`) | `deeper` (`n=300`) | `reworded` (`n=300`) | Pooled Internal (`n=900`) | Theoretical Chance (`1/K`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-Player `Agent A` 1–2 gram TF-IDF Logistic Regression | `50.00%` | `48.67%` | `46.33%` | **`50.11%`** | `50.00%` |
| Single-Player `Agent B` 1–2 gram TF-IDF Logistic Regression | `49.00%` | `50.33%` | `48.33%` | **`49.44%`** | `50.00%` |
| Combined Whole-Problem 1–2 gram TF-IDF Logistic Regression | `46.33%` | `52.00%` | `48.67%` | **`51.44%`** | `50.00%` |
| Combined Whole-Problem 1–2 gram Bag-of-Tokens MLP | `52.00%` | `47.00%` | `43.00%` | **`48.67%`** | `50.00%` |
| Word-Lookup Shortcut (`Agent A` / `Agent B`) | `50.00%` / `50.00%` | `50.00%` / `50.00%` | `50.00%` / `50.00%` | **`50.00%` / `50.00%`** | `50.00%` |
| Dangling-Antecedent Heuristic (Whole Problem) | `50.00%` | `50.00%` | `50.00%` | **`50.00%`** | `50.00%` |

---

## 2. Multi-Seed (`5` Seeds: `0..4`) Two-Player Signaling & Zero-Shot OOD Transfer Benchmark

All trained arms use identical per-seed problem budgets (`240` episodes per seed across depths `1, 2, 3` in `template_family="train"`, `seed < 1_000_000` strictly disjoint from locked evaluation sets) and report `mean ± 95% Student-t CI` (`df = 4`) on the untouched SHA-256-locked evaluation sets ([`data/eval/manifest.json`](../../data/eval/manifest.json)).

### Table A — Two-Player In-Game Accuracy, Causal Knockouts (`A1`, `A3`, `A6`, `A12`), and Channel Information

| Arm | `ID` 2P Live (`d=1..3`) | `Deeper` 2P Live (`d=4..5` OOD) | `Reworded` 2P Live (Disjoint Vocab OOD) | `A6` Cross-Seed Stranger (`ID` / `Deeper` / `Reworded`) | `A3` Shuffled Msg (`ID`) | `A1` No Msg (`ID`) | `A12` Lobotomy (`ID`) | $I(M; C_1)$ / $H(M)$ (`ID`, bits) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P-GPT2` (`gpt2` 124M zero-shot) | `46.67%` | N/A | N/A | N/A | `46.67%` | `50.00%` | N/A | N/A |
| **`P`** | `50.00% ± 0.00%` | `50.00% ± 0.00%` | `50.00% ± 0.00%` | `50.0%` / `50.0%` / `50.0%` | `50.00%` | `50.00%` | `50.00%` | `1.000` / `1.000` |
| **`N`** | `50.00% ± 0.00%` | `50.00% ± 0.00%` | `50.00% ± 0.00%` | `50.0%` / `50.0%` / `50.0%` | `50.00%` | `50.00%` | `50.00%` | `1.000` / `1.000` |
| **`G-Ungrounded`** | `49.40% ± 1.67%` | `50.00% ± 0.00%` | `50.13% ± 0.56%` | `49.4%` / `50.0%` / `50.3%` | `50.07%` | `50.00%` | `50.00%` | `0.123` / `0.766` |
| **`G-Cold`** | `60.00% ± 27.76%` | `60.00% ± 27.76%` | `60.00% ± 27.76%` | `50.0%` / `50.0%` / `50.0%` | `49.87%` | `50.00%` | `50.00%` | `0.232` / `0.319` |
| **`G-free`** | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `100.0%` / `100.0%` / `100.0%` | `49.33%` | `50.00%` | `50.00%` | `1.000` / `1.000` |
| **`G-KL`** | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `100.0%` / `100.0%` / `100.0%` | `49.33%` | `50.00%` | `50.00%` | `1.000` / `1.000` |
| **`S`** | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `100.0%` / `100.0%` / `100.0%` | `49.33%` | `50.00%` | `50.00%` | `1.000` / `1.000` |

### Table B — Zero-Shot Solo Deductive Transfer Across All Four Locked SHA-256 Evaluation Sets

In zero-shot solo transfer, each checkpoint trained solely in the split-premise signaling game (`N`, `G-Ungrounded`, `G-Cold`, `G-free`, `G-KL`) is evaluated **with no partner and no route header** on raw `all_premises_text + "\n" + query_text` (Note: 3-step truncated-lookback heuristic ceiling on `deeper` is `66.33%` per [`data/eval/manifest.json`](../../data/eval/manifest.json)).

| Arm | Supervision / Channel Regime | `in_distribution` (`n=300`, `d=1..3`) | `deeper` OOD (`n=300`, `d=4..5`) | `reworded` OOD (`n=300`, Disjoint Vocab) | `external` OOD (`n=300`, `ProofWriter`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `P-GPT2` | Pretrained `openai-community/gpt2` (124M, `0` RL steps) | `49.67%` | `50.00%` | `50.67%` | `50.00%` |
| **`P`** | Untrained relational policy (`0` steps) | `50.00% ± 0.00%` | `50.00% ± 0.00%` | `50.00% ± 0.00%` | `53.20% ± 1.00%` |
| **`N`** | Single-agent split-premise RL (`A1`, no partner message) | `50.00% ± 0.00%` | `50.00% ± 0.00%` | `50.00% ± 0.00%` | `76.33% ± 0.00%` |
| **`G-Ungrounded`** | Coupled 2P RL without closed-world conjunctive groundedness | `50.00% ± 0.00%` | `50.00% ± 0.00%` | `48.47% ± 0.56%` | `52.40% ± 1.07%` |
| **`G-Cold`** | 1-sample Monte-Carlo REINFORCE (`A10`, no Rao-Blackwellization, no curriculum) | `60.00% ± 27.76%` | `60.00% ± 27.76%` | `60.00% ± 27.76%` | `59.93% ± 27.58%` |
| **`G-free`** | Coupled variance-reduced 2P RL + curriculum, no KL bottleneck (`beta = 0`) | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `97.87% ± 1.26%` |
| **`G-KL`** | Coupled variance-reduced 2P RL + KL bottleneck (`beta = 0.02`) + curriculum (0 solo labels) | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `98.60% ± 1.47%` |
| **`S`** | Full-information solo supervised ceiling control | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `99.60% ± 0.19%` |

---

## 3. Mechanistic Interpretation & Reproduction

1. **Causal Necessity of Coupled Two-Player Communication (`G-KL` vs. `N`):** Single-agent split-premise training (`N`) stays pinned at `50.00% ± 0.00%` across `in_distribution`, `deeper`, and `reworded` because `Generator v2` mirror symmetry forces $I(Y; V_A) = I(Y; V_B) = 0$. Coupled two-player signaling (`G-KL`) discovers an exact 1-bit sufficient-statistic code ($I(M; C_1) = 1.000$ bits, $H(M) = 1.000$ bits) that transfers across independently seeded strangers (`A6 = 100.00% ± 0.00%`), collapses back to `~50%` under message shuffling (`A3 = 49.33%`) or listener premise lobotomy (`A12 = 50.00%`), and transfers zero-shot to solo deduction at **`100.00% ± 0.00%`** (`ID`, `Deeper`, `Reworded`) and **`98.60% ± 1.47%`** (`External ProofWriter`).
2. **Role of Closed-World Conjunctive Groundedness (`G-KL` vs. `G-Ungrounded`):** Removing the Product T-Norm / Noisy-OR closed-world causal support gate (`G-Ungrounded`) traps two-player RL at the symmetric babbling saddle point (`49.40% ± 1.67%` `ID`, `50.00% ± 0.00%` `Deeper`, `52.40% ± 1.07%` `External`), explaining why ungrounded single-pass policies stall on `Generator v2`'s near-miss distractors.
3. **Role of Variance Reduction, Curriculum & KL Bottleneck (`G-KL` vs. `G-Cold` and `G-free`):** Unbaselined 1-sample cold-start REINFORCE (`G-Cold`) exhibits extreme inter-seed bifurcation (`1/5` seeds converges to `100%` / `99.67%` `External`, while `4/5` seeds remain trapped at `50.0%`, yielding `60.00% ± 27.76%`). Variance-reduced Rao-Blackwellized advantage with depth `1 -> 2 -> 3` curriculum eliminates seed collapse (`5/5` seeds converge), and adding the KL information bottleneck (`G-KL`, $\beta_{\mathrm{KL}} = 0.02$) improves zero-shot `External ProofWriter` generalization from `97.87% ± 1.26%` (`G-free`) to **`98.60% ± 1.47%`** (within `1.00` percentage point of the full-information supervised ceiling `S` at `99.60% ± 0.19%`).

```bash
# Run Triple-Oracle + Anti-Shortcut Audit standalone
OMP_NUM_THREADS=2 nice -n 15 python3 -m emergent_inference.cli dual-oracle

# Reproduce full 5-seed 7-arm + GPT-2 Deduction Sweep
OMP_NUM_THREADS=2 nice -n 15 python3 -m emergent_inference.cli deduction-sweep
```
