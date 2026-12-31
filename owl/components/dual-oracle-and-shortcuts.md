# dual-oracle-and-shortcuts

independent truth-table and Z3 SAT/SMT reference verifiers paired with constructive mirror-invariance and lexical-shortcut probes.

## state

- `TripleOracleVerdict` and `PartialViewZ3Verdict` records in [`emergent_inference/dual_oracle.py`](../../emergent_inference/dual_oracle.py).
- non-chaining heuristic and truncated-lookback batteries in [`emergent_inference/shortcuts.py`](../../emergent_inference/shortcuts.py) and bag-of-words checks in [`emergent_inference/artefact_check.py`](../../emergent_inference/artefact_check.py).

## capabilities

- execute our internal forward-chaining Horn solver (`forward_chain`) side-by-side against:
  1. a vectorized $2^m$ brute-force truth-table enumerator over Clark's completion equivalences, and
  2. an independent `z3.Solver` multi-entity SAT/SMT reference over both definite Horn clauses $\Gamma_{\mathcal{E}}(F, R)$ and multi-entity Clark completion $\mathrm{Comp}_{\mathcal{E}}(F, R)$.
- prove via Z3 model blocking that every `Generator v2` world has a unique Clark-completion model (`model_count == 1`), and that under either single player's partial view $V_A$ or $V_B$ both $q(e^\star)$ and $\neg q(e^\star)$ remain satisfiable.
- audit constructive four-quadrant mirror quartets $(c_1, c_2) \in \{1, 2\}^2$ and 5-fold cross-validated lexical-shortcut probes (1–2 gram TF-IDF logistic regression, bag-of-tokens MLP, count/length decision trees, word-lookup, and dangling-antecedent heuristics).

## interfaces

exposes:
- `verify_split_problem_triple_oracle(problem) -> TripleOracleVerdict` in [`emergent_inference/dual_oracle.py`](../../emergent_inference/dual_oracle.py)
- `verify_single_player_partial_view_z3(problem) -> PartialViewZ3Verdict` in [`emergent_inference/dual_oracle.py`](../../emergent_inference/dual_oracle.py)
- `audit_mirror_invariance_quartets(...)` and `run_full_dual_oracle_and_shortcut_audit(eval_dir)` in [`emergent_inference/dual_oracle.py`](../../emergent_inference/dual_oracle.py)
- CLI subcommand `python -m emergent_inference.cli dual-oracle`

depends on:
- [`emergent_inference/logic.py`](../../emergent_inference/logic.py), [`emergent_inference/generator.py`](../../emergent_inference/generator.py), [`emergent_inference/shortcuts.py`](../../emergent_inference/shortcuts.py), and `z3`

## invariants

- **unique joint Clark-completion deductibility:** for every combined `Generator v2` theory $(F, R) = (F_A \cup F_B, R_A \cup R_B)$ over universe $\mathcal{E} \times \mathcal{A}$,

```math
\mathrm{Comp}_{\mathcal{E}}(F, R) \;\equiv\; \bigwedge_{(e, a) \in \mathcal{E} \times \mathcal{A}} \!\left( x_{e, a} \;\longleftrightarrow\; \mathbb{I}[(e, a) \in F] \;\lor\; \bigvee_{\substack{r \in R \\ \mathrm{head}(r) = a}} \;\bigwedge_{b \in \mathrm{body}(r)} x_{e, b} \right), \qquad \bigl|\mathcal{M}\!\left(\mathrm{Comp}_{\mathcal{E}}(F, R)\right)\bigr| = 1
```

- **exact anti-shortcut mirror invariance (`50.0%` / `1/K` ceiling):** flipping $C_2 \in \{1, 2\}$ holds `first_half` character-identical while inverting $Y \mapsto 1 - Y$, and matching permutations on $C_1$ hold `second_half` character-identical while inverting $Y \mapsto 1 - Y$, guaranteeing for $K = 2$ classes:

```math
\Pr(Y = 1 \mid V_A) = \Pr(Y = 1 \mid V_B) = \frac{1}{K} = \frac{1}{2}, \qquad I(Y; V_A) = I(Y; V_B) = 0\text{ bits}
```

- zero disagreements (`total_oracle_disagreements == 0`) are permitted across all `1,200` locked evaluation items (`in_distribution`, `deeper`, `reworded`, `external`) and all audited mirror quartets.
