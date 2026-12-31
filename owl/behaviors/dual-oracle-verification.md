# dual-oracle-verification

end-to-end verification flow proving 100% triple-oracle deductibility on combined premises and exact `50.0%` (`1/K`) statistical chance under single-player partial views and surface lexical probes.

## flow

1. verify SHA-256 digests of `in_distribution.jsonl`, `deeper.jsonl`, `reworded.jsonl`, and `external.jsonl` against [`data/eval/manifest.json`](../../data/eval/manifest.json).
2. for every locked evaluation problem (`1,200` total) and every constructive 4-quadrant mirror quartet $(c_1, c_2) \in \{1, 2\}^2$ across depths `1..5` and template families `train` and `reworded`:
   - execute internal Thoughtscape `forward_chain` ([`emergent_inference/logic.py`](../../emergent_inference/logic.py)),
   - execute independent $2^m$ brute-force truth-table enumeration over Clark's completion, and
   - execute independent `z3.Solver` multi-entity Horn entailment and Clark-completion uniqueness checks ([`emergent_inference/dual_oracle.py`](../../emergent_inference/dual_oracle.py)).
3. assert exact agreement across all three solvers and confirm unique Clark-completion model count `== 1` on every `Generator v2` world.
4. verify via Z3 that under Player A's half-theory alone and under Player B's half-theory alone, both `query == True` and `query == False` are satisfiable, and verify character-for-character mirror identity across opposite-label twins ($\Pr(Y = 1 \mid V_A) = \Pr(Y = 1 \mid V_B) = 0.5$, $I(Y; V_A) = I(Y; V_B) = 0$).
5. fit 5-fold stratified cross-validated surface lexical classifiers (1–2 gram TF-IDF logistic regression, bag-of-tokens MLP, count/length decision trees, word-lookup, and dangling-antecedent probes) on Player A, Player B, and combined premises to verify empirical accuracy remains centered at `50.0%` statistical chance.

## failure modes

- **SHA-256 manifest mismatch:** raises `AssertionError` immediately and aborts before running probes so tampered or drifted evaluation sets can never be scored.
- **dual/triple-oracle disagreement (`total_oracle_disagreements > 0`):** raises a blocking `AssertionError` identifying the offending problem seed, rule set, and divergent oracle verdicts.
- **mirror-pair leakage (`single_player_bayes_ceiling != 0.5`):** flags non-identical partial views across mirror-flipped partner chains and fails verification.
