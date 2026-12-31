"""Unit tests for the Triple-Oracle (`forward_chain` + 2^m truth-table + Z3 SAT) & mirror audit."""
from __future__ import annotations

from pathlib import Path

from emergent_inference.dual_oracle import (
    audit_mirror_invariance_quartets,
    parse_proofwriter_horn_theory,
    verify_horn_theory_triple_oracle,
    verify_single_player_partial_view_z3,
    verify_split_problem_triple_oracle,
)
from emergent_inference.eval_sets import load_eval_set
from emergent_inference.generator import approximate_bpe_token_count, generate_problem

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_triple_oracle_and_single_player_undetermined_across_depths_and_families() -> None:
    for fam in ("train", "reworded"):
        for depth in (1, 2, 3, 4, 5):
            for choices in ((1, 1), (1, 2), (2, 1), (2, 2)):
                prob = generate_problem(
                    seed=810_000 + depth * 100 + choices[0] * 10 + choices[1],
                    depth=depth,
                    template_family=fam,  # type: ignore[arg-type]
                    token_counter=approximate_bpe_token_count,
                    force_chain_choices=choices,
                )
                verdict = verify_split_problem_triple_oracle(prob)
                assert verdict.all_agree, f"Triple-oracle mismatch on {prob.problem_id}: {verdict}"
                assert verdict.truth_table_model_count == 1
                assert verdict.z3_unique_completion_model is True

                pv = verify_single_player_partial_view_z3(prob)
                assert pv.strictly_undetermined_single_view, (
                    f"Single-player partial view leaked deductibility on {prob.problem_id}: {pv}"
                )


def test_constructive_mirror_invariance_exact_50_percent_bayes_ceiling() -> None:
    audit = audit_mirror_invariance_quartets(per_depth_and_family=3, depths=(1, 2, 4))
    assert audit["triple_oracle_agreement_rate"] == 1.0
    assert audit["unique_clark_completion_rate"] == 1.0
    assert audit["single_view_z3_undetermined_rate"] == 1.0
    assert audit["first_holder_character_identical_mirror_rate"] == 1.0
    assert audit["second_holder_character_identical_mirror_rate"] == 1.0
    assert audit["exact_single_player_bayes_ceiling"] == 0.5
    assert audit["single_player_mutual_info_bits"] == 0.0


def test_external_proofwriter_slice_triple_oracle_agreement() -> None:
    items = load_eval_set(REPO_ROOT / "data" / "eval" / "external.jsonl")[:25]
    for it in items:
        facts, u_rules, g_rules, query = parse_proofwriter_horn_theory(
            it.all_premises_text, it.query_text
        )
        verdict = verify_horn_theory_triple_oracle(facts, u_rules, query, g_rules)
        gold = it.label == "yes"
        assert verdict.forward_chain_entailed == gold
        assert verdict.z3_horn_entailed == gold
