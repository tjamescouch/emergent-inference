"""Phase 1 shortcut battery tests: confirms v1 fails (~100%) and v2 passes (50% +/- 3%)."""

from __future__ import annotations

from pathlib import Path

import pytest

from emergent_inference.eval_sets import load_eval_set
from emergent_inference.generator import (
    approximate_bpe_token_count,
    generate_problem,
    generate_problem_v1,
    load_gpt2_token_counter,
)
from emergent_inference.shortcuts import (
    report_external_proofwriter_shortcuts,
    run_shortcut_battery,
)


def _best_token_counter():
    try:
        return load_gpt2_token_counter()
    except FileNotFoundError:
        return approximate_bpe_token_count


def test_shortcut_battery_fails_on_v1_generator() -> None:
    """Planted-defect check: v1 permits 100% word-lookup and 100% solo dangling-antecedent shortcuts."""
    for depth in (1, 2, 4):
        v1_probs = [
            generate_problem_v1(seed=10_000 + depth * 500 + i, depth=depth)
            for i in range(120)
        ]
        rep = run_shortcut_battery(v1_probs, depth=depth)
        assert rep.word_lookup_a_acc > 0.98
        assert rep.word_lookup_b_acc > 0.98
        assert rep.dangling_antecedent_acc > 0.98
        assert rep.passed_gate is False


@pytest.mark.parametrize("family", ["train", "reworded"])
@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5])
def test_shortcut_battery_passes_on_v2_generator_2000_problems(family: str, depth: int) -> None:
    """Phase 1 gate: 2,000 v2 problems per (depth, template_family) must pass all shortcut gates."""
    # Use fast pure-Python token counter across the 20,000-problem logic/surface battery
    # (exact GPT-2 BPE >= 80-token floor is already pinned in test_phase1.py).
    fam_offset = 0 if family == "train" else 300_000
    probs = [
        generate_problem(
            seed=400_000 + fam_offset + depth * 20_000 + i,
            depth=depth,
            template_family=family,  # type: ignore[arg-type]
            token_counter=approximate_bpe_token_count,
        )
        for i in range(2000)
    ]
    rep = run_shortcut_battery(probs, depth=depth, tolerance=0.03, two_short_ceiling=0.70)

    assert abs(rep.word_lookup_a_acc - 0.50) <= 0.03, f"word_lookup_a={rep.word_lookup_a_acc}"
    assert abs(rep.word_lookup_b_acc - 0.50) <= 0.03, f"word_lookup_b={rep.word_lookup_b_acc}"
    assert abs(rep.dangling_antecedent_acc - 0.50) <= 0.03, f"dangling={rep.dangling_antecedent_acc}"
    assert abs(rep.count_whole_acc - 0.50) <= 0.03, f"count_whole={rep.count_whole_acc}"
    assert abs(rep.count_a_acc - 0.50) <= 0.03, f"count_a={rep.count_a_acc}"
    assert abs(rep.count_b_acc - 0.50) <= 0.03, f"count_b={rep.count_b_acc}"

    for s in range(0, max(0, depth - 1)):
        assert rep.lookback_by_steps[s] <= 0.70, (
            f"Lookback {s} steps at depth {depth} scored {rep.lookback_by_steps[s]:.3f} > 0.70"
        )
    # Full lookback (`s == depth`) must solve 100% of v2 problems
    assert rep.lookback_by_steps[depth] == 1.0
    assert rep.passed_gate is True


def test_external_proofwriter_shortcut_battery_runs_without_gate() -> None:
    ext_path = Path(__file__).resolve().parents[1] / "data" / "eval" / "external.jsonl"
    if not ext_path.exists():
        pytest.skip("external.jsonl not present")
    report = report_external_proofwriter_shortcuts(load_eval_set(ext_path))
    assert int(report["parsed_items"]) > 0  # type: ignore[arg-type]
    assert "dangling_antecedent_acc" in report
    assert "lookback_by_steps" in report
