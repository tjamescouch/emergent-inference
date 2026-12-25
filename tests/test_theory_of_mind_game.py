"""Tests for Animal 15 (`theory_of_mind_game.py`): Deictic & Epistemic Theory-of-Mind 4-gate audit + 7-rung battery."""
from __future__ import annotations

from emergent_inference.theory_of_mind_game import (
    TOM_ROLES,
    audit_epistemic_signalling_gates,
    build_seven_rung_tom_battery,
    generate_epistemic_signalling_episode,
)


def test_animal15_epistemic_signalling_passes_all_four_menagerie_gates() -> None:
    report = audit_epistemic_signalling_gates(120)
    assert report["all_gates_pass"] is True, report
    assert report["channel_capacity_bits"] == 2.0
    assert report["hidden_state_entropy_bits"] > 4.5
    assert report["ceiling_acc"] == 1.0
    assert 0.45 <= float(report["gate4_reality_bias_acc"]) <= 0.55
    assert 0.45 <= float(report["gate4_primacy_bias_acc"]) <= 0.55
    assert float(report["gate3_listener_lobotomy_acc"]) <= 0.35


def test_seven_rung_tom_battery_covers_all_deictic_and_epistemic_roles() -> None:
    probes = build_seven_rung_tom_battery(heldout=True, seeds_per_role=4)
    assert len(probes) == 11 * 4
    roles_found = {p.role for p in probes}
    assert roles_found == set(TOM_ROLES)
    for r in ("recursive_belief", "hidden_motive", "counterfactual_empathy", "metacognitive_confidence"):
        assert r in roles_found
    for p in probes:
        assert len(set(p.choices)) == 4
        assert p.choices[p.gold_index] == p.gold_text
        assert p.prompt_text.endswith('Lily said, "')

    # Verify both introduced and unintroduced `who_am_i` cases exist
    who_am_i_subkinds = {p.subkind for p in probes if p.role == "who_am_i"}
    assert who_am_i_subkinds == {"introduced_speaker", "unintroduced_speaker"}

    # Verify both false-belief (stepped out) and witnessed true-belief `what_am_i_thinking` cases exist
    thinking_subkinds = {p.subkind for p in probes if p.role == "what_am_i_thinking"}
    assert thinking_subkinds == {"false_belief_unwitnessed", "true_belief_witnessed"}

    # Verify heldout vocabulary does not leak training containers
    ep_train = generate_epistemic_signalling_episode(0, heldout=False)
    ep_ood = generate_epistemic_signalling_episode(0, heldout=True)
    assert set(ep_train.containers).isdisjoint(set(ep_ood.containers))
