"""Admission-gate and episode-invariance tests for Animal 14 (`cooperative_quest.py`)."""
from __future__ import annotations

from emergent_inference.cooperative_quest import (
    COOP_ROOMS,
    HELDOUT_BELLS,
    TRAIN_BELLS,
    generate_cooperative_quest_episode,
    score_cooperative_quest_outcome,
    verify_cooperative_quest_admission_gates,
)


def test_animal14_cooperative_quest_passes_all_four_menagerie_gates() -> None:
    report = verify_cooperative_quest_admission_gates(n_episodes=400)
    assert report["all_four_gates_passed"] is True, report
    assert report["oracle_ceiling_joint"] == 1.0
    assert float(report["A1_silence_joint"]) < 0.12
    assert 0.40 <= float(report["A12_no_hazard_step1_cap"]) <= 0.60
    assert 0.40 <= float(report["A12_no_bell_step2_cap"]) <= 0.60
    assert float(report["Gate4_sam_view_bow_step1"]) <= 0.33


def test_animal14_heldout_a15_domain_is_strictly_disjoint() -> None:
    seen_eps = [generate_cooperative_quest_episode(i, heldout=False) for i in range(40)]
    ood_eps = [generate_cooperative_quest_episode(i, heldout=True) for i in range(40)]
    assert {e.active_bell for e in seen_eps}.issubset(set(TRAIN_BELLS))
    assert {e.active_bell for e in ood_eps}.issubset(set(HELDOUT_BELLS))
    assert {e.active_bell for e in seen_eps}.isdisjoint({e.active_bell for e in ood_eps})
    assert {e.target_shrine for e in seen_eps}.isdisjoint({e.target_shrine for e in ood_eps})

    ep = ood_eps[0]
    assert ep.safe_gather_room in COOP_ROOMS
    assert ep.safe_gather_room != ep.hazard_room
    assert ep.needed_item_a in ep.room_items[ep.safe_gather_room]
    assert ep.needed_item_a in ep.room_items[ep.hazard_room]

    win = score_cooperative_quest_outcome(
        ep, sam_step1_room=ep.safe_gather_room, lily_step2_shrine=ep.target_shrine
    )
    assert win["joint_win"] is True
    trap = score_cooperative_quest_outcome(
        ep, sam_step1_room=ep.hazard_room, lily_step2_shrine=ep.target_shrine
    )
    assert trap["joint_win"] is False
    assert trap["hit_hazard"] is True
