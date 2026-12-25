"""Unit & falsifiability tests for extended Menagerie studies (`menagerie_push.py` & `menagerie_cheap_talk.sel`)."""

from __future__ import annotations

from pathlib import Path
import pytest

from emergent_inference.eval_sets import load_eval_set
from emergent_inference.menagerie import REPO_ROOT, verify_game_admission_gates
from emergent_inference.menagerie_push import (
    HELDOUT_ADVISER_NAMES,
    TRAIN_ADVISER_NAMES,
    audit_honest_traitor_shortcuts,
    crawford_sobel_theoretical_max_messages,
    generate_biased_adviser_episode,
    generate_honest_traitor_episode,
    solve_sel_cheap_talk_sweep,
    wrap_compact_split_logic_episode,
)
from emergent_inference.sel_ablation import build_named_sel_ablation


def test_honest_traitor_passes_all_admission_gates_and_full_prompt_bow_invariance():
    eps_tr = [generate_honest_traitor_episode(10_000 + i, heldout_names=False) for i in range(240)]
    eps_ho = [generate_honest_traitor_episode(20_000 + i, heldout_names=True) for i in range(80)]

    audit = audit_honest_traitor_shortcuts(eps_tr)
    assert audit["admission_gates"]["admitted"] is True
    # Blind obedience to Speaker 1 or Speaker 2 must sit around 50% (never near 100%):
    assert 0.40 <= audit["blind_obey_first_speaker_acc"] <= 0.60
    assert 0.40 <= audit["blind_obey_second_speaker_acc"] <= 0.60
    # Because Honest & Traitor utter exact opposite tokens on every axis, BoW even WITH whispers must sit near 25%:
    assert audit["full_prompt_with_whispers_bow_acc"] <= 0.34

    # Disjoint character names between train and A15 heldout:
    assert set(TRAIN_ADVISER_NAMES).isdisjoint(set(HELDOUT_ADVISER_NAMES))
    for ep in eps_ho:
        assert ep.metadata["honest_name"] in HELDOUT_ADVISER_NAMES
        assert ep.metadata["traitor_name"] in HELDOUT_ADVISER_NAMES


def test_compact_split_logic_preserves_admission_gates_and_shortens_full_info():
    deeper = load_eval_set(REPO_ROOT / "data" / "eval" / "deeper.jsonl")
    compact_eps = [wrap_compact_split_logic_episode(p) for p in deeper]
    rep = verify_game_admission_gates(compact_eps, k_constrained=1, shortcut_tol=0.07)
    assert rep.admitted is True
    # Every compact depth-4/5 full_info_text is strictly shorter than raw verbose premises (< 1,150 chars):
    assert max(len(ep.full_info_text) for ep in compact_eps) < 1150


def test_cheap_talk_sel_mutator_and_crawford_sobel_staircase():
    mut = build_named_sel_ablation("menagerie_cheap_talk.sel", "cheap_talk_no_anchor")
    assert "TAU" not in mut.source
    assert crawford_sobel_theoretical_max_messages(0.0, cap=12) == 12
    assert crawford_sobel_theoretical_max_messages(0.06, cap=12) == 3
    assert crawford_sobel_theoretical_max_messages(0.12, cap=12) == 2
    assert crawford_sobel_theoretical_max_messages(0.26, cap=12) == 1

    res = solve_sel_cheap_talk_sweep(biases=(0.0, 0.12, 0.30), nh_states=48, m_codes=8, rounds=28)
    assert res["sel_mutator_cheap_talk_no_anchor"]["compiles_and_runs"] is True
    c = res["A14_bias_curve"]
    # Monotone vocabulary collapse: full revelation at b=0 -> 2 words at b=0.12 -> 1 word babbling at b=0.30
    assert c[0]["sel_distinct_messages"] >= 7
    assert c[1]["sel_distinct_messages"] == 2
    assert c[2]["sel_distinct_messages"] == 1


def test_biased_adviser_episode_payoffs():
    ep0 = generate_biased_adviser_episode(42, bias_steps=0.0)
    ep2 = generate_biased_adviser_episode(42, bias_steps=2.0)
    assert ep0.payoffs == tuple(ep0.metadata["sender_payoffs"])
    if ep2.metadata["zone_idx"] < 3:
        assert ep2.payoffs != tuple(ep2.metadata["sender_payoffs"])
