"""Admission-gate, anti-cheat, and OOD split tests for Twin Kids (`Lily` & `Sam` in `twin_kids.py`)."""

from __future__ import annotations

from emergent_inference.menagerie import verify_game_admission_gates
from emergent_inference.twin_kids import (
    HELDOUT_BYSTANDERS,
    HELDOUT_MATH_PAIRS,
    TRAIN_BYSTANDERS,
    build_self_identity_sft_rows,
    generate_pronoun_episode,
    generate_split_math_episode,
)
from emergent_inference.sel_stream import ByteBPETokenizer


def test_split_math_passes_admission_gates_and_strictly_isolates_heldout_pairs():
    tr_sum = [generate_split_math_episode(1000 + i, op_filter="sum", split="train") for i in range(240)]
    ho_sum = [generate_split_math_episode(2000 + i, op_filter="sum", split="eval_A15_heldout_pairs") for i in range(100)]

    # Verify strict disjointness of `(x, y)` basket pairs between train and A15 heldout:
    tr_pairs = {(int(ep.metadata["x"]), int(ep.metadata["y"])) for ep in tr_sum}
    ho_pairs = {(int(ep.metadata["x"]), int(ep.metadata["y"])) for ep in ho_sum}
    assert tr_pairs.isdisjoint(HELDOUT_MATH_PAIRS)
    assert ho_pairs.issubset(HELDOUT_MATH_PAIRS)
    assert len(ho_pairs) == len(HELDOUT_MATH_PAIRS)

    # Verify all 4 Menagerie admission gates on `split_math` (`floor ~ 20%`, `A12 lobotomy ~ 20%`, `BoW ~ 20%`):
    rep = verify_game_admission_gates(tr_sum, k_constrained=1, shortcut_tol=0.09)
    assert rep.admitted is True
    assert rep.floor_payoff <= 0.32
    assert rep.lobotomized_ceiling_payoff <= 0.45


def test_pronoun_game_passes_admission_gates_and_isolates_bystander_names():
    tr_p = [generate_pronoun_episode(3000 + i, listener_kid="Sam", heldout_bystanders=False) for i in range(240)]
    ho_p = [generate_pronoun_episode(4000 + i, listener_kid="Sam", heldout_bystanders=True) for i in range(80)]

    rep = verify_game_admission_gates(tr_p, k_constrained=1, shortcut_tol=0.09)
    assert rep.admitted is True

    tr_names = {b[0] for b in TRAIN_BYSTANDERS}
    ho_names = {b[0] for b in HELDOUT_BYSTANDERS}
    assert tr_names.isdisjoint(ho_names)
    for ep in ho_p:
        assert not any(n in ep.listener_text for n in tr_names)


def test_self_identity_prompts_are_character_identical_without_name_leaks():
    tok = ByteBPETokenizer.train_from_texts(["Lily Sam friend name play map basket"], 280)
    lily_rows = build_self_identity_sft_rows(tok, "Lily", num_rows=8, seed=1)
    sam_rows = build_self_identity_sft_rows(tok, "Sam", num_rows=8, seed=1)

    # Prompts for non-name-mentioning questions (`What is your name?`, `Who are you?`) must be 100% identical!
    assert lily_rows[0][0] == sam_rows[0][0]
    assert lily_rows[1][0] == sam_rows[1][0]
    # While target weight responses differ (`My name is Lily.` vs `My name is Sam.`):
    assert lily_rows[0][1] != sam_rows[0][1]
