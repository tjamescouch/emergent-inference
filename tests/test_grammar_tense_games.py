"""Unit & Gate-4 Bag-of-Words invariance tests for `Animals 12 & 13` (`grammar_tense_games.py`)."""

from __future__ import annotations

from collections import Counter

from emergent_inference.grammar_tense_games import (
    HELDOUT_A15_AGENTS,
    HELDOUT_A15_PEOPLE,
    HELDOUT_A15_TENSE_VERBS,
    HELDOUT_A15_TRANSITIVE_VERBS,
    TRAIN_AGENTS,
    TRAIN_PEOPLE,
    TRAIN_TENSE_VERBS,
    TRAIN_TRANSITIVE_VERBS,
    audit_grammar_tense_shortcuts,
    generate_reversible_grammar_episode,
    generate_tense_world_state_episode,
)


def test_grammar_and_tense_games_disjoint_A15_and_bag_of_words_invariance():
    assert {v[0] for v in TRAIN_TENSE_VERBS}.isdisjoint({v[0] for v in HELDOUT_A15_TENSE_VERBS})
    assert set(TRAIN_AGENTS).isdisjoint(set(HELDOUT_A15_AGENTS))
    assert {v[0] for v in TRAIN_TRANSITIVE_VERBS}.isdisjoint({v[0] for v in HELDOUT_A15_TRANSITIVE_VERBS})
    assert set(TRAIN_PEOPLE).isdisjoint(set(HELDOUT_A15_PEOPLE))

    audit = audit_grammar_tense_shortcuts()
    assert audit["relative_clause_exact_word_multiset_identity"] is True
    assert audit["tense_all_3_candidates_present_in_every_scene"] is True
    assert audit["reversible_grammar_both_entities_present_in_every_sentence"] is True
    assert audit["tense_num_unseen_irregular_verbs"] >= 5

    # Verify zero time adverbs leak into Animal 12 Tense episodes:
    forbidden_adverbs = {"yesterday", "tomorrow", "today", "earlier", "later", "now"}
    for i in range(60):
        ep = generate_tense_world_state_episode(i, heldout=True)
        scene_line = ep.prompt_text.splitlines()[0].lower()
        words = {w.strip(".,!?") for w in scene_line.split()}
        assert words.isdisjoint(forbidden_adverbs)
        assert ep.optimal_action in ep.actions

    # Verify embedded_doer Subject-Relative vs Object-Relative share 100% identical word multiset!
    for i in range(0, 40, 2):
        ep_r = generate_reversible_grammar_episode(i * 4 + 2, heldout=True, rung_override="relative_clause")
        if "found" not in ep_r.prompt_text.splitlines()[1]:
            s1 = ep_r.prompt_text.splitlines()[0].lower().strip(".")
            s2 = ep_r.flipped_syntax_prompt_text.splitlines()[0].lower().strip(".")
            assert Counter(s1.split()) == Counter(s2.split())
