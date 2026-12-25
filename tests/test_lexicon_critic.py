"""Unit & Gate-4 Bag-of-Subwords shortcut tests for `Animals 10 & 11` (`lexicon_critic.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from emergent_inference.lexicon_critic import (
    HELDOUT_A15_LEXICON_WITH_GLOSS,
    TRAIN_LEXICON_WITH_GLOSS,
    audit_lexicon_shortcuts,
    build_sentence_error_dataset,
    build_subword_deranged_lexicon_pairs,
)
from emergent_inference.sel_stream import ByteBPETokenizer


def test_subword_deranged_lexicon_passes_bag_of_subwords_shortcut_gate():
    bpe_path = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_104m_L512/bpe.json")
    if not bpe_path.is_file():
        pytest.skip("Local TinyStories bpe.json not present in CI")

    tok = ByteBPETokenizer.load_from_bigbabytalk_meta(bpe_path)
    tr_words = {w for w, _, _ in TRAIN_LEXICON_WITH_GLOSS}
    ho_words = {w for w, _, _ in HELDOUT_A15_LEXICON_WITH_GLOSS}
    assert tr_words.isdisjoint(ho_words)

    pairs = build_subword_deranged_lexicon_pairs(tok, HELDOUT_A15_LEXICON_WITH_GLOSS, seed=2027)
    assert len(pairs) >= 18
    audit = audit_lexicon_shortcuts(pairs)
    assert audit["exact_bpe_subword_multiset_identity"] is True
    assert audit["mean_bpe_len_real"] == audit["mean_bpe_len_fake"]
    assert audit["mean_char_len_real"] == audit["mean_char_len_fake"]
    assert audit["leave_one_out_subword_unigram_accuracy"] <= 0.50

    sents = build_sentence_error_dataset(pairs, split="eval_A15")
    cats = {e.category for e in sents}
    assert {"valid", "lexical_chimera", "grammar", "semantic", "incontext_vocab_misuse"}.issubset(cats)
    for e in sents:
        assert e.error_word in e.candidate_words
