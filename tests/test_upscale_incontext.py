"""Unit & algebraic parity tests for function-preserving tensor upscaling (`N -> ~4.5N`, `L=128 -> L=512`)."""

from __future__ import annotations

import numpy as np

from emergent_inference.menagerie import SelBpeSpec, forward_bpe_sel_numpy
from emergent_inference.upscale_incontext import (
    INCONTEXT_DIALECT_TRAIN_WORDS,
    INCONTEXT_DIALECT_UNSEEN_WORDS_A15,
    INCONTEXT_REP_TRAIN_NAMES,
    INCONTEXT_REP_UNSEEN_NAMES_A15,
    generate_incontext_dialect_episode,
    generate_incontext_reputation_tom_episode,
    upscale_kid_bpe_params,
)


def test_upscale_kid_bpe_params_exact_float64_step0_parity_and_symmetry_breaking():
    small_spec = SelBpeSpec(name="mini_kid", L=16, DM=12, NH=2, DK=6, DH=24, NL=4, V=48, batch=2)
    rng = np.random.default_rng(123)
    small_params = {
        k: rng.normal(0.0, 0.08, size=sh).astype(np.float64)
        for k, sh in small_spec.param_shapes().items()
    }

    big_params, receipt = upscale_kid_bpe_params(
        small_params,
        small_spec,
        new_L=64,
        extra_interleaved_layers=2,
        perturb_scale=0.01,
        seed=99,
        dtype=np.float64,
    )
    assert receipt.big_spec.DM == 24
    assert receipt.big_spec.NH == 4
    assert receipt.big_spec.DH == 48
    assert receipt.big_spec.NL == 6
    assert receipt.big_spec.L == 64
    assert len(receipt.interleaved_new_layers) == 2

    # 1. Exact Step-0 functional equivalence across arbitrary sequences up to `small_spec.L`:
    X_test = rng.integers(0, 48, size=(3, 16), dtype=np.int64)
    lg_s = forward_bpe_sel_numpy(small_params, X_test, dtype=np.float64)
    lg_b = forward_bpe_sel_numpy(big_params, X_test, dtype=np.float64)
    assert np.max(np.abs(lg_b - lg_s)) < 1e-12

    # 2. Verify twin heads are NOT identical clones (symmetry is already broken at `O(0.01)`):
    cloned_idx = next(i for i in range(6) if i not in receipt.interleaved_new_layers)
    wq = big_params[f"attn{cloned_idx}.Wq"]
    assert float(np.max(np.abs(wq[0] - wq[2]))) > 1e-3
    wo = big_params[f"attn{cloned_idx}.Wo"]
    assert float(np.max(np.abs(wo[0, :12, :] - wo[0, 12:, :]))) > 1e-3


def test_incontext_multiround_episodes_disjoint_A15_pools():
    assert set(INCONTEXT_DIALECT_TRAIN_WORDS).isdisjoint(set(INCONTEXT_DIALECT_UNSEEN_WORDS_A15))
    assert set(INCONTEXT_REP_TRAIN_NAMES).isdisjoint(set(INCONTEXT_REP_UNSEEN_NAMES_A15))

    d_ep = generate_incontext_dialect_episode(42, heldout_words=True)
    assert d_ep.optimal_action in d_ep.actions
    assert "Round 1:" in d_ep.prompt_text and "Round 5:" in d_ep.prompt_text
    assert d_ep.prompt_text != d_ep.shuffled_history_prompt_text

    r_ep = generate_incontext_reputation_tom_episode(42, heldout_names=True)
    assert r_ep.optimal_action in r_ep.actions
    assert "Round 1:" in r_ep.prompt_text and "Thick fog" in r_ep.prompt_text
    assert r_ep.prompt_text != r_ep.shuffled_history_prompt_text
