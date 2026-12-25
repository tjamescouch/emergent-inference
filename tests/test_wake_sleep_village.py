"""Unit, admission-gate, and `SelMutator` AST tests for `dream_bpe.sel` and `wake_sleep_village.py`."""

from __future__ import annotations

import numpy as np
import pytest

from emergent_inference.menagerie import SelBpeSpec, verify_game_admission_gates
from emergent_inference.menagerie_push import generate_honest_traitor_episode
from emergent_inference.sel_ablation import build_named_sel_ablation
from emergent_inference.sel_stream import find_sel2metal_binary
from emergent_inference.wake_sleep_village import (
    Sel2MetalDreamBpeRunner,
    SelDreamBatch,
    VILLAGE_DISTRACTOR_WORDS,
    VILLAGE_EXPLORER_POOL_16,
    VILLAGE_USEFUL_WORDS,
    format_finger_counting_trace,
    format_tom_epistemic_trace,
    generate_village_quest_episode,
)


def test_dream_bpe_sel_mutator_ablations_and_cpu_execution():
    mut_anchor = build_named_sel_ablation("dream_bpe.sel", "dream_anchor_off")
    mut_replay = build_named_sel_ablation("dream_bpe.sel", "dream_no_replay")
    assert "kl_tok(nll[i], rnll[i])" not in mut_anchor.source.split("fit =")[1]
    assert "ALPHA_SFT" not in mut_replay.source

    try:
        find_sel2metal_binary()
    except FileNotFoundError:
        pytest.skip("sel2metal binary not built in this environment")

    spec = SelBpeSpec(name="tiny_dream", L=16, DM=16, NH=2, DK=8, DH=32, NL=1, V=64, batch=2)
    rng = np.random.default_rng(7)
    params = {k: rng.standard_normal(sh).astype(np.float64) * 0.02 for k, sh in spec.param_shapes().items()}
    n, L = 4, 16
    batch = SelDreamBatch(
        Xtr=rng.integers(0, 64, size=(n, L), dtype=np.int32),
        Ytr=rng.integers(0, 64, size=(n, L), dtype=np.int32),
        RefNLL=np.ones((n, L), dtype=np.float64),
        DMask=np.ones((n, L), dtype=np.float64),
        DConf=np.ones((n, L), dtype=np.float64),
        SftMask=np.zeros((n, L), dtype=np.float64),
    )
    runner = Sel2MetalDreamBpeRunner(spec, params, backend="cpu", beta=0.05, seed=1)
    out = runner.step_batch(batch, lr=1e-3, steps=2, minibatch_size=2)
    assert np.isfinite(out["dream_obj"])

    runner_mut = Sel2MetalDreamBpeRunner(spec, params, backend="cpu", seed=1, sel_source=mut_replay.source)
    out_mut = runner_mut.step_batch(batch, lr=1e-3, steps=2, minibatch_size=2)
    assert np.isfinite(out_mut["dream_obj"])


def test_village_quest_passes_all_four_admission_gates():
    eps = [generate_village_quest_episode(5000 + i) for i in range(240)]
    rep = verify_game_admission_gates(eps, k_constrained=1, shortcut_tol=0.09)
    assert rep.admitted is True
    assert 0.15 <= rep.floor_payoff <= 0.35
    assert 0.15 <= rep.lobotomized_ceiling_payoff <= 0.35
    assert set(VILLAGE_USEFUL_WORDS).isdisjoint(set(VILLAGE_DISTRACTOR_WORDS))
    assert len(VILLAGE_EXPLORER_POOL_16) == 16


def test_finger_counting_and_tom_trace_formatting():
    tr = format_finger_counting_trace(3, 5)
    assert tr == " count five left three -> count six left two -> count seven left one -> count eight left zero . Answer: eight"

    ep = generate_honest_traitor_episode(42, heldout_names=True)
    tom_tr = format_tom_epistemic_trace(ep)
    expected_slot = "first" if ep.metadata["honest_first"] else "second"
    assert f"trust {expected_slot}" in tom_tr
    assert f"Answer: {ep.optimal_action}" in tom_tr
