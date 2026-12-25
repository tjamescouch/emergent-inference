"""Unit, admission-gate, `SEL` optimal-encoder, and `< 1e-10` `bpe.sel` parity tests for the Menagerie."""

from __future__ import annotations

import math
import numpy as np

from emergent_inference.generator import (
    approximate_bpe_token_count,
    generate_problem,
    mirror_problem_for_agent,
)
from emergent_inference.ladder_ablation import (
    evaluate_listener_on_episodes,
    train_stage1_listener_ladder,
    train_stage2_speaker_supervised,
    train_stage3_speaker_rl,
)
from emergent_inference.menagerie import (
    PADDING_POOL_WORDS,
    SHARED_VOCAB_32,
    BigBabyTalkModel,
    BpeSelKVCacheDecoder,
    Sel2MetalBpeRunner,
    SelBpeSpec,
    channel_capacity_bits,
    compute_sel_encoder_ceiling,
    forward_bpe_sel_numpy,
    gap_closed,
    generate_grid_map_episode,
    generate_referential_episode,
    token_nll_bpe_sel_numpy,
    verify_game_admission_gates,
    wrap_split_logic_episode,
)
from emergent_inference.sel_stream import ByteBPETokenizer, SelGameBatch


def test_shared_vocab_32_and_hint_membership() -> None:
    assert len(SHARED_VOCAB_32) == 32
    assert len(set(SHARED_VOCAB_32)) == 32
    assert math.isclose(channel_capacity_bits(1), 5.0, rel_tol=1e-9)
    assert math.isclose(channel_capacity_bits(2), 10.0, rel_tol=1e-9)
    assert math.isclose(gap_closed(0.625, 0.25, 1.0), 0.5, rel_tol=1e-9)
    for pw in PADDING_POOL_WORDS:
        assert pw in SHARED_VOCAB_32

    vocab_set = set(SHARED_VOCAB_32)
    ep_g2 = generate_grid_map_episode(7)
    ep_g3 = generate_referential_episode(11)
    prob_g1 = generate_problem(seed=19, depth=2, token_counter=approximate_bpe_token_count, min_premise_tokens=48)
    ep_g1 = wrap_split_logic_episode(prob_g1)

    for ep in (ep_g1, ep_g2, ep_g3):
        for lvl in range(5):
            for w in ep.oracle_hints[lvl]:
                assert w in vocab_set, f"Hint word {w!r} at level {lvl} of {ep.game_id} outside SHARED_VOCAB_32"


def test_game2_and_game3_pass_all_four_admission_gates() -> None:
    grid_eps = [generate_grid_map_episode(1000 + i) for i in range(240)]
    ref_eps = [generate_referential_episode(2000 + i) for i in range(240)]

    # Verify Game 3 exact 2-vs-2 attribute balance inside every episode's 4 candidates
    for ep in ref_eps[:30]:
        objs = ep.metadata["ordered_objs"]
        assert sum(1 for o in objs if o[0] == "big") == 2
        assert sum(1 for o in objs if o[1] == "dark") == 2
        assert sum(1 for o in objs if o[2] == "near") == 2

    rep_grid = verify_game_admission_gates(grid_eps, k_constrained=1, shortcut_tol=0.08)
    assert rep_grid.gate1_h_changes_action
    assert rep_grid.gate2_h_exceeds_channel
    assert rep_grid.gate3_listener_adds_info
    assert rep_grid.gate4_shortcuts_at_floor
    assert rep_grid.admitted

    rep_ref = verify_game_admission_gates(ref_eps, k_constrained=1, shortcut_tol=0.08)
    assert rep_ref.gate1_h_changes_action
    assert rep_ref.gate2_h_exceeds_channel
    assert rep_ref.gate3_listener_adds_info
    assert rep_ref.gate4_shortcuts_at_floor
    assert rep_ref.admitted


def test_game1_route_anchor_preserves_mirror_symmetry_and_gates() -> None:
    for seed in range(15):
        p = generate_problem(seed=50 + seed, depth=2, token_counter=approximate_bpe_token_count, min_premise_tokens=48)
        m_second = mirror_problem_for_agent(
            p,
            preserve_agent="B" if p.first_holder == "A" else "A",
            token_counter=approximate_bpe_token_count,
        )
        ep_p = wrap_split_logic_episode(p)
        ep_m = wrap_split_logic_episode(m_second)
        # Flipping speaker's hidden chain leaves listener's entire prompt character-identical while flipping label!
        assert ep_p.listener_text == ep_m.listener_text
        assert ep_p.optimal_action != ep_m.optimal_action

    logic_eps = [
        wrap_split_logic_episode(
            generate_problem(seed=300 + i, depth=2, token_counter=approximate_bpe_token_count, min_premise_tokens=48)
        )
        for i in range(120)
    ]
    rep = verify_game_admission_gates(logic_eps, k_constrained=1, shortcut_tol=0.10)
    assert rep.admitted


def test_sel_encoder_ceiling_monotone_on_grid_and_referential() -> None:
    grid_eps = [generate_grid_map_episode(4000 + i) for i in range(160)]
    ceil_grid = compute_sel_encoder_ceiling(grid_eps, codebook_sizes=(1, 2, 8), steps=350, lr=0.10)
    assert ceil_grid[1]["hard_deterministic_payoff"] <= 0.35
    assert ceil_grid[2]["hard_deterministic_payoff"] >= 0.42
    assert ceil_grid[8]["hard_deterministic_payoff"] >= 0.85

    ref_eps = [generate_referential_episode(5000 + i) for i in range(160)]
    ceil_ref = compute_sel_encoder_ceiling(ref_eps, codebook_sizes=(1, 8), steps=350, lr=0.10)
    assert ceil_ref[1]["hard_deterministic_payoff"] <= 0.35
    assert ceil_ref[8]["hard_deterministic_payoff"] >= 0.80


def _init_tiny_bpe_params(spec: SelBpeSpec, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    params: dict[str, np.ndarray] = {}
    for name, shp in spec.param_shapes().items():
        if len(shp) >= 2:
            params[name] = (rng.standard_normal(shp) / math.sqrt(float(shp[-1]))).astype(np.float64)
        else:
            params[name] = np.zeros(shp, dtype=np.float64)
    return params


def test_bpe_sel_kv_cache_and_sel2metal_referee_parity() -> None:
    spec = SelBpeSpec(name="tiny_bpe", L=16, DM=16, NH=2, DK=8, DH=32, NL=2, V=64, batch=4)
    params = _init_tiny_bpe_params(spec, seed=42)

    seq = np.array([3, 11, 7, 19, 25, 4, 9, 12, 31], dtype=np.int32)
    full_logits = forward_bpe_sel_numpy(params, seq, dtype=np.float64)
    dec = BpeSelKVCacheDecoder(params, max_seq=16, dtype=np.float64)
    l_prefill = dec.prefill(seq[:5])
    assert np.max(np.abs(l_prefill - full_logits[4])) < 1e-11
    for idx in range(5, len(seq)):
        l_step = dec.step_token(int(seq[idx]))
        assert np.max(np.abs(l_step - full_logits[idx])) < 1e-11

    # Verify Sel2MetalBpeRunner (`models/emergent_game_bpe.sel`) matches analytical float64 objective to < 1e-10
    rng = np.random.default_rng(7)
    Xtr = rng.integers(0, spec.V, size=(4, spec.L), dtype=np.int32)
    Ytr = rng.integers(0, spec.V, size=(4, spec.L), dtype=np.int32)
    OldNLL = token_nll_bpe_sel_numpy(params, Xtr, Ytr, dtype=np.float64)
    RefNLL = OldNLL + 0.05
    MsgMask = np.zeros((4, spec.L), dtype=np.float64)
    AnsMask = np.zeros((4, spec.L), dtype=np.float64)
    SftMask = np.zeros((4, spec.L), dtype=np.float64)
    Adv = np.zeros((4, spec.L), dtype=np.float64)
    MsgMask[:, 4:7] = 1.0
    Adv[:, 4:7] = 0.35
    SftMask[:, 12] = 1.0

    batch = SelGameBatch(
        Xtr=Xtr, Ytr=Ytr, OldNLL=OldNLL, RefNLL=RefNLL, Adv=Adv, MsgMask=MsgMask, AnsMask=AnsMask, SftMask=SftMask
    )
    runner = Sel2MetalBpeRunner(spec=spec, params=params, backend="cpu", eps=0.2, beta=0.05, alpha_sft=2.0, seed=0)
    res0 = runner.step_batch(batch, lr=0.0, steps=1, minibatch_size=4)

    # Analytical float64 referee at step 0 (lr = 0 -> weights unchanged, exact objective check)
    delta = OldNLL - RefNLL
    kl = np.exp(np.clip(delta, -10.0, 10.0)) - delta - 1.0
    pg = -1.0 * Adv
    expected_obj = float(np.mean(np.sum(MsgMask * (pg + 0.05 * kl) + 2.0 * SftMask * OldNLL, axis=-1) / spec.L))
    assert abs(res0["game_obj"] - expected_obj) < 1e-10


def test_ladder_stages_1_2_3_smoke_on_tiny_bpe_model(tmp_path) -> None:
    texts = [
        "Premises: Ann is tall. Routes for Ann: route one is tall; route two is kind. Question: Is Ann brave?",
        "Hint: take yes no check one two stop not Answer:",
    ] + [" " + w for w in SHARED_VOCAB_32]
    tok = ByteBPETokenizer.train_from_texts(texts, target_vocab_size=320)
    spec = SelBpeSpec(name="smoke_bpe", L=96, DM=16, NH=2, DK=8, DH=32, NL=1, V=tok.vocab_size, batch=4)
    params = {k: v.astype(np.float32) for k, v in _init_tiny_bpe_params(spec, seed=3).items()}
    dummy_npz = tmp_path / "dummy.npz"
    np.savez(dummy_npz, **{f"p::{k}": v for k, v in params.items()})
    mdl = BigBabyTalkModel(label="smoke_bpe", arch="bpe_sel", spec=spec, params=params, tokenizer=tok, npz_path=dummy_npz)

    eps = [
        wrap_split_logic_episode(
            generate_problem(seed=800 + i, depth=1, token_counter=approximate_bpe_token_count, min_premise_tokens=24)
        )
        for i in range(6)
    ]
    l_params, l_log = train_stage1_listener_ladder(mdl, eps, eps, backend="cpu", batch_size=3, seed=0)
    assert len(l_log) >= 1
    s2_params, _ = train_stage2_speaker_supervised(mdl, eps, backend="cpu", batch_size=3, seed=0)
    s3_params, s3_meta = train_stage3_speaker_rl(mdl, s2_params, l_params, eps, backend="cpu", batch_size=3, seed=0)
    assert s3_meta["steps"] == 2
    ev = evaluate_listener_on_episodes(
        mdl, l_params, eps, hint_level=4, speaker_params=s3_params, frozen_base_params=mdl.params
    )
    assert 0.0 <= ev["accuracy"] <= 1.0
