"""CPU-only conformance and `< 1e-11` referee tests for Stream 2 (`models/emergent_game.sel`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from emergent_inference.eval_sets import sha256_file
from emergent_inference.generator import approximate_bpe_token_count, generate_problem
from emergent_inference.sel_stream import (
    ByteBPETokenizer,
    Sel2MetalEmergentRunner,
    SelGameBatch,
    SelR208Spec,
    compile_emergent_sel_to_metal,
    eval_emergent_game_obj_numpy,
    find_sel2metal_binary,
    init_r2_08_params_numpy,
    run_sel_full_pipeline,
    token_nll_r2_08_numpy,
)


def _require_sel2metal() -> Path:
    try:
        return find_sel2metal_binary()
    except FileNotFoundError:
        pytest.skip("sel2metal binary not built locally")


def test_emergent_game_sel_emits_f32_and_df64_metal_shaders(tmp_path: Path) -> None:
    exe = _require_sel2metal()
    spec = SelR208Spec(name="tiny_check", L=32, DM=16, NH=2, DK=8, DHG=32, NL=1, V=280, batch=2)

    for prec in ("f32", "df64"):
        out_metal = tmp_path / f"emergent_{prec}.metal"
        info = compile_emergent_sel_to_metal(
            out_metal_path=out_metal,
            spec=spec,
            precision=prec,  # type: ignore[arg-type]
            sel2metal_bin=exe,
        )
        assert out_metal.exists()
        assert info["kernel_count"] >= 4
        assert info["metal_bytes"] > 1000


def test_sel2metal_cpu_matches_float64_numpy_referee_to_1e_11() -> None:
    """Zero-lr evaluation of `game_obj` in `sel2metal --backend cpu` must match NumPy to `< 1e-11`."""
    exe = _require_sel2metal()
    spec = SelR208Spec(name="ref_check", L=16, DM=16, NH=2, DK=8, DHG=32, NL=2, V=270, batch=4)
    params = init_r2_08_params_numpy(spec, seed=42, dtype=np.float64)
    ref_params = init_r2_08_params_numpy(spec, seed=99, dtype=np.float64)

    rng = np.random.default_rng(7)
    Xtr = rng.integers(0, spec.V, size=(4, spec.L), dtype=np.int32)
    Ytr = rng.integers(0, spec.V, size=(4, spec.L), dtype=np.int32)
    OldNLL = token_nll_r2_08_numpy(params, Xtr, Ytr, dtype=np.float64) + rng.normal(0.0, 0.05, size=(4, spec.L))
    RefNLL = token_nll_r2_08_numpy(ref_params, Xtr, Ytr, dtype=np.float64)
    Adv = rng.normal(0.0, 0.5, size=(4, spec.L))

    MsgMask = np.zeros((4, spec.L), dtype=np.float64)
    AnsMask = np.zeros((4, spec.L), dtype=np.float64)
    SftMask = np.zeros((4, spec.L), dtype=np.float64)
    MsgMask[:, 4:8] = 1.0
    AnsMask[:, 10] = 1.0
    SftMask[:, 12:15] = 1.0

    batch = SelGameBatch(
        Xtr=Xtr,
        Ytr=Ytr,
        OldNLL=OldNLL,
        RefNLL=RefNLL,
        Adv=Adv,
        MsgMask=MsgMask,
        AnsMask=AnsMask,
        SftMask=SftMask,
    )

    ref_obj = eval_emergent_game_obj_numpy(
        params, batch, eps=0.20, beta=0.07, alpha_sft=0.85, dtype=np.float64
    )

    runner = Sel2MetalEmergentRunner(
        spec=spec,
        params=params,
        backend="cpu",
        eps=0.20,
        beta=0.07,
        alpha_sft=0.85,
        seed=0,
        sel2metal_bin=exe,
    )
    # Zero learning rate step leaves weights untouched and evaluates exact `game_obj`
    s2m_out = runner.step_batch(batch, lr=0.0, steps=1, minibatch_size=4)
    assert abs(s2m_out["game_obj"] - ref_obj) < 1e-11, (
        f"sel2metal game_obj={s2m_out['game_obj']:.15f} vs NumPy={ref_obj:.15f}"
    )

    # Non-zero Adam step decreases the full-batch objective
    runner.step_batch(batch, lr=2e-3, steps=3, minibatch_size=4)
    after_obj = eval_emergent_game_obj_numpy(
        runner.params, batch, eps=0.20, beta=0.07, alpha_sft=0.85, dtype=np.float64
    )
    assert after_obj < ref_obj


@pytest.mark.parametrize("reward_mode", ["shared_binary", "split_ce_prob"])
def test_end_to_end_sel_stream_cpu_mini_rehearsal(tmp_path: Path, reward_mode: str) -> None:
    """Rehearse all 6 arms on Stream 2 (`sel2metal --backend cpu`) writing `docs/RESULTS_SEL.md`."""
    _require_sel2metal()
    eval_dir = tmp_path / "data" / "eval"
    eval_dir.mkdir(parents=True)

    for sname, depth, fam in [
        ("in_distribution", 1, "train"),
        ("deeper", 4, "train"),
        ("reworded", 1, "reworded"),
        ("external", 1, "train"),
    ]:
        rows = []
        for idx, choices in enumerate(((1, 1), (1, 2))):
            p = generate_problem(
                seed=1_600_000 + depth * 100 + idx,
                depth=depth,
                template_family=fam,  # type: ignore[arg-type]
                token_counter=approximate_bpe_token_count,
                min_premise_tokens=40,
                force_chain_choices=choices,  # type: ignore[arg-type]
            )
            d = p.to_json_dict()
            d["set_name"] = sname
            d["all_premises_text"] = p.all_premises_text
            rows.append(d)
        fpath = eval_dir / f"{sname}.jsonl"
        fpath.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")

    res = run_sel_full_pipeline(
        repo_root=tmp_path,
        ckpt_path=None,
        preset="tiny",
        backend="cpu",
        episodes=2,
        batch_size=2,
        num_seeds=1,
        kl_coef=0.05,
        lr=1e-4,
        reward_mode=reward_mode,  # type: ignore[arg-type]
        depths=(1,),
        enforce_step0_gate=False,
        min_premise_tokens=40,
    )
    assert res["step0_passed"] is True
    assert (tmp_path / "docs" / "RESULTS_SEL.md").exists()
    text = (tmp_path / "docs" / "RESULTS_SEL.md").read_text(encoding="utf-8")
    assert "`G-KL`" in text and "`S-trace`" in text


def test_kv_cache_decoder_parity_and_planted_alibi_bug() -> None:
    """Verify `R208KVCacheDecoder` matches uncached `forward_r2_08_numpy` to `< 1e-12` in `float64`,
    and that a planted ALiBi distance bug fails the parity check (`THESIS.md` T4).
    """
    from emergent_inference.sel_stream import R208KVCacheDecoder, forward_r2_08_numpy

    spec = SelR208Spec(name="kv_parity", L=32, DM=24, NH=4, DK=6, DHG=48, NL=2, V=128, batch=2)
    params = init_r2_08_params_numpy(spec, seed=17, dtype=np.float64)
    dec = R208KVCacheDecoder(params, max_seq=64, dtype=np.float64)

    prompt = [5, 19, 42, 7, 88, 12]
    logits_prefill = dec.prefill(prompt)
    logits_ref0 = forward_r2_08_numpy(params, np.asarray(prompt, dtype=np.int32), dtype=np.float64)[-1]
    assert np.max(np.abs(logits_prefill - logits_ref0)) < 1e-12

    seq = list(prompt)
    for next_tok in (33, 91, 4, 77, 105):
        seq.append(next_tok)
        logits_step = dec.step_token(next_tok)
        logits_ref = forward_r2_08_numpy(params, np.asarray(seq, dtype=np.int32), dtype=np.float64)[-1]
        assert np.max(np.abs(logits_step - logits_ref)) < 1e-12

    # Planted bug: corrupt cached position counter by +1 and verify parity check refutes it
    dec.pos += 1
    bad_logits = dec.step_token(11)
    good_logits = forward_r2_08_numpy(params, np.asarray(seq + [11], dtype=np.int32), dtype=np.float64)[-1]
    assert np.max(np.abs(bad_logits - good_logits)) > 1e-4


def test_fixed_vocab_bigbabytalk_bpe_json_without_oob_growth(tmp_path: Path) -> None:
    """Loading a `bpe.json` checkpoint directory where `' yes'` splits into 2 tokens must not
    grow `vocab_size` past `embed0.Em.shape[0]`, and must run `run_sel_full_pipeline` cleanly.
    """
    _require_sel2metal()
    ckpt_dir = tmp_path / "ckpt_bbt"
    ckpt_dir.mkdir(parents=True)

    # Only 2 merges (' n' -> 256, ' no' -> 257), so ' no' is 1 token [257] while ' yes' is 4 bytes!
    merges = [[32, 110, 256], [256, 111, 257]]
    (ckpt_dir / "bpe.json").write_text(
        json.dumps({"version": 1, "vocab_size": 258, "merges": merges}),
        encoding="utf-8",
    )
    spec = SelR208Spec(name="bbt_dir_test", L=64, DM=16, NH=2, DK=8, DHG=32, NL=1, V=258, batch=2)
    params = init_r2_08_params_numpy(spec, seed=3, dtype=np.float32)
    np.savez(ckpt_dir / "best.npz", **{f"p::{k}": v for k, v in params.items()})

    eval_dir = tmp_path / "data" / "eval"
    eval_dir.mkdir(parents=True)
    for sname in ("in_distribution", "deeper", "reworded", "external"):
        p = generate_problem(seed=9100, depth=1, token_counter=approximate_bpe_token_count, min_premise_tokens=20)
        d = p.to_json_dict()
        d["set_name"] = sname
        d["all_premises_text"] = p.all_premises_text
        (eval_dir / f"{sname}.jsonl").write_text(json.dumps(d) + "\n", encoding="utf-8")

    res = run_sel_full_pipeline(
        repo_root=tmp_path,
        ckpt_path=ckpt_dir,
        backend="cpu",
        episodes=2,
        batch_size=2,
        num_seeds=1,
        depths=(1,),
        enforce_step0_gate=False,
        min_premise_tokens=20,
    )
    assert res["step0_passed"] is True
    assert (tmp_path / "runs" / "sel" / "arm_P_baseline.json").exists()
