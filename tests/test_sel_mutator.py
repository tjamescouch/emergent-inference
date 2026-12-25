"""Tests for `SelMutator`, pure-SEL `src/models/*.sel` layout, and `sel2metal` AST ablations."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from sel_mutator import SelMutator
import sel

from emergent_inference.menagerie import Sel2MetalBpeRunner, SelBpeSpec, token_nll_bpe_sel_numpy
from emergent_inference.sel_ablation import build_named_sel_ablation, summarize_model_ablations
from emergent_inference.sel_stream import (
    Sel2MetalEmergentRunner,
    SelGameBatch,
    SelR208Spec,
    find_sel2metal_binary,
    init_r2_08_params_numpy,
    token_nll_r2_08_numpy,
)
from sel_mutator import SelMutator

REPO_ROOT = Path(__file__).resolve().parents[1]

SRC = """
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 (pos[j] - pos[i] > 0)
ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)
attn(dm) ? Wq[dm, dm] = \\xs. y
  where y[i] = xs[i] + +[j: 0..L-1] Wq norm(xs[j])
block(dm, dh) = attn(dm) >> ffn(dm, dh)
net = block(DM, DH) ** NL
fit = @ E[(x, y) ~ D] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 1000) batch 64
"""


# ---------------------------------------------------------------------------
# 1. Core `SelMutator` Contract Tests (Verbatim Suite)
# ---------------------------------------------------------------------------


def test_zero_energy_is_identity():
    m = SelMutator(SRC)
    assert m.mutate(0.0).source == m.original
    assert m.mutate(0.0).edits == ()


def test_every_mutant_parses_back_to_its_tree():
    m = SelMutator(SRC)
    for mut in m.singles() + m.ladder() + m.sample(0.4, 6):
        assert tuple(sel.parse(mut.source)) == mut.tree
        assert tuple(sel.parse(mut.unicode)) == mut.tree


def test_ladder_is_nested():
    m = SelMutator(SRC, seed=3)
    lad = m.ladder((0.1, 0.3, 0.6, 1.0))
    for lo, hi in zip(lad, lad[1:]):
        assert hi.edits[: len(lo.edits)] == lo.edits
    assert lad[-1].energy == pytest.approx(1.0)


def test_positive_energy_changes_something():
    m = SelMutator(SRC)
    mut = m.mutate(0.01)
    assert len(mut.edits) == 1 and mut.source != m.original


def test_structural_code_is_left_alone():
    m = SelMutator(SRC)
    assert not [s for s in m.sites if s.where in ("pos", "M")]
    full = m.mutate(1.0).source
    assert "0..L - 1" in full or "+[j" not in full
    assert "linspace(0, L - 1, L)" in full


def test_targets_and_protect():
    assert {s.where for s in SelMutator(SRC, targets=("ffn",)).sites} == {"ffn"}
    assert "ffn" not in {s.where for s in SelMutator(SRC, protect=("ffn",)).sites}


def test_expected_sites_on_ffn():
    kinds = sorted(s.kind for s in SelMutator(SRC, targets=("ffn",)).sites)
    assert kinds == ["bypass"] * 2 + ["drop_term"] * 6


def test_perturb_is_opt_in_and_keeps_integers():
    assert not [s for s in SelMutator(SRC).sites if s.kind == "perturb"]
    m = SelMutator(SRC, kinds=("perturb",), targets=("fit",))
    out = m.mutate(1.0).source
    assert "adam(0.002, " in out or "adam(0.0005, " in out
    assert "adam(0.001, 1000)" not in out
    assert "batch 64" in out


def test_validator_filters():
    m = SelMutator(SRC, validate=lambda s: "relu" in s)
    assert all("relu" in mut.source for mut in m.singles())
    assert "relu" in m.mutate(1.0).source


def test_same_seed_same_mutant():
    a = SelMutator(SRC, seed=7).mutate(0.5)
    b = SelMutator(SRC, seed=7).mutate(0.5)
    assert a.id == b.id and a.source == b.source


# ---------------------------------------------------------------------------
# 2. Pure-SEL `src/models/*.sel` Project Structure & `sel2metal` AST Knockouts
# ---------------------------------------------------------------------------


def test_src_directory_contains_only_pure_sel_files() -> None:
    """Enforce project convention: `src/` holds ONLY `.sel` files (`src/models/*.sel`)."""
    src_dir = REPO_ROOT / "src"
    assert src_dir.is_dir(), "Expected top-level src/ directory"
    models_dir = src_dir / "models"
    assert models_dir.is_dir(), "Expected src/models/ directory"

    all_files = [p for p in src_dir.rglob("*") if p.is_file() and p.name != ".DS_Store"]
    assert len(all_files) >= 3, f"Expected >= 3 .sel files in src/models, found {all_files}"
    non_sel = [str(p.relative_to(REPO_ROOT)) for p in all_files if p.suffix != ".sel"]
    assert not non_sel, f"Non-.sel files are forbidden inside src/: {non_sel}"


def test_all_src_models_roundtrip_and_named_ablations_execute_in_sel2metal() -> None:
    exe = find_sel2metal_binary()
    validator = SelMutator.compiles(exe)

    for sel_file in sorted((REPO_ROOT / "src" / "models").glob("*.sel")):
        src = sel_file.read_text(encoding="utf-8")
        m = SelMutator(src, protect=("pos", "M", "Dtr", "Dte"), validate=validator)
        assert len(m.sites) >= 2
        assert validator(m.mutate(0.25).source)
        summary = summarize_model_ablations(sel_file)
        assert int(summary["num_sites"]) >= 2

    # Verify `A7_anchor_off` AST rewrite on `emergent_game.sel` removes `BETA * kl_tok` and matches
    # exact `beta = 0.0` numerical objective in `sel2metal --backend cpu` to `< 1e-11`!
    a7_r2 = build_named_sel_ablation("emergent_game.sel", "A7_anchor_off")
    assert "BETA * kl_tok" not in a7_r2.source
    assert validator(a7_r2.source)

    spec = SelR208Spec(name="a7_ast_check", L=16, DM=16, NH=2, DK=8, DHG=32, NL=2, V=128, batch=4)
    params = init_r2_08_params_numpy(spec, seed=11, dtype=np.float64)
    rng = np.random.default_rng(12)
    Xtr = rng.integers(0, spec.V, size=(4, spec.L), dtype=np.int32)
    Ytr = rng.integers(0, spec.V, size=(4, spec.L), dtype=np.int32)
    OldNLL = token_nll_r2_08_numpy(params, Xtr, Ytr, dtype=np.float64)
    # Give RefNLL a huge offset (2.5 nats) so any surviving KL term would shift `game_obj` massively:
    RefNLL = OldNLL + 2.5
    MsgMask = np.ones((4, spec.L), dtype=np.float64)
    Zero = np.zeros((4, spec.L), dtype=np.float64)
    Adv = np.full((4, spec.L), 0.4, dtype=np.float64)
    batch = SelGameBatch(Xtr=Xtr, Ytr=Ytr, OldNLL=OldNLL, RefNLL=RefNLL, Adv=Adv, MsgMask=MsgMask, AnsMask=Zero, SftMask=Zero)

    # Even when passing `beta = 0.50` at runtime, the `A7_anchor_off` AST mutant ignores KL completely!
    run_a7_ast = Sel2MetalEmergentRunner(spec=spec, params=params, backend="cpu", beta=0.50, sel_source=a7_r2.source)
    run_beta0 = Sel2MetalEmergentRunner(spec=spec, params=params, backend="cpu", beta=0.0)
    res_ast = run_a7_ast.step_batch(batch, lr=0.0, steps=1, minibatch_size=4)
    res_b0 = run_beta0.step_batch(batch, lr=0.0, steps=1, minibatch_size=4)
    assert abs(res_ast["game_obj"] - res_b0["game_obj"]) < 1e-11

    # Also verify `A9_pure_sft` and `no_pos_bias` on `emergent_game_bpe.sel`
    a9_bpe = build_named_sel_ablation("emergent_game_bpe.sel", "A9_pure_sft")
    assert "pg_surr(nll[i]" not in a9_bpe.source
    assert validator(a9_bpe.source)

    nopos_bpe = build_named_sel_ablation("emergent_game_bpe.sel", "no_pos_bias")
    assert ">> posenc(" not in nopos_bpe.source
    assert validator(nopos_bpe.source)
    bpe_spec = SelBpeSpec(name="bpe_check", L=16, DM=16, NH=2, DK=8, DH=32, NL=1, V=64, batch=2)
    bpe_params = {
        k: (np.zeros(sh, dtype=np.float64) if len(sh) == 1 else (rng.standard_normal(sh) * 0.1).astype(np.float64))
        for k, sh in bpe_spec.param_shapes().items()
    }
    Xb = rng.integers(0, 64, size=(2, 16), dtype=np.int32)
    Yb = rng.integers(0, 64, size=(2, 16), dtype=np.int32)
    On = token_nll_bpe_sel_numpy(bpe_params, Xb, Yb, dtype=np.float64)
    Zb = np.zeros((2, 16), dtype=np.float64)
    Sb = np.ones((2, 16), dtype=np.float64)
    b_batch = SelGameBatch(Xtr=Xb, Ytr=Yb, OldNLL=On, RefNLL=On, Adv=Zb, MsgMask=Zb, AnsMask=Zb, SftMask=Sb)
    run_a9 = Sel2MetalBpeRunner(spec=bpe_spec, params=bpe_params, backend="cpu", alpha_sft=1.0, sel_source=a9_bpe.source)
    r_a9 = run_a9.step_batch(b_batch, lr=0.0, steps=1, minibatch_size=2)
    assert abs(r_a9["game_obj"] - float(np.mean(np.sum(On, axis=-1) / 16.0))) < 1e-10
