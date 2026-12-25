"""Formalized Selection Calculus AST ablations powered by `SelMutator`.

Maps domain-meaningful Menagerie and Transformer knockouts (such as `A7` Anchor Off,
`A1` No-Message-PG, `A9` Pure Supervised Twin, unclipped policy gradient, single-layer
`unrepeat`, and positional-bias removal) onto exact, deterministic `SelMutator` syntax-tree
rewrites over `src/models/*.sel`, eliminating ad-hoc duplicate `.sel` files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Sequence

from sel_mutator import BYPASSABLE, Mutant, SelMutator, Site

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_MODELS_DIR = REPO_ROOT / "src" / "models"

NamedSelAblation = Literal[
    "A7_anchor_off",
    "A1_no_msg_pg",
    "A9_pure_sft",
    "pure_rl_no_sft",
    "unclipped_pg",
    "single_layer",
    "no_pos_bias",
    "cheap_talk_no_anchor",
    "dream_anchor_off",
    "dream_no_replay",
]

EXTENDED_BYPASSABLE = BYPASSABLE | {"rms", "silu"}


def load_sel_model_source(model_name_or_path: str | Path) -> str:
    """Load canonical `.sel` source from `src/models/<name>.sel` or an explicit path."""
    p = Path(model_name_or_path)
    if not p.is_file():
        cand = SRC_MODELS_DIR / (p.name if p.suffix == ".sel" else f"{p.name}.sel")
        if cand.is_file():
            p = cand
        else:
            raise FileNotFoundError(f"Could not find .sel model at {model_name_or_path} or {cand}")
    return p.read_text(encoding="utf-8")


def build_named_sel_ablation(
    source_or_path: str | Path,
    ablation: NamedSelAblation,
) -> Mutant:
    """Construct a deterministic `Mutant` for a named Menagerie or Transformer knockout via `SelMutator`."""
    if isinstance(source_or_path, Path) or (
        isinstance(source_or_path, str) and "\n" not in source_or_path and source_or_path.endswith(".sel")
    ):
        source = load_sel_model_source(source_or_path)
    else:
        source = str(source_or_path)

    mutator = SelMutator(source, bypassable=EXTENDED_BYPASSABLE, protect=("pos", "M", "Dtr", "Dte"))

    chosen: List[Site] = []
    if ablation == "A7_anchor_off":
        # Drop `BETA * kl_tok(nll[i], rnll[i])` in both `fit` and `game_obj`
        chosen = [
            s
            for s in mutator.sites
            if s.kind == "drop_term"
            and s.where in ("fit", "game_obj")
            and "drop term `BETA * kl_tok" in s.text
        ]
    elif ablation == "A1_no_msg_pg":
        # `m_msg[...] + m_ans[...]`: pick `detail == "left"` at the exact AST path whose `right` drops `m_ans[i]`
        ans_paths = {
            (s.where, s.path)
            for s in mutator.sites
            if s.kind == "drop_term"
            and s.where in ("fit", "game_obj")
            and s.detail == "right"
            and "drop term `m_ans[i]" in s.text
        }
        chosen = [
            s
            for s in mutator.sites
            if s.kind == "drop_term" and s.detail == "left" and (s.where, s.path) in ans_paths
        ]
    elif ablation == "A9_pure_sft":
        # `(m_msg[...] + m_ans[...]) + ALPHA_SFT * ...`: pick `detail == "left"` at the exact AST path whose `right` drops `ALPHA_SFT`
        sft_paths = {
            (s.where, s.path)
            for s in mutator.sites
            if s.kind == "drop_term"
            and s.where in ("fit", "game_obj")
            and s.detail == "right"
            and "drop term `ALPHA_SFT * m_sft" in s.text
        }
        chosen = [
            s
            for s in mutator.sites
            if s.kind == "drop_term" and s.detail == "left" and (s.where, s.path) in sft_paths
        ]
    elif ablation == "pure_rl_no_sft":
        # Drop `ALPHA_SFT * m_sft[i] * nll[i]` in both `fit` and `game_obj`
        chosen = [
            s
            for s in mutator.sites
            if s.kind == "drop_term"
            and s.where in ("fit", "game_obj")
            and "drop term `ALPHA_SFT * m_sft" in s.text
        ]
    elif ablation == "unclipped_pg":
        # Bypass `clip(r, 1 - EPS, 1 + EPS)` inside `pg_surr`
        chosen = [
            s
            for s in mutator.sites
            if s.kind == "bypass" and s.where == "pg_surr" and "remove `clip` around `r`" in s.text
        ]
    elif ablation == "single_layer":
        # Replace `block(...) ** NL` with a single `block(...)`
        chosen = [s for s in mutator.sites if s.kind == "unrepeat" and s.where == "net"]
    elif ablation == "no_pos_bias":
        # Drop ALiBi slope term in `r2_08` (`alibi`) or `posenc(L, DM)` stage in `bpe.sel` (`net`)
        alibi_sites = [
            s
            for s in mutator.sites
            if s.kind == "drop_term" and s.where == "alibi" and "slope[h]" in s.text and s.detail == "right"
        ]
        posenc_sites = [
            s
            for s in mutator.sites
            if s.kind == "drop_stage" and s.where == "net" and "drop stage `posenc(" in s.text
        ]
        chosen = alibi_sites if alibi_sites else posenc_sites
    elif ablation == "cheap_talk_no_anchor":
        # Drop `+ TAU * (e_l[m] * e_l[m])` inside `sender_loss` of `menagerie_cheap_talk.sel`
        chosen = [
            s
            for s in mutator.sites
            if s.kind == "drop_term"
            and s.where == "sender_loss"
            and s.detail == "right"
            and s.text.startswith("drop term `TAU *")
        ]
    elif ablation == "dream_anchor_off":
        # Drop `BETA * kl_tok(nll[i], rnll[i])` in `dream_bpe.sel` (`fit` and `dream_obj`)
        chosen = [
            s
            for s in mutator.sites
            if s.kind == "drop_term"
            and s.where in ("fit", "dream_obj")
            and "drop term `BETA * kl_tok" in s.text
        ]
    elif ablation == "dream_no_replay":
        # Drop `ALPHA_SFT * m_sft[i] * nll[i]` replay anchor in `dream_bpe.sel` (`fit` and `dream_obj`)
        chosen = [
            s
            for s in mutator.sites
            if s.kind == "drop_term"
            and s.where in ("fit", "dream_obj")
            and "drop term `ALPHA_SFT * m_sft" in s.text
        ]
    else:
        raise ValueError(f"Unknown named SEL ablation: {ablation!r}")

    if not chosen:
        raise ValueError(f"No matching AST sites found for ablation {ablation!r}")
    return mutator.mutate_sites(chosen)


def summarize_model_ablations(model_path: Path) -> Dict[str, object]:
    """Return site count, total energy, and named knockout hashes/diffs for `model_path`."""
    src = model_path.read_text(encoding="utf-8")
    m = SelMutator(src, bypassable=EXTENDED_BYPASSABLE, protect=("pos", "M", "Dtr", "Dte"))
    named_out: Dict[str, Dict[str, object]] = {}
    candidates: Sequence[NamedSelAblation] = (
        "A7_anchor_off",
        "A1_no_msg_pg",
        "A9_pure_sft",
        "pure_rl_no_sft",
        "unclipped_pg",
        "single_layer",
        "no_pos_bias",
        "cheap_talk_no_anchor",
        "dream_anchor_off",
        "dream_no_replay",
    )
    for name in candidates:
        try:
            mut = build_named_sel_ablation(src, name)
            named_out[name] = {
                "id": mut.id,
                "num_edits": len(mut.edits),
                "diff": mut.diff,
            }
        except ValueError:
            continue
    return {
        "file": str(model_path.relative_to(REPO_ROOT)),
        "num_sites": len(m.sites),
        "total_energy": m.total_energy(),
        "named_ablations": named_out,
    }
