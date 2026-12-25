"""Clean CLI driver for AST-level `.sel` ablations on `src/models/*.sel`.

Examples:
    # List all ablation sites in src/models/emergent_game.sel
    python3 scripts/ablate_sel.py src/models/emergent_game.sel

    # Emit a named Menagerie AST knockout (e.g. A7_anchor_off, A9_pure_sft, single_layer)
    python3 scripts/ablate_sel.py src/models/emergent_game.sel --named A7_anchor_off --diff

    # Emit a nested dose-response energy ladder (0.1, 0.25, 0.5, 1.0)
    python3 scripts/ablate_sel.py src/models/emergent_game_bpe.sel --ladder 0.1,0.25,0.5,1.0 --targets attn ffn
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from emergent_inference.sel_ablation import EXTENDED_BYPASSABLE, build_named_sel_ablation
from sel_mutator import ALL_KINDS, DEFAULT_KINDS, SelMutator


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect and generate AST ablations on src/models/*.sel.")
    ap.add_argument("file", nargs="?", default=str(REPO_ROOT / "src" / "models" / "emergent_game.sel"))
    ap.add_argument("--energy", type=float, default=None, help="Energy fraction in [0, 1].")
    ap.add_argument("--ladder", default=None, help="Comma-separated energy ladder (e.g. 0.1,0.25,0.5,1.0).")
    ap.add_argument(
        "--named",
        choices=(
            "A7_anchor_off",
            "A1_no_msg_pg",
            "A9_pure_sft",
            "pure_rl_no_sft",
            "unclipped_pg",
            "single_layer",
            "no_pos_bias",
        ),
        default=None,
        help="Emit a named Menagerie or architecture AST ablation.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--protect", nargs="*", default=("pos", "M", "Dtr", "Dte"))
    ap.add_argument("--kinds", nargs="*", default=DEFAULT_KINDS, choices=ALL_KINDS)
    ap.add_argument("--diff", action="store_true", help="Print unified diff instead of full source.")
    ap.add_argument("--unicode", action="store_true")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args(argv)

    src = Path(args.file).read_text(encoding="utf-8")

    if args.named is not None:
        mut = build_named_sel_ablation(src, args.named)
        out_txt = mut.diff if args.diff else (mut.unicode if args.unicode else mut.source)
        if args.out:
            Path(args.out).write_text((mut.unicode if args.unicode else mut.source) + "\n", encoding="utf-8")
            print(mut)
        else:
            print(out_txt)
        return 0

    m = SelMutator(
        src,
        seed=args.seed,
        targets=args.targets,
        protect=args.protect,
        kinds=args.kinds,
        bypassable=EXTENDED_BYPASSABLE,
    )

    if args.ladder is not None:
        levels = [float(x.strip()) for x in args.ladder.split(",") if x.strip()]
        for mut in m.ladder(levels, seed=args.seed):
            print(mut)
            if args.diff and mut.diff:
                print(mut.diff)
        return 0

    if args.energy is None:
        for s in m.sites:
            print(s)
        print(f"{len(m.sites)} sites; energy 1.0 spends {m.total_energy():g}")
        return 0

    mut = m.mutate(args.energy, seed=args.seed)
    out_txt = mut.diff if args.diff else (mut.unicode if args.unicode else mut.source)
    if args.out:
        Path(args.out).write_text((mut.unicode if args.unicode else mut.source) + "\n", encoding="utf-8")
        print(mut)
    else:
        print(out_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
