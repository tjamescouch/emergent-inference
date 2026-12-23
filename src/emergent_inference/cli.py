"""Command-line entry point invoked by `make reproduce` and phase targets."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

from emergent_inference.artefact_check import run_bow_artefact_check
from emergent_inference.config import DEFAULT_CONFIG
from emergent_inference.eval_sets import generate_all_eval_sets, sha256_file
from emergent_inference.generator import generate_problem, load_gpt2_token_counter

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "data" / "eval"
EXTERNAL_CACHE_PATH = REPO_ROOT / "data" / "external_cache" / "proofwriter_attnoneg_cwa.jsonl"

REQUIRED_PACKAGES = {
    "torch": "2.7.1",
    "transformers": "5.1.0",
    "datasets": "3.6.0",
    "numpy": "1.26.4",
    "scikit-learn": "1.7.2",
    "matplotlib": "3.10.7",
    "pytest": "9.0.1",
}


def cmd_check_env(strict: bool = False) -> int:
    """Inspect installed package versions using importlib.metadata (no heavy imports)."""
    print(f"Python: {platform.python_version()} ({sys.executable})")
    mismatches = []
    for pkg, pinned in REQUIRED_PACKAGES.items():
        try:
            installed = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            installed = "MISSING"
        status = "OK" if installed == pinned else f"WARN (pinned {pinned})"
        if installed == "MISSING" or (strict and installed != pinned):
            mismatches.append((pkg, pinned, installed))
        print(f"  {pkg:15s} {installed:10s} [{status}]")

    cfg = DEFAULT_CONFIG
    print(
        f"Protocol defaults: model={cfg.base_model_id}, "
        f"rounds={cfg.rounds}, msg_cap={cfg.message_token_cap}, "
        f"min_premise_tokens={cfg.min_agent_premise_tokens}, "
        f"scratchpad_cap={cfg.scratchpad_token_cap}"
    )
    if mismatches:
        print("Environment check failed:", mismatches, file=sys.stderr)
        return 1
    return 0


def cmd_phase1(regenerate: bool = False) -> int:
    """Execute Phase 1: generate/verify locked eval sets and run 3,000-problem BoW artefact check."""
    counter = load_gpt2_token_counter()
    manifest_path = EVAL_DIR / "manifest.json"

    if regenerate or not manifest_path.exists():
        print("Generating the four evaluation sets in data/eval/ ...")
        manifest = generate_all_eval_sets(
            eval_dir=EVAL_DIR,
            external_cache_jsonl=EXTERNAL_CACHE_PATH,
            per_set_count=300,
            token_counter=counter,
        )
    else:
        print("Verifying existing evaluation sets against data/eval/manifest.json ...")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, meta in manifest["sets"].items():
            fpath = EVAL_DIR / meta["file"]
            actual = sha256_file(fpath)
            if actual != meta["sha256"]:
                print(
                    f"SHA-256 mismatch on {name}: expected {meta['sha256']}, got {actual}",
                    file=sys.stderr,
                )
                return 1

    print("\nEvaluation sets summary:")
    for name, meta in manifest["sets"].items():
        print(
            f"  {name:16s} n={meta['count']:3d}  yes_rate={meta['yes_rate']:.3f}  "
            f"depths={meta['depth_counts']}  sha256={meta['sha256'][:12]}..."
        )

    print("\nRunning 3,000-problem Bag-of-Words + length/count artefact check (depths 1..3)...")
    problems = []
    for depth in (1, 2, 3):
        for i in range(500):
            base_seed = 200_000 + depth * 10_000 + i
            problems.append(
                generate_problem(
                    seed=base_seed,
                    depth=depth,
                    token_counter=counter,
                    force_chain_choices=(1, 1) if i % 2 == 0 else (2, 2),
                )
            )
            problems.append(
                generate_problem(
                    seed=base_seed + 5_000,
                    depth=depth,
                    token_counter=counter,
                    force_chain_choices=(1, 2) if i % 2 == 0 else (2, 1),
                )
            )

    res = run_bow_artefact_check(problems)
    print(
        f"  Whole-problem accuracy : {res.whole_problem_acc * 100:5.2f}% "
        f"(dev {abs(res.whole_problem_acc - 0.5) * 100:.2f} pts)"
    )
    print(
        f"  Agent A half accuracy  : {res.agent_a_acc * 100:5.2f}% "
        f"(dev {abs(res.agent_a_acc - 0.5) * 100:.2f} pts)"
    )
    print(
        f"  Agent B half accuracy  : {res.agent_b_acc * 100:5.2f}% "
        f"(dev {abs(res.agent_b_acc - 0.5) * 100:.2f} pts)"
    )
    print(
        f"  Gate check (<= 2.00 pts from 50.00%): "
        f"{'PASS' if res.passed else 'FAIL'} (max dev {res.max_deviation_from_chance * 100:.2f} pts)"
    )
    return 0 if res.passed else 1


def _not_yet_implemented(phase_name: str) -> int:
    print(
        f"{phase_name} is gated and not yet implemented. "
        "Each phase begins only after the previous phase gate is approved.",
        file=sys.stderr,
    )
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emergent-inference",
        description="Reproduction CLI for the Emergent Inference experiment.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("check-env", help="Verify Python and pinned package metadata.")
    p_env.add_argument("--strict", action="store_true", help="Fail on exact version mismatch.")

    p1 = sub.add_parser("phase1", help="Execute Phase 1 eval-set generation/check and BoW check.")
    p1.add_argument("--regenerate", action="store_true", help="Force regeneration of eval sets.")

    for phase in ("phase2", "phase3", "phase4"):
        sub.add_parser(phase, help=f"Execute {phase} pipeline.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check-env":
        return cmd_check_env(strict=args.strict)
    if args.command == "phase1":
        return cmd_phase1(regenerate=args.regenerate)
    return _not_yet_implemented(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
