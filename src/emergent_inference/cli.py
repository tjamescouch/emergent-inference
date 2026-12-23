"""Command-line entry point invoked by `make reproduce` and phase targets."""

from __future__ import annotations

import argparse
from importlib import metadata
import platform
import sys

from emergent_inference.config import DEFAULT_CONFIG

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

    for phase in ("phase1", "phase2", "phase3", "phase4"):
        sub.add_parser(phase, help=f"Execute {phase} pipeline.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check-env":
        return cmd_check_env(strict=args.strict)
    return _not_yet_implemented(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
