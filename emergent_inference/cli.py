"""Command-line entry point for both Stream 1 (PyTorch) and Stream 2 (`sel` / `sel2metal`)."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

from emergent_inference.artefact_check import run_bow_artefact_check
from emergent_inference.config import DEFAULT_CONFIG
from emergent_inference.eval_sets import generate_all_eval_sets, load_eval_set, sha256_file
from emergent_inference.generator import generate_problem, load_gpt2_token_counter
from emergent_inference.shortcuts import (
    report_external_proofwriter_shortcuts,
    run_shortcut_battery,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "data" / "eval"
EXTERNAL_CACHE_PATH = REPO_ROOT / "data" / "external_cache" / "proofwriter_attnoneg_cwa.jsonl"
LOCK_PATH = REPO_ROOT / "configs" / "lock.json"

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
    """Inspect installed package versions and optional `sel2metal` compiler availability."""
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

    from emergent_inference.sel_stream import find_sel2metal_binary

    try:
        s2m_bin = find_sel2metal_binary()
        print(f"  {'sel2metal':15s} {'READY':10s} [{s2m_bin}]")
    except FileNotFoundError:
        print(f"  {'sel2metal':15s} {'NOT FOUND':10s} [optional for Stream 2]")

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
    """Execute Phase 1: generate/verify v2 eval sets, 3,000-problem BoW check, and shortcut battery."""
    counter = load_gpt2_token_counter()
    manifest_path = EVAL_DIR / "manifest.json"

    if regenerate or not manifest_path.exists():
        print("Generating evaluation sets in data/eval/ (Generator v2, preserving external) ...")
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

    print("\nRunning Phase 1 Shortcut Battery (2,000 v2 problems per depth & family)...")
    all_shortcuts_ok = True
    for family in ("train", "reworded"):
        for depth in (1, 2, 3, 4, 5):
            sample_probs = [
                generate_problem(
                    seed=500_000 + (0 if family == "train" else 200_000) + depth * 10_000 + idx,
                    depth=depth,
                    template_family=family,  # type: ignore[arg-type]
                    token_counter=counter,
                )
                for idx in range(2000)
            ]
            rep = run_shortcut_battery(sample_probs, depth=depth)
            all_shortcuts_ok = all_shortcuts_ok and rep.passed_gate
            lb_str = " ".join(f"s{k}={v*100:4.1f}%" for k, v in rep.lookback_by_steps.items())
            print(
                f"  [{family:8s} d={depth}] wl=({rep.word_lookup_a_acc*100:4.1f}%,{rep.word_lookup_b_acc*100:4.1f}%) "
                f"dang={rep.dangling_antecedent_acc*100:4.1f}% "
                f"cnt=({rep.count_whole_acc*100:4.1f}%,{rep.count_a_acc*100:4.1f}%,{rep.count_b_acc*100:4.1f}%) "
                f"| {lb_str} [{'PASS' if rep.passed_gate else 'FAIL'}]"
            )

    ext_path = EVAL_DIR / "external.jsonl"
    if ext_path.exists():
        ext_rep = report_external_proofwriter_shortcuts(load_eval_set(ext_path))
        print("\nExternal ProofWriter diagnostic shortcut report (no gate):", json.dumps(ext_rep))

    if "deeper_lookback_reference" in manifest:
        print("Deeper 3-step lookback reference on locked set:", manifest["deeper_lookback_reference"].get("3"))

    return 0 if (res.passed and all_shortcuts_ok) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emergent-inference",
        description="CLI for Stream 1 (PyTorch) and Stream 2 (Selection Calculus / sel2metal).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("check-env", help="Verify Python packages and sel2metal binary.")
    p_env.add_argument("--strict", action="store_true")

    p1 = sub.add_parser("phase1", help="Run Phase 1 eval-set hash verification, BoW, and shortcut battery.")
    p1.add_argument("--regenerate", action="store_true")

    # Stream 1 (Python / PyTorch) commands
    pth = sub.add_parser("throughput", help="Time N game-RL steps on Stream 1 (PyTorch).")
    pth.add_argument("--device", default="auto")
    pth.add_argument("--steps", type=int, default=100)
    pth.add_argument("--batch-size", type=int, default=16)
    pth.add_argument("--reward-mode", choices=("shared_binary", "split_ce_prob"), default="shared_binary")

    ppil = sub.add_parser("pilot", help="Run Stream 1 depth-1 budget ladder (seed 0).")
    ppil.add_argument("--device", default="auto")
    ppil.add_argument("--budgets", default="1200,12000,120000")
    ppil.add_argument("--batch-size", type=int, default=16)
    ppil.add_argument("--kl-coef", type=float, default=0.05)
    ppil.add_argument("--reward-mode", choices=("shared_binary", "split_ce_prob"), default="shared_binary")

    p2 = sub.add_parser("phase2", help="Run Stream 1 Phase 2 baselines and depth-1 G-KL sweep.")
    p2.add_argument("--device", default="auto")
    p2.add_argument("--episodes", type=int, default=1200)
    p2.add_argument("--sweep-episodes", type=int, default=1200)
    p2.add_argument("--batch-size", type=int, default=16)
    p2.add_argument("--lr-lm", type=float, default=3e-5)
    p2.add_argument("--lr-value", type=float, default=1e-3)
    p2.add_argument("--reward-mode", choices=("shared_binary", "split_ce_prob"), default="shared_binary")
    p2.add_argument("--depths", default="1,2,3")

    plock = sub.add_parser("lock", help="Write pre-registration lock file configs/lock.json.")
    plock.add_argument("--kl-coef", type=float, required=True)
    plock.add_argument("--episodes", type=int, default=1200)
    plock.add_argument("--batch-size", type=int, default=16)
    plock.add_argument("--lr-lm", type=float, default=3e-5)
    plock.add_argument("--lr-value", type=float, default=1e-3)
    plock.add_argument("--reward-mode", choices=("shared_binary", "split_ce_prob"), default="shared_binary")
    plock.add_argument("--depths", default="1,2,3")
    plock.add_argument("--min-deeper-abs", type=float, default=None)

    p3 = sub.add_parser("phase3", help="Run Stream 1 Phase 3 full locked training across 5 seeds.")
    p3.add_argument("--device", default="auto")
    p3.add_argument("--no-resume", action="store_true")

    p4 = sub.add_parser("phase4", help="Run Stream 1 Phase 4 evaluation, drift plot, and RESULTS.md.")
    p4.add_argument("--device", default="auto")
    p4.add_argument("--eval-batch-size", type=int, default=32)

    # Stream 2 (`sel` / `sel2metal` / `bigbabytalk` `r2_08`) commands
    psel_c = sub.add_parser("sel-compile", help="Compile models/emergent_game.sel to standalone Metal shader.")
    psel_c.add_argument("--preset", choices=("tiny", "large_4m", "max_70m"), default="max_70m")
    psel_c.add_argument("--precision", choices=("f32", "df64"), default="f32")
    psel_c.add_argument("--out", default=str(REPO_ROOT / "runs" / "sel" / "emergent_game.metal"))

    psel_t = sub.add_parser("sel-throughput", help="Time game-RL steps on Stream 2 (`sel2metal`).")
    psel_t.add_argument("--preset", choices=("tiny", "large_4m", "max_70m"), default="tiny")
    psel_t.add_argument("--backend", choices=("cpu", "metal-f32", "metal-df64", "auto"), default="metal-f32")
    psel_t.add_argument("--steps", type=int, default=10)
    psel_t.add_argument("--batch-size", type=int, default=16)
    psel_t.add_argument("--reward-mode", choices=("shared_binary", "split_ce_prob"), default="shared_binary")
    psel_t.add_argument("--ckpt", default=None, help="Optional bigbabytalk .npz checkpoint path.")

    psel_r = sub.add_parser("sel-run", help="Execute full 6-arm Stream 2 (`sel` / `sel2metal`) study.")
    psel_r.add_argument("--ckpt", default=None, help="Path to bigbabytalk r2_08 .npz checkpoint.")
    psel_r.add_argument("--preset", choices=("tiny", "large_4m", "max_70m"), default="max_70m")
    psel_r.add_argument("--backend", choices=("cpu", "metal-f32", "metal-df64", "auto"), default="metal-f32")
    psel_r.add_argument("--episodes", type=int, default=1200)
    psel_r.add_argument("--batch-size", type=int, default=16)
    psel_r.add_argument("--seeds", type=int, default=5)
    psel_r.add_argument("--kl-coef", type=float, default=0.05)
    psel_r.add_argument("--lr", type=float, default=1e-4)
    psel_r.add_argument("--reward-mode", choices=("shared_binary", "split_ce_prob"), default="shared_binary")
    psel_r.add_argument("--depths", default="1,2,3")
    psel_r.add_argument("--skip-step0-gate", action="store_true")

    pmen = sub.add_parser(
        "menagerie",
        help="Execute docs/MENAGERIE.md signalling games & ablations (Games 1-3, Hint Ladder, RISC A1-A16).",
    )
    pmen.add_argument(
        "--ckpts",
        required=True,
        help="Comma-separated bigbabytalk checkpoint dirs or .npz files (e.g. A2_80M_bpe,chat_r2_08_simplewiki_max).",
    )
    pmen.add_argument("--backend", choices=("cpu", "metal-f32", "metal-df64", "auto"), default="metal-f32")
    pmen.add_argument("--step1-episodes", type=int, default=200)
    pmen.add_argument("--game1-episodes", type=int, default=320)
    pmen.add_argument("--eval-limit", type=int, default=150)
    pmen.add_argument("--batch-size", type=int, default=16)
    pmen.add_argument("--bpe-context-l", type=int, default=256)
    pmen.add_argument("--r2-context-l", type=int, default=384)
    pmen.add_argument("--skip-step1", action="store_true")
    pmen.add_argument("--skip-game1", action="store_true")
    pmen.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "menagerie"))
    pmen.add_argument("--results-md", default=str(REPO_ROOT / "results" / "menagerie" / "README.md"))

    pabl = sub.add_parser(
        "ablate-sel",
        help="Formalized SelMutator AST ablations (sites, energy ladders, named knockouts) on src/models/*.sel.",
    )
    pabl.add_argument("file", nargs="?", default=str(REPO_ROOT / "src" / "models" / "emergent_game.sel"))
    pabl.add_argument("--energy", type=float, default=None)
    pabl.add_argument("--ladder", default=None)
    pabl.add_argument("--named", default=None)
    pabl.add_argument("--seed", type=int, default=0)
    pabl.add_argument("--diff", action="store_true")
    pabl.add_argument("-o", "--out", default=None)

    ppush = sub.add_parser(
        "menagerie-push",
        help="Run extended Menagerie studies: Animal 7 SEL cheap-talk staircase, Animal 6 Honest/Traitor ToM, Animal 2 scaling, and untruncated Animal 1.",
    )
    ppush.add_argument(
        "--ckpts",
        required=True,
        help="Comma-separated bigbabytalk checkpoints across the scaling ladder (e.g. A2_1M4_bpe,A2_20M_bpe,A3_40M_bpe,A2_80M_bpe).",
    )
    ppush.add_argument("--backend", choices=("cpu", "metal-f32", "metal-df64", "auto"), default="metal-f32")
    ppush.add_argument("--train-episodes", type=int, default=320)
    ppush.add_argument("--eval-episodes", type=int, default=160)
    ppush.add_argument("--sft-steps", type=int, default=80)
    ppush.add_argument("--rl-rounds", type=int, default=3)
    ppush.add_argument("--rl-steps-per-round", type=int, default=12)
    ppush.add_argument("--out-json", default=str(REPO_ROOT / "runs" / "menagerie" / "menagerie_push.json"))
    ppush.add_argument("--out-md", default=str(REPO_ROOT / "results" / "menagerie" / "README.md"))

    p_do = sub.add_parser(
        "dual-oracle",
        help="Run Triple-Oracle (forward_chain + 2^m truth-table + Z3 SAT) & anti-shortcut audit.",
    )
    p_do.add_argument("--out", type=str, default="", help="Optional JSON output path.")

    p_ds = sub.add_parser(
        "deduction-sweep",
        help="Run 5-seed two-player signaling & OOD deduction RL sweep across locked eval sets.",
    )
    p_ds.add_argument("--seeds", type=str, default="0,1,2,3,4", help="Comma-separated seeds (0..9).")
    p_ds.add_argument("--episodes-per-depth", type=int, default=80)
    p_ds.add_argument("--steps", type=int, default=260)
    p_ds.add_argument("--no-gpt2-ref", action="store_true")
    p_ds.add_argument(
        "--out",
        type=str,
        default=str(REPO_ROOT / "results" / "deduction_sweep" / "deduction_sweep_5seed.json"),
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check-env":
        return cmd_check_env(strict=args.strict)
    if args.command == "phase1":
        return cmd_phase1(regenerate=args.regenerate)

    if args.command == "dual-oracle":
        from emergent_inference.dual_oracle import run_full_dual_oracle_and_shortcut_audit

        report = run_full_dual_oracle_and_shortcut_audit(eval_dir=EVAL_DIR)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["total_oracle_disagreements"] == 0 else 1

    if args.command == "deduction-sweep":
        from emergent_inference.deduction_sweep import run_full_deduction_sweep

        seed_tuple = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
        out_p = Path(args.out) if args.out else None
        summary = run_full_deduction_sweep(
            repo_root=REPO_ROOT,
            seeds=seed_tuple,
            episodes_per_depth=args.episodes_per_depth,
            steps=args.steps,
            include_gpt2_reference=not args.no_gpt2_ref,
            out_json=out_p,
        )
        print(f"Completed deduction sweep in {summary['total_wall_time_sec']:.1f}s -> {out_p}")
        return 0

    if args.command == "sel-compile":
        from emergent_inference.sel_stream import SEL_PRESETS, compile_emergent_sel_to_metal

        info = compile_emergent_sel_to_metal(
            out_metal_path=Path(args.out),
            spec=SEL_PRESETS[args.preset],
            precision=args.precision,
        )
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0

    if args.command == "sel-throughput":
        from emergent_inference.sel_stream import run_sel_throughput_benchmark

        info = run_sel_throughput_benchmark(
            preset=args.preset,
            backend=args.backend,
            steps=args.steps,
            batch_size=args.batch_size,
            reward_mode=args.reward_mode,
            ckpt_path=Path(args.ckpt) if args.ckpt else None,
        )
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0

    if args.command == "sel-run":
        from emergent_inference.sel_stream import run_sel_full_pipeline

        depths = tuple(int(x.strip()) for x in args.depths.split(",") if x.strip())
        res = run_sel_full_pipeline(
            repo_root=REPO_ROOT,
            ckpt_path=Path(args.ckpt) if args.ckpt else None,
            preset=args.preset,
            backend=args.backend,
            episodes=args.episodes,
            batch_size=args.batch_size,
            num_seeds=args.seeds,
            kl_coef=args.kl_coef,
            lr=args.lr,
            reward_mode=args.reward_mode,
            depths=depths,
            enforce_step0_gate=not args.skip_step0_gate,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("step0_passed", False) else 1

    if args.command == "menagerie-push":
        from emergent_inference.menagerie_push import run_full_menagerie_push

        ckpts = [Path(x.strip()) for x in args.ckpts.split(",") if x.strip()]
        run_full_menagerie_push(
            ckpt_paths=ckpts,
            backend=args.backend,
            train_episodes=args.train_episodes,
            eval_episodes=args.eval_episodes,
            sft_steps=args.sft_steps,
            rl_rounds=args.rl_rounds,
            rl_steps_per_round=args.rl_steps_per_round,
            out_json_path=Path(args.out_json),
            out_md_path=Path(args.out_md),
        )
        return 0

    if args.command == "menagerie":
        from emergent_inference.ladder_ablation import (
            run_game1_ladder_ablations,
            write_menagerie_results_markdown,
        )
        from emergent_inference.menagerie import (
            load_bigbabytalk_model,
            run_step1_prompted_games_ablation,
        )

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_paths = [Path(p.strip()).expanduser() for p in args.ckpts.split(",") if p.strip()]

        # For Step 1 (Games 2 & 3, <= 95 tokens), load bpe.sel at native L=128 (zero posenc change!)
        step1_models = []
        game1_models = []
        for cp in ckpt_paths:
            m_probe = load_bigbabytalk_model(cp)
            if m_probe.arch == "bpe_sel":
                step1_models.append(load_bigbabytalk_model(cp, context_l=128))
                game1_models.append(load_bigbabytalk_model(cp, context_l=args.bpe_context_l))
            else:
                step1_models.append(load_bigbabytalk_model(cp, context_l=192))
                game1_models.append(load_bigbabytalk_model(cp, context_l=args.r2_context_l))

        step1_json_path = out_dir / "step1_games2_3.json"
        if not args.skip_step1:
            step1_rep = run_step1_prompted_games_ablation(
                step1_models,
                num_episodes=args.step1_episodes,
            )
            step1_json_path.write_text(json.dumps(step1_rep, indent=2, sort_keys=True), encoding="utf-8")
        elif step1_json_path.is_file():
            step1_rep = json.loads(step1_json_path.read_text(encoding="utf-8"))
        else:
            step1_rep = {"games": {}}

        # Collect union of words with positive uplift in Games 2 & 3 for A16 cross-game transfer
        risc_union: list[str] = []
        for gdata in step1_rep.get("games", {}).values():
            for mr in gdata.get("models", {}).values():
                for w, up in mr.get("A5_per_word_uplift", {}).items():
                    if up >= 0.005 and w not in risc_union:
                        risc_union.append(w)

        game1_json_path = out_dir / "game1_ladder_ablations.json"
        if not args.skip_game1:
            game1_rep = run_game1_ladder_ablations(
                repo_root=REPO_ROOT,
                models=game1_models,
                episodes=args.game1_episodes,
                batch_size=args.batch_size,
                backend=args.backend,
                eval_limit=args.eval_limit if args.eval_limit > 0 else None,
                cross_game_risc_vocab=risc_union if risc_union else None,
            )
            game1_json_path.write_text(json.dumps(game1_rep, indent=2, sort_keys=True), encoding="utf-8")
        elif game1_json_path.is_file():
            game1_rep = json.loads(game1_json_path.read_text(encoding="utf-8"))
        else:
            game1_rep = {"models": {}}

        if step1_rep.get("games") and game1_rep.get("models"):
            write_menagerie_results_markdown(Path(args.results_md), step1_rep, game1_rep)
            print(f"[menagerie] Wrote summary report to {args.results_md}", flush=True)
        return 0

    if args.command == "ablate-sel":
        import subprocess as _sp

        cmd_a = [sys.executable, str(REPO_ROOT / "scripts" / "ablate_sel.py"), args.file, "--seed", str(args.seed)]
        if args.energy is not None:
            cmd_a.extend(["--energy", str(args.energy)])
        if args.ladder is not None:
            cmd_a.extend(["--ladder", str(args.ladder)])
        if args.named is not None:
            cmd_a.extend(["--named", str(args.named)])
        if args.diff:
            cmd_a.append("--diff")
        if args.out:
            cmd_a.extend(["-o", str(args.out)])
        return _sp.run(cmd_a).returncode

    from emergent_inference.evaluation import write_phase3_lock
    from emergent_inference.phases import (
        run_depth1_pilot_ladder,
        run_phase2,
        run_phase3,
        run_phase4,
        run_pytorch_throughput_benchmark,
    )

    if args.command == "throughput":
        info = run_pytorch_throughput_benchmark(
            device_str=args.device,
            steps=args.steps,
            batch_size=args.batch_size,
            reward_mode=args.reward_mode,
        )
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0

    if args.command == "pilot":
        budgets = tuple(int(x.strip()) for x in args.budgets.split(",") if x.strip())
        res = run_depth1_pilot_ladder(
            repo_root=REPO_ROOT,
            device_str=args.device,
            budgets=budgets,
            batch_size=args.batch_size,
            kl_coef=args.kl_coef,
            reward_mode=args.reward_mode,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if not res["stalled"] else 1

    if args.command == "phase2":
        depths = tuple(int(x.strip()) for x in args.depths.split(",") if x.strip())
        summary = run_phase2(
            repo_root=REPO_ROOT,
            device_str=args.device,
            episodes=args.episodes,
            sweep_episodes=args.sweep_episodes,
            batch_size=args.batch_size,
            lr_lm=args.lr_lm,
            lr_value=args.lr_value,
            reward_mode=args.reward_mode,
            train_depths=depths,
        )
        return 0 if summary["gate_checks"]["gate_passed"] else 1

    if args.command == "lock":
        depths = tuple(int(x.strip()) for x in args.depths.split(",") if x.strip())
        lock_data = write_phase3_lock(
            lock_path=LOCK_PATH,
            eval_manifest_path=EVAL_DIR / "manifest.json",
            chosen_kl_coef=args.kl_coef,
            total_episodes_per_arm=args.episodes,
            batch_size=args.batch_size,
            lr_lm=args.lr_lm,
            lr_value=args.lr_value,
            reward_mode=args.reward_mode,
            train_depths=depths,
            min_deeper_abs_accuracy=args.min_deeper_abs,
        )
        print(f"Wrote pre-registration lock to {LOCK_PATH}:")
        print(json.dumps(lock_data, indent=2, sort_keys=True))
        return 0

    if args.command == "phase3":
        manifest = run_phase3(
            repo_root=REPO_ROOT,
            lock_path=LOCK_PATH,
            device_str=args.device,
            resume=not args.no_resume,
        )
        return 0 if manifest["all_finished"] else 1

    if args.command == "phase4":
        run_phase4(
            repo_root=REPO_ROOT,
            lock_path=LOCK_PATH,
            device_str=args.device,
            eval_batch_size=args.eval_batch_size,
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
