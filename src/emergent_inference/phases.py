"""End-to-end phase runners for Phase 2 (baselines & KL sweep), Phase 3 (full run), and Phase 4."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from emergent_inference.config import DEFAULT_CONFIG
from emergent_inference.eval_sets import EvalItem, load_eval_set
from emergent_inference.evaluation import (
    GameAndDriftMetrics,
    SoloEvalMetrics,
    evaluate_game_drift_and_shuffle,
    evaluate_solo_set,
    save_drift_plot,
    verify_phase3_lock,
    write_phase3_lock,
    write_results_markdown,
)
from emergent_inference.generator import SplitProblem, TokenCounter, generate_problem
from emergent_inference.model import (
    load_pretrained_lm,
    load_tokenizer,
    release_accelerator_memory,
    resolve_answer_token_ids,
    resolve_device,
)
from emergent_inference.training import RewardMode, TrainConfig, current_git_commit, train_arm


def _build_depth1_diagnostic_problems(
    token_counter: TokenCounter,
    count: int = 200,
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
) -> List[SplitProblem]:
    """Deterministic unseen depth-1 problems (seeds 900_000+) for Phase 2 KL sweep evaluation."""
    probs: List[SplitProblem] = []
    half = count // 2
    yes_pats = ((1, 1), (2, 2))
    no_pats = ((1, 2), (2, 1))
    for i in range(half):
        probs.append(
            generate_problem(
                seed=900_000 + 2 * i,
                depth=1,
                token_counter=token_counter,
                min_premise_tokens=min_premise_tokens,
                force_chain_choices=yes_pats[i % 2],  # type: ignore[arg-type]
            )
        )
        probs.append(
            generate_problem(
                seed=900_000 + 2 * i + 1,
                depth=1,
                token_counter=token_counter,
                min_premise_tokens=min_premise_tokens,
                force_chain_choices=no_pats[i % 2],  # type: ignore[arg-type]
            )
        )
    return probs


def run_phase2(
    repo_root: Path,
    model_id_or_path: str = DEFAULT_CONFIG.base_model_id,
    device_str: str = "auto",
    episodes: int = 1200,
    sweep_episodes: int = 1200,
    batch_size: int = 16,
    eval_batch_size: int = 32,
    lr_lm: float = 3e-5,
    lr_value: float = 1e-3,
    kl_grid: Sequence[float] = (0.01, 0.05, 0.20),
    d1_eval_count: int = 200,
    reward_mode: RewardMode = "shared_binary",
    train_depths: Tuple[int, ...] = (1, 2, 3),
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
) -> Dict[str, Any]:
    """Phase 2: score P, train N and S on seed 0, and sweep G-KL at depth 1 on seed 0."""
    device = resolve_device(device_str)
    eval_dir = repo_root / "data" / "eval"
    out_dir = repo_root / "runs" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(model_id_or_path)
    answer_ids = resolve_answer_token_ids(tokenizer)
    token_counter: TokenCounter = lambda s: len(tokenizer.encode(s, add_special_tokens=False))

    eval_sets: Dict[str, List[EvalItem]] = {
        name: load_eval_set(eval_dir / f"{name}.jsonl")
        for name in ("in_distribution", "deeper", "reworded", "external")
    }
    d1_eval_problems = _build_depth1_diagnostic_problems(
        token_counter=token_counter,
        count=d1_eval_count,
        min_premise_tokens=min_premise_tokens,
    )

    t_phase2_start = time.time()

    # 1. Score Arm P (frozen pretrained baseline)
    print(f"[Phase 2] Loading frozen pretrained model `{model_id_or_path}` on {device} ...")
    ref_lm = load_pretrained_lm(model_id_or_path, device=device)
    ref_lm.eval()
    for p in ref_lm.parameters():
        p.requires_grad_(False)

    p_solo: Dict[str, Any] = {}
    for sname, items in eval_sets.items():
        m = evaluate_solo_set(ref_lm, tokenizer, answer_ids, items, batch_size=eval_batch_size)
        p_solo[sname] = asdict(m)
        print(
            f"  [Arm P] {sname:16s} scratchpad={m.scratchpad_accuracy*100:5.1f}%  "
            f"direct={m.direct_accuracy*100:5.1f}%"
        )
    p_d1_game = evaluate_game_drift_and_shuffle(
        ref_lm, ref_lm, tokenizer, answer_ids, d1_eval_problems, batch_size=eval_batch_size
    )
    print(f"  [Arm P] depth-1 in-game win rate = {p_d1_game.in_game_accuracy*100:5.1f}%")

    # 2. Train Arm N (no communication, seed 0) at depth 1 & full curriculum
    print(f"[Phase 2] Training Arm N (seed 0, {episodes} episodes) ...")
    lm_n = load_pretrained_lm(model_id_or_path, device=device)
    cfg_n = TrainConfig(
        arm="N",
        seed=0,
        total_episodes=episodes,
        batch_size=batch_size,
        depths=train_depths,
        lr_lm=lr_lm,
        lr_value=lr_value,
        reward_mode=reward_mode,
        min_premise_tokens=min_premise_tokens,
    )
    pol_n, sum_n = train_arm(
        cfg_n, lm_n, None, tokenizer, answer_ids, token_counter, output_dir=out_dir / "N_seed0"
    )
    n_id_solo = evaluate_solo_set(
        pol_n.lm, tokenizer, answer_ids, eval_sets["in_distribution"], batch_size=eval_batch_size
    )
    n_d1_game = evaluate_game_drift_and_shuffle(
        pol_n.lm,
        ref_lm,
        tokenizer,
        answer_ids,
        d1_eval_problems,
        batch_size=eval_batch_size,
        blank_messages=True,
    )
    print(
        f"  [Arm N] time={sum_n.wall_time_sec:.1f}s  d1_in_game={n_d1_game.in_game_accuracy*100:5.1f}%  "
        f"in_dist_scratchpad={n_id_solo.scratchpad_accuracy*100:5.1f}%"
    )
    del pol_n, lm_n
    release_accelerator_memory()

    # 3. Train Arm S (supervised direct, seed 0)
    print(f"[Phase 2] Training Arm S (seed 0, {episodes} episodes) ...")
    lm_s = load_pretrained_lm(model_id_or_path, device=device)
    cfg_s = TrainConfig(
        arm="S",
        seed=0,
        total_episodes=episodes,
        batch_size=batch_size,
        depths=train_depths,
        lr_lm=lr_lm,
        lr_value=lr_value,
        reward_mode=reward_mode,
        min_premise_tokens=min_premise_tokens,
    )
    pol_s, sum_s = train_arm(
        cfg_s, lm_s, None, tokenizer, answer_ids, token_counter, output_dir=out_dir / "S_seed0"
    )
    s_id_solo = evaluate_solo_set(
        pol_s.lm, tokenizer, answer_ids, eval_sets["in_distribution"], batch_size=eval_batch_size
    )
    print(
        f"  [Arm S] time={sum_s.wall_time_sec:.1f}s  "
        f"in_dist_direct={s_id_solo.direct_accuracy*100:5.1f}%  "
        f"in_dist_scratchpad={s_id_solo.scratchpad_accuracy*100:5.1f}%"
    )
    del pol_s, lm_s
    release_accelerator_memory()

    # 4. Sweep 3 KL coefficients for G-KL at depth 1 on seed 0
    sweep_results: List[Dict[str, Any]] = []
    for beta in sorted(kl_grid):
        print(f"[Phase 2] Sweeping G-KL (beta={beta}, depth=1, seed=0, {sweep_episodes} episodes) ...")
        lm_g = load_pretrained_lm(model_id_or_path, device=device)
        cfg_g = TrainConfig(
            arm="G-KL",
            seed=0,
            total_episodes=sweep_episodes,
            batch_size=batch_size,
            depths=(1,),
            lr_lm=lr_lm,
            lr_value=lr_value,
            kl_coef=float(beta),
            reward_mode=reward_mode,
            min_premise_tokens=min_premise_tokens,
        )
        pol_g, sum_g = train_arm(
            cfg_g,
            lm_g,
            ref_lm,
            tokenizer,
            answer_ids,
            token_counter,
            output_dir=out_dir / f"G-KL_d1_beta{beta}_seed0",
        )
        g_d1 = evaluate_game_drift_and_shuffle(
            pol_g.lm, ref_lm, tokenizer, answer_ids, d1_eval_problems, batch_size=eval_batch_size
        )
        print(
            f"  [G-KL beta={beta}] time={sum_g.wall_time_sec:.1f}s  "
            f"d1_in_game={g_d1.in_game_accuracy*100:5.1f}%  "
            f"shuffled={g_d1.shuffled_in_game_accuracy*100:5.1f}%  "
            f"ppl_ratio={g_d1.perplexity_ratio:.2f}x  "
            f"parsed={g_d1.parsed_fact_rate*100:5.1f}%"
        )
        sweep_results.append({
            "kl_coef": float(beta),
            "wall_time_sec": sum_g.wall_time_sec,
            "final_train_accuracy": sum_g.final_train_accuracy,
            "d1_in_game_accuracy": g_d1.in_game_accuracy,
            "d1_shuffled_accuracy": g_d1.shuffled_in_game_accuracy,
            "perplexity_ratio": g_d1.perplexity_ratio,
            "parsed_fact_rate": g_d1.parsed_fact_rate,
            "epistemic_entailed_share": g_d1.epistemic_entailed_share,
        })
        del pol_g, lm_g
        release_accelerator_memory()

    del ref_lm
    release_accelerator_memory()

    # Gate checks:
    # 1. N is at 50% within 2.5 binomial SE on d1_eval_problems
    se_n = (0.25 / max(len(d1_eval_problems), 1)) ** 0.5
    n_at_chance = abs(n_d1_game.in_game_accuracy - 0.50) <= 2.5 * se_n
    # 2. S learns in-distribution (direct accuracy >= 60%)
    s_learned = max(s_id_solo.direct_accuracy, s_id_solo.scratchpad_accuracy) >= 0.60
    # 3. Pick largest KL coef that beats N in-game at depth 1 by >= max(5 pts, 2 * SE)
    margin = max(0.05, 2.0 * se_n)
    beating_betas = [
        r["kl_coef"]
        for r in sweep_results
        if r["d1_in_game_accuracy"] >= max(0.50 + margin, n_d1_game.in_game_accuracy + margin)
    ]
    chosen_kl = max(beating_betas) if beating_betas else None
    gate_passed = bool(n_at_chance and s_learned and (chosen_kl is not None))

    # Extrapolate Phase 3 compute budget (5 seeds x 5 trained arms)
    est_game_sec = max((r["wall_time_sec"] for r in sweep_results), default=0.0) * (
        episodes / max(sweep_episodes, 1)
    )
    est_phase3_sec = 5 * (sum_n.wall_time_sec + 2.2 * sum_s.wall_time_sec + 2.0 * est_game_sec)

    summary = {
        "git_commit": current_git_commit(repo_root),
        "model_id_or_path": model_id_or_path,
        "device": str(device),
        "episodes": episodes,
        "sweep_episodes": sweep_episodes,
        "wall_time_sec": time.time() - t_phase2_start,
        "estimated_phase3_sec": est_phase3_sec,
        "estimated_phase3_hours": est_phase3_sec / 3600.0,
        "arm_P_solo": p_solo,
        "arm_P_d1_in_game": p_d1_game.in_game_accuracy,
        "arm_N_d1_in_game": n_d1_game.in_game_accuracy,
        "arm_N_in_dist_solo": asdict(n_id_solo),
        "arm_S_in_dist_solo": asdict(s_id_solo),
        "kl_sweep": sweep_results,
        "chosen_kl_coef": chosen_kl,
        "gate_checks": {
            "N_at_50pct_within_noise": n_at_chance,
            "S_learns_in_distribution": s_learned,
            "G_KL_beats_N_at_depth1": chosen_kl is not None,
            "gate_passed": gate_passed,
        },
    }
    (out_dir / "phase2_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[Phase 2] Summary saved to {out_dir / 'phase2_summary.json'} (gate_passed={gate_passed})")
    return summary


def run_phase3(
    repo_root: Path,
    lock_path: Optional[Path] = None,
    model_id_or_path: Optional[str] = None,
    device_str: str = "auto",
    num_seeds_override: Optional[int] = None,
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
    resume: bool = True,
) -> Dict[str, Any]:
    """Phase 3: verify pre-registration lock and train all 5 trained arms across all seeds."""
    eval_dir = repo_root / "data" / "eval"
    lpath = lock_path or (repo_root / "configs" / "lock.json")
    lock_data = verify_phase3_lock(lpath, eval_dir)

    model_src = model_id_or_path or lock_data["base_model_id"]
    device = resolve_device(device_str)
    out_root = repo_root / "runs" / "phase3"
    out_root.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(model_src)
    answer_ids = resolve_answer_token_ids(tokenizer)
    token_counter: TokenCounter = lambda s: len(tokenizer.encode(s, add_special_tokens=False))

    num_seeds = num_seeds_override if num_seeds_override is not None else int(lock_data["num_seeds"])
    episodes = int(lock_data["total_episodes_per_arm"])
    batch_size = int(lock_data["batch_size"])
    lr_lm = float(lock_data["lr_lm"])
    lr_value = float(lock_data["lr_value"])
    chosen_kl = float(lock_data["chosen_kl_coef"])
    depths = tuple(int(d) for d in lock_data["train_depths"])
    reward_mode: RewardMode = lock_data.get("reward_mode", "shared_binary")

    trained_arms: Tuple[str, ...] = ("N", "S", "S-trace", "G-KL", "G-free")
    ref_lm = load_pretrained_lm(model_src, device=device)
    ref_lm.eval()
    for p in ref_lm.parameters():
        p.requires_grad_(False)

    t0 = time.time()
    completed_runs: List[Dict[str, Any]] = []

    for arm in trained_arms:
        for seed in range(num_seeds):
            run_dir = out_root / f"{arm}_seed{seed}"
            summary_file = run_dir / "train_summary.json"
            if resume and summary_file.exists() and (run_dir / "model").exists():
                prev = json.loads(summary_file.read_text(encoding="utf-8"))
                print(f"[Phase 3] Skipping completed run {arm} seed={seed}")
                completed_runs.append(prev)
                continue

            print(f"[Phase 3] Training {arm} seed={seed}/{num_seeds-1} ({episodes} episodes) ...")
            lm = load_pretrained_lm(model_src, device=device)
            cfg = TrainConfig(
                arm=arm,  # type: ignore[arg-type]
                seed=seed,
                total_episodes=episodes,
                batch_size=batch_size,
                depths=depths,
                lr_lm=lr_lm,
                lr_value=lr_value,
                kl_coef=chosen_kl if arm == "G-KL" else 0.0,
                reward_mode=reward_mode,
                min_premise_tokens=min_premise_tokens,
            )
            need_ref = ref_lm if arm in ("G-KL", "G-free") else None
            pol, run_sum = train_arm(
                cfg, lm, need_ref, tokenizer, answer_ids, token_counter, output_dir=run_dir
            )
            print(
                f"  -> finished {arm} seed={seed} in {run_sum.wall_time_sec:.1f}s "
                f"(tail train acc={run_sum.final_train_accuracy*100:.1f}%)"
            )
            completed_runs.append(asdict(run_sum))
            del pol, lm
            release_accelerator_memory()

    del ref_lm
    release_accelerator_memory()

    total_train_sec = sum(float(r["wall_time_sec"]) for r in completed_runs)
    p3_manifest = {
        "git_commit": current_git_commit(repo_root),
        "wall_time_invocation_sec": time.time() - t0,
        "cumulative_train_wall_time_sec": total_train_sec,
        "num_runs_expected": len(trained_arms) * num_seeds,
        "num_runs_completed": len(completed_runs),
        "all_finished": len(completed_runs) == len(trained_arms) * num_seeds,
    }
    (out_root / "phase3_manifest.json").write_text(
        json.dumps(p3_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return p3_manifest


def run_phase4(
    repo_root: Path,
    lock_path: Optional[Path] = None,
    base_model_id_or_path: Optional[str] = None,
    device_str: str = "auto",
    eval_batch_size: int = 32,
    num_seeds_override: Optional[int] = None,
    lock_commit_override: Optional[str] = None,
    deviations: Sequence[str] = (),
) -> Dict[str, Any]:
    """Phase 4: evaluate all 6 arms on the 4 locked sets, run drift/shuffle checks, write RESULTS.md."""
    eval_dir = repo_root / "data" / "eval"
    lpath = lock_path or (repo_root / "configs" / "lock.json")
    lock_data = verify_phase3_lock(lpath, eval_dir)

    model_src = base_model_id_or_path or lock_data["base_model_id"]
    device = resolve_device(device_str)
    p3_root = repo_root / "runs" / "phase3"
    p4_root = repo_root / "runs" / "phase4"
    p4_root.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(model_src)
    answer_ids = resolve_answer_token_ids(tokenizer)

    set_names = ("in_distribution", "deeper", "reworded", "external")
    eval_sets = {s: load_eval_set(eval_dir / f"{s}.jsonl") for s in set_names}
    id_split_problems = [
        it.split_problem for it in eval_sets["in_distribution"] if it.split_problem is not None
    ]

    num_seeds = num_seeds_override if num_seeds_override is not None else int(lock_data["num_seeds"])

    ref_lm = load_pretrained_lm(model_src, device=device)
    ref_lm.eval()

    solo_results: Dict[str, Dict[str, List[SoloEvalMetrics]]] = {
        arm: {s: [] for s in set_names} for arm in DEFAULT_CONFIG.arms
    }
    game_results: Dict[str, List[GameAndDriftMetrics]] = {"N": [], "G-KL": [], "G-free": []}
    histories_by_arm: Dict[str, List[List[Dict[str, Any]]]] = {"G-KL": [], "G-free": []}

    t_eval_start = time.time()

    # Evaluate Arm P once (deterministic greedy decoding)
    print("[Phase 4] Evaluating Arm P across 4 locked sets ...")
    for sname in set_names:
        m = evaluate_solo_set(ref_lm, tokenizer, answer_ids, eval_sets[sname], batch_size=eval_batch_size)
        solo_results["P"][sname].append(m)

    # Evaluate trained arms across all seeds
    total_train_sec = 0.0
    for arm in ("N", "S", "S-trace", "G-KL", "G-free"):
        for seed in range(num_seeds):
            run_dir = p3_root / f"{arm}_seed{seed}"
            sum_data = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
            total_train_sec += float(sum_data["wall_time_sec"])
            if arm in histories_by_arm:
                histories_by_arm[arm].append(sum_data.get("history", []))

            print(f"[Phase 4] Evaluating {arm} seed={seed} ...")
            lm = load_pretrained_lm(str(run_dir / "model"), device=device)
            lm.eval()
            for sname in set_names:
                m = evaluate_solo_set(
                    lm, tokenizer, answer_ids, eval_sets[sname], batch_size=eval_batch_size
                )
                solo_results[arm][sname].append(m)

            if arm in ("N", "G-KL", "G-free"):
                gm = evaluate_game_drift_and_shuffle(
                    lm=lm,
                    ref_lm=ref_lm,
                    tokenizer=tokenizer,
                    answer_ids=answer_ids,
                    problems=id_split_problems,
                    batch_size=eval_batch_size,
                    blank_messages=(arm == "N"),
                )
                game_results[arm].append(gm)

            del lm
            release_accelerator_memory()

    del ref_lm
    release_accelerator_memory()

    total_compute_sec = total_train_sec + (time.time() - t_eval_start)
    lock_commit = lock_commit_override or lock_data.get("lock_commit") or current_git_commit(repo_root)

    drift_png = repo_root / "docs" / "figures" / "drift.png"
    save_drift_plot(histories_by_arm=histories_by_arm, out_png=drift_png)

    results_md = repo_root / "docs" / "RESULTS.md"
    verdict_summary = write_results_markdown(
        out_md=results_md,
        lock_commit=lock_commit,
        lock_data=lock_data,
        total_compute_seconds=total_compute_sec,
        solo_results=solo_results,
        game_results=game_results,
        deviations=deviations,
    )

    raw_payload = {
        "lock_commit": lock_commit,
        "total_compute_seconds": total_compute_sec,
        "verdict_summary": verdict_summary,
        "solo_results": {
            arm: {s: [asdict(x) for x in lst] for s, lst in sdict.items()}
            for arm, sdict in solo_results.items()
        },
        "game_results": {
            arm: [asdict(g) for g in glist] for arm, glist in game_results.items()
        },
    }
    (p4_root / "eval_results.json").write_text(
        json.dumps(raw_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[Phase 4] Wrote {results_md} and {drift_png}")
    return raw_payload


def run_pytorch_throughput_benchmark(
    model_id_or_path: str = DEFAULT_CONFIG.base_model_id,
    device_str: str = "auto",
    steps: int = 100,
    batch_size: int = 16,
    reward_mode: RewardMode = "shared_binary",
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
) -> Dict[str, Any]:
    """Time `steps` game-RL updates (4 rollouts + policy & frozen-ref passes) on target device."""
    device = resolve_device(device_str)
    tokenizer = load_tokenizer(model_id_or_path)
    answer_ids = resolve_answer_token_ids(tokenizer)
    token_counter: TokenCounter = lambda s: len(tokenizer.encode(s, add_special_tokens=False))

    lm = load_pretrained_lm(model_id_or_path, device=device)
    ref_lm = load_pretrained_lm(model_id_or_path, device=device)
    cfg = TrainConfig(
        arm="G-KL",
        seed=0,
        total_episodes=steps * batch_size,
        batch_size=batch_size,
        depths=(1,),
        kl_coef=0.05,
        reward_mode=reward_mode,
        min_premise_tokens=min_premise_tokens,
        log_every_steps=max(1, steps),
    )
    pol, summary = train_arm(cfg, lm, ref_lm, tokenizer, answer_ids, token_counter, output_dir=None)
    del pol, lm, ref_lm
    release_accelerator_memory()

    sec_per_step = summary.wall_time_sec / max(steps, 1)
    # Full Phase 3 has 5 seeds x (2 game arms G-KL/G-free + 3 fast single-pass arms N/S/S-trace ~0.25x game step)
    eff_game_equiv_runs = 5 * (2.0 + 3.0 * 0.25)
    return {
        "stream": "pytorch",
        "model_id_or_path": model_id_or_path,
        "device": str(device),
        "reward_mode": reward_mode,
        "steps_timed": steps,
        "batch_size": batch_size,
        "wall_time_sec": summary.wall_time_sec,
        "ms_per_step": sec_per_step * 1000.0,
        "projected_phase3_hours_by_budget": {
            str(ep): round((ep / batch_size) * sec_per_step * eff_game_equiv_runs / 3600.0, 2)
            for ep in (1200, 12000, 120000)
        },
    }


def run_depth1_pilot_ladder(
    repo_root: Path,
    model_id_or_path: str = DEFAULT_CONFIG.base_model_id,
    device_str: str = "auto",
    budgets: Sequence[int] = (1200, 12000, 120000),
    batch_size: int = 16,
    eval_batch_size: int = 32,
    kl_coef: float = 0.05,
    reward_mode: RewardMode = "shared_binary",
    target_margin_over_n: float = 0.10,
    d1_eval_count: int = 200,
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
) -> Dict[str, Any]:
    """Run depth-1 seed-0 budget ladder (`1,200 -> 12,000 -> 120,000`) until G-KL beats N by +10 pts."""
    device = resolve_device(device_str)
    out_dir = repo_root / "runs" / "pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(model_id_or_path)
    answer_ids = resolve_answer_token_ids(tokenizer)
    token_counter: TokenCounter = lambda s: len(tokenizer.encode(s, add_special_tokens=False))
    d1_eval = _build_depth1_diagnostic_problems(token_counter, count=d1_eval_count, min_premise_tokens=min_premise_tokens)

    ref_lm = load_pretrained_lm(model_id_or_path, device=device)
    ref_lm.eval()

    # Baseline N at first budget
    lm_n = load_pretrained_lm(model_id_or_path, device=device)
    pol_n, _ = train_arm(
        TrainConfig(
            arm="N",
            seed=0,
            total_episodes=budgets[0],
            batch_size=batch_size,
            depths=(1,),
            reward_mode=reward_mode,
            min_premise_tokens=min_premise_tokens,
        ),
        lm_n,
        None,
        tokenizer,
        answer_ids,
        token_counter,
    )
    n_metrics = evaluate_game_drift_and_shuffle(
        pol_n.lm, ref_lm, tokenizer, answer_ids, d1_eval, batch_size=eval_batch_size, blank_messages=True
    )
    n_acc = n_metrics.in_game_accuracy
    del pol_n, lm_n
    release_accelerator_memory()

    rungs: List[Dict[str, Any]] = []
    chosen_budget: Optional[int] = None

    for budget in budgets:
        print(f"[Pilot] Running G-KL depth=1 seed=0 budget={budget} ({reward_mode}) ...")
        lm_g = load_pretrained_lm(model_id_or_path, device=device)
        pol_g, sum_g = train_arm(
            TrainConfig(
                arm="G-KL",
                seed=0,
                total_episodes=int(budget),
                batch_size=batch_size,
                depths=(1,),
                kl_coef=kl_coef,
                reward_mode=reward_mode,
                min_premise_tokens=min_premise_tokens,
            ),
            lm_g,
            ref_lm,
            tokenizer,
            answer_ids,
            token_counter,
            output_dir=out_dir / f"G-KL_d1_ep{budget}",
        )
        gm = evaluate_game_drift_and_shuffle(
            pol_g.lm, ref_lm, tokenizer, answer_ids, d1_eval, batch_size=eval_batch_size
        )
        gain = gm.in_game_accuracy - n_acc
        rungs.append({
            "episodes": int(budget),
            "wall_time_sec": sum_g.wall_time_sec,
            "in_game_accuracy": gm.in_game_accuracy,
            "shuffled_accuracy": gm.shuffled_in_game_accuracy,
            "gain_over_N": gain,
            "perplexity_ratio": gm.perplexity_ratio,
            "parsed_fact_rate": gm.parsed_fact_rate,
        })
        del pol_g, lm_g
        release_accelerator_memory()
        print(
            f"  -> budget={budget} in_game={gm.in_game_accuracy*100:.1f}% vs N={n_acc*100:.1f}% "
            f"(gain={gain*100:+.1f} pts)"
        )
        if gain >= target_margin_over_n:
            chosen_budget = int(budget)
            break

    del ref_lm
    release_accelerator_memory()

    result = {
        "reward_mode": reward_mode,
        "kl_coef": kl_coef,
        "arm_N_d1_accuracy": n_acc,
        "target_margin_over_N": target_margin_over_n,
        "chosen_budget": chosen_budget,
        "stalled": chosen_budget is None,
        "rungs": rungs,
    }
    (out_dir / "pilot_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
