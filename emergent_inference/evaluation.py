"""Solo transfer evaluation, drift/entailment/shuffle checks, Phase 3 lock, and RESULTS writer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from emergent_inference.config import DEFAULT_CONFIG
from emergent_inference.eval_sets import EvalItem, sha256_file
from emergent_inference.generator import SplitProblem
from emergent_inference.model import (
    AnswerTokenIds,
    generate_scratchpad_batch,
    predict_constrained_yes_no_batch,
)
from emergent_inference.parser import evaluate_dialogue_messages
from emergent_inference.prompts import (
    GeneratedMessage,
    build_game_answer_prompt_ids,
    build_tokenized_agent_trajectory,
    format_blanked_game_answer_prompt,
    format_solo_direct_prompt,
    format_solo_scratchpad_prompt,
    format_solo_scratchpad_with_notes_for_answer,
)
from emergent_inference.shortcuts import score_truncated_lookback
from emergent_inference.training import rollout_game_episodes


@dataclass(frozen=True)
class SoloEvalMetrics:
    set_name: str
    num_items: int
    scratchpad_accuracy: float
    direct_accuracy: float
    scratchpad_by_depth: Dict[str, float]
    direct_by_depth: Dict[str, float]
    # Diagnostic breakdowns requested by v2 dev note:
    scratchpad_yes_by_depth: Dict[str, float] = field(default_factory=dict)
    scratchpad_no_by_break_slot: Dict[str, float] = field(default_factory=dict)
    lookback_reference_by_steps: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GameAndDriftMetrics:
    num_episodes: int
    in_game_accuracy: float
    shuffled_in_game_accuracy: float
    agent_a_accuracy: float
    agent_b_accuracy: float
    msg_perplexity: float
    premise_perplexity: float
    perplexity_ratio: float
    parsed_fact_rate: float
    own_entailed_share: float
    epistemic_entailed_share: float
    reencode_violation_rate: float
    sample_dialogues: List[Dict[str, Any]]


def mean_and_ci95(values: Sequence[float]) -> Tuple[float, float, float]:
    """Return `(mean, half_width_95, std)` using Student's t distribution across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if n == 1:
        return mean, 0.0, 0.0
    sd = float(np.std(arr, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * sd / math.sqrt(n)
    return mean, half, sd


@torch.no_grad()
def evaluate_solo_set(
    lm: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    answer_ids: AnswerTokenIds,
    items: Sequence[EvalItem],
    batch_size: int = 32,
    scratchpad_token_cap: int = DEFAULT_CONFIG.scratchpad_token_cap,
) -> SoloEvalMetrics:
    """Evaluate `lm` solo in Scratchpad and Direct formats, recording yes-by-depth & no-by-break-slot."""
    lm.eval()
    sp_correct = 0
    dir_correct = 0
    sp_depth_hits: Dict[str, List[int]] = {}
    dir_depth_hits: Dict[str, List[int]] = {}
    yes_depth_hits: Dict[str, List[int]] = {}
    no_slot_hits: Dict[str, List[int]] = {}

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]

        sp_prompts = [
            format_solo_scratchpad_prompt(it.all_premises_text, it.query_text) for it in batch
        ]
        notes = generate_scratchpad_batch(
            lm=lm,
            tokenizer=tokenizer,
            prompts=sp_prompts,
            answer_ids=answer_ids,
            max_new_tokens=scratchpad_token_cap,
            do_sample=False,
        )
        sp_ans_prompts = [
            format_solo_scratchpad_with_notes_for_answer(
                it.all_premises_text, it.query_text, note
            )
            for it, note in zip(batch, notes)
        ]
        sp_preds, _ = predict_constrained_yes_no_batch(
            lm=lm, tokenizer=tokenizer, answer_prompts=sp_ans_prompts, answer_ids=answer_ids
        )

        dir_prompts = [
            format_solo_direct_prompt(it.all_premises_text, it.query_text) for it in batch
        ]
        dir_preds, _ = predict_constrained_yes_no_batch(
            lm=lm, tokenizer=tokenizer, answer_prompts=dir_prompts, answer_ids=answer_ids
        )

        for it, sp_p, dir_p in zip(batch, sp_preds, dir_preds):
            d_key = str(it.depth)
            hit_sp = int(sp_p == it.label)
            hit_dir = int(dir_p == it.label)
            sp_correct += hit_sp
            dir_correct += hit_dir
            sp_depth_hits.setdefault(d_key, []).append(hit_sp)
            dir_depth_hits.setdefault(d_key, []).append(hit_dir)

            if it.label == "yes":
                yes_depth_hits.setdefault(d_key, []).append(hit_sp)
            elif it.split_problem is not None:
                slot_key = f"d{it.depth}_slot{it.split_problem.break_slot_first}"
                no_slot_hits.setdefault(slot_key, []).append(hit_sp)

    # Compute exact truncated lookback reference curve when structured SplitProblems are present
    split_probs = [it.split_problem for it in items if it.split_problem is not None]
    lookback_refs: Dict[str, float] = {}
    if split_probs:
        max_d = max(p.depth for p in split_probs)
        for s in range(0, max_d + 1):
            lookback_refs[str(s)] = score_truncated_lookback(split_probs, steps=s)

    n = max(len(items), 1)
    set_name = items[0].set_name if items else "empty"
    return SoloEvalMetrics(
        set_name=set_name,
        num_items=len(items),
        scratchpad_accuracy=sp_correct / n,
        direct_accuracy=dir_correct / n,
        scratchpad_by_depth={k: sum(v) / len(v) for k, v in sorted(sp_depth_hits.items())},
        direct_by_depth={k: sum(v) / len(v) for k, v in sorted(dir_depth_hits.items())},
        scratchpad_yes_by_depth={k: sum(v) / len(v) for k, v in sorted(yes_depth_hits.items())},
        scratchpad_no_by_break_slot={k: sum(v) / len(v) for k, v in sorted(no_slot_hits.items())},
        lookback_reference_by_steps=lookback_refs,
    )


def _seeded_derangement(n: int, seed: int = 12345) -> List[int]:
    """Return a permutation `perm` of `0..n-1` with `perm[i] != i` for all `i` (for n >= 2)."""
    if n < 2:
        return list(range(n))
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    perm = [0] * n
    for idx in range(n):
        perm[order[idx]] = order[(idx + 1) % n]
    return perm


@torch.no_grad()
def evaluate_game_drift_and_shuffle(
    lm: PreTrainedModel,
    ref_lm: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    answer_ids: AnswerTokenIds,
    problems: Sequence[SplitProblem],
    batch_size: int = 32,
    message_token_cap: int = DEFAULT_CONFIG.message_token_cap,
    blank_messages: bool = False,
    sample_dialogue_seed: int = 20261223,
    num_sample_dialogues: int = 10,
) -> GameAndDriftMetrics:
    """Evaluate in-game accuracy, frozen-model message/premise PPL, entailment, and message shuffle."""
    lm.eval()
    ref_lm.eval()
    device = next(lm.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else answer_ids.eos_id

    all_episodes_turns: List[List[GeneratedMessage]] = []
    pred_a_all: List[str] = []
    pred_b_all: List[str] = []

    msg_nll_sum = 0.0
    msg_tok_count = 0
    prem_nll_sum = 0.0
    prem_tok_count = 0

    tot_msgs = 0
    parsed_msgs = 0
    own_entailed = 0
    epi_entailed = 0
    reencode_violations = 0

    blank_tok_ids = tuple(tokenizer.encode(" [blank]", add_special_tokens=False))

    for start in range(0, len(problems), batch_size):
        batch = problems[start : start + batch_size]

        if blank_messages:
            a_ans_prompts = [
                format_blanked_game_answer_prompt("A", p.agent_a.text, p.query_text) for p in batch
            ]
            b_ans_prompts = [
                format_blanked_game_answer_prompt("B", p.agent_b.text, p.query_text) for p in batch
            ]
            pa, _ = predict_constrained_yes_no_batch(lm, tokenizer, a_ans_prompts, answer_ids)
            pb, _ = predict_constrained_yes_no_batch(lm, tokenizer, b_ans_prompts, answer_ids)
            pred_a_all.extend(pa)
            pred_b_all.extend(pb)
            for _ in batch:
                all_episodes_turns.append([
                    GeneratedMessage("A", blank_tok_ids, " [blank]", "[blank]", True),
                    GeneratedMessage("B", blank_tok_ids, " [blank]", "[blank]", True),
                    GeneratedMessage("A", blank_tok_ids, " [blank]", "[blank]", True),
                    GeneratedMessage("B", blank_tok_ids, " [blank]", "[blank]", True),
                ])
            continue

        ep_turns = rollout_game_episodes(
            lm=lm,
            tokenizer=tokenizer,
            answer_ids=answer_ids,
            batch=batch,
            message_token_cap=message_token_cap,
            do_sample=False,
        )
        all_episodes_turns.extend(ep_turns)

        a_ans_ids = [
            build_game_answer_prompt_ids(tokenizer, "A", p.agent_a.text, p.query_text, ep_turns[i])
            for i, p in enumerate(batch)
        ]
        b_ans_ids = [
            build_game_answer_prompt_ids(tokenizer, "B", p.agent_b.text, p.query_text, ep_turns[i])
            for i, p in enumerate(batch)
        ]
        pa, _ = predict_constrained_yes_no_batch(lm, tokenizer, a_ans_ids, answer_ids)
        pb, _ = predict_constrained_yes_no_batch(lm, tokenizer, b_ans_ids, answer_ids)
        pred_a_all.extend(pa)
        pred_b_all.extend(pb)

        trajs = []
        for i, p in enumerate(batch):
            reencode_violations += sum(1 for m in ep_turns[i] if not m.reencode_matches)
            transcript = [(m.sender, m.clean_text) for m in ep_turns[i]]
            rep = evaluate_dialogue_messages(
                transcript, p.agent_a.facts, p.agent_a.rules, p.agent_b.facts, p.agent_b.rules
            )
            tot_msgs += rep.total_messages
            parsed_msgs += rep.parsed_fact_messages
            own_entailed += rep.entailed_by_own_premises
            epi_entailed += rep.entailed_by_epistemic_state

            trajs.append(
                build_tokenized_agent_trajectory(
                    tokenizer, "A", p.agent_a.text, p.query_text, ep_turns[i]
                )
            )
            trajs.append(
                build_tokenized_agent_trajectory(
                    tokenizer, "B", p.agent_b.text, p.query_text, ep_turns[i]
                )
            )

        ppl_microbatch = 8
        for mb_start in range(0, len(trajs), ppl_microbatch):
            sub_trajs = trajs[mb_start : mb_start + ppl_microbatch]
            max_len = max(len(tr.input_ids) for tr in sub_trajs)
            nv = len(sub_trajs)
            inp = torch.full((nv, max_len), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((nv, max_len), dtype=torch.long, device=device)
            m_mask = torch.zeros((nv, max_len), dtype=torch.bool, device=device)
            p_mask = torch.zeros((nv, max_len), dtype=torch.bool, device=device)
            for j, tr in enumerate(sub_trajs):
                L = len(tr.input_ids)
                inp[j, :L] = torch.tensor(tr.input_ids, dtype=torch.long, device=device)
                att[j, :L] = 1
                m_mask[j, :L] = torch.tensor(tr.emitted_msg_token_mask, dtype=torch.bool, device=device)
                p_mask[j, :L] = torch.tensor(tr.premise_token_mask, dtype=torch.bool, device=device)

            ref_logits = ref_lm(input_ids=inp, attention_mask=att, use_cache=False).logits[:, :-1, :]
            targets = inp[:, 1:]
            sm = m_mask[:, 1:]
            sp = p_mask[:, 1:]

            if sm.any():
                m_nll = F.cross_entropy(ref_logits[sm], targets[sm], reduction="sum")
                msg_nll_sum += float(m_nll.item())
                msg_tok_count += int(sm.sum().item())
            if sp.any():
                p_nll = F.cross_entropy(ref_logits[sp], targets[sp], reduction="sum")
                prem_nll_sum += float(p_nll.item())
                prem_tok_count += int(sp.sum().item())

    n_eps = max(len(problems), 1)
    wins = sum(
        1
        for p, pa, pb in zip(problems, pred_a_all, pred_b_all)
        if pa == p.label and pb == p.label
    )
    a_hits = sum(1 for p, pa in zip(problems, pred_a_all) if pa == p.label)
    b_hits = sum(1 for p, pb in zip(problems, pred_b_all) if pb == p.label)

    # Message-shuffle check splicing the swapped episodes' exact canonical message token IDs
    derangement = _seeded_derangement(len(problems), seed=sample_dialogue_seed)
    shuf_wins = 0
    for start in range(0, len(problems), batch_size):
        end = min(len(problems), start + batch_size)
        a_shuf_ids = []
        b_shuf_ids = []
        for idx in range(start, end):
            p = problems[idx]
            swapped_msgs = all_episodes_turns[derangement[idx]]
            a_shuf_ids.append(
                build_game_answer_prompt_ids(tokenizer, "A", p.agent_a.text, p.query_text, swapped_msgs)
            )
            b_shuf_ids.append(
                build_game_answer_prompt_ids(tokenizer, "B", p.agent_b.text, p.query_text, swapped_msgs)
            )
        spa, _ = predict_constrained_yes_no_batch(lm, tokenizer, a_shuf_ids, answer_ids)
        spb, _ = predict_constrained_yes_no_batch(lm, tokenizer, b_shuf_ids, answer_ids)
        for idx, pa_s, pb_s in zip(range(start, end), spa, spb):
            if pa_s == problems[idx].label and pb_s == problems[idx].label:
                shuf_wins += 1

    msg_ppl = math.exp(min(20.0, msg_nll_sum / max(msg_tok_count, 1))) if msg_tok_count else 1.0
    prem_ppl = math.exp(min(20.0, prem_nll_sum / max(prem_tok_count, 1))) if prem_tok_count else 1.0

    rng = random.Random(sample_dialogue_seed)
    indices = list(range(len(problems)))
    rng.shuffle(indices)
    chosen = sorted(indices[: min(num_sample_dialogues, len(problems))])
    samples: List[Dict[str, Any]] = []
    for idx in chosen:
        p = problems[idx]
        samples.append({
            "problem_id": p.problem_id,
            "depth": p.depth,
            "label": p.label,
            "query_text": p.query_text,
            "first_holder": p.first_holder,
            "intermediate_fact": f"{p.intermediate_fact.entity} is {p.intermediate_fact.attr}.",
            "agent_a_premises": p.agent_a.text,
            "agent_b_premises": p.agent_b.text,
            "messages": [
                {"sender": m.sender, "text": m.clean_text} for m in all_episodes_turns[idx]
            ],
            "agent_a_answer": pred_a_all[idx],
            "agent_b_answer": pred_b_all[idx],
            "both_correct": (pred_a_all[idx] == p.label and pred_b_all[idx] == p.label),
        })

    return GameAndDriftMetrics(
        num_episodes=len(problems),
        in_game_accuracy=wins / n_eps,
        shuffled_in_game_accuracy=shuf_wins / n_eps,
        agent_a_accuracy=a_hits / n_eps,
        agent_b_accuracy=b_hits / n_eps,
        msg_perplexity=msg_ppl,
        premise_perplexity=prem_ppl,
        perplexity_ratio=msg_ppl / max(prem_ppl, 1e-6),
        parsed_fact_rate=parsed_msgs / max(tot_msgs, 1),
        own_entailed_share=own_entailed / max(parsed_msgs, 1) if parsed_msgs else 0.0,
        epistemic_entailed_share=epi_entailed / max(parsed_msgs, 1) if parsed_msgs else 0.0,
        reencode_violation_rate=reencode_violations / max(tot_msgs, 1),
        sample_dialogues=samples,
    )


def write_phase3_lock(
    lock_path: Path,
    eval_manifest_path: Path,
    chosen_kl_coef: float,
    total_episodes_per_arm: int,
    batch_size: int,
    lr_lm: float,
    lr_value: float,
    reward_mode: str = "shared_binary",
    train_depths: Sequence[int] = DEFAULT_CONFIG.train_depths,
    min_deeper_abs_accuracy: Optional[float] = None,
    expected_vs_s: str = "reported_with_ci",
    expected_vs_strace: str = "reported_with_ci",
) -> Dict[str, Any]:
    manifest = json.loads(eval_manifest_path.read_text(encoding="utf-8"))
    cfg = DEFAULT_CONFIG
    lock_data: Dict[str, Any] = {
        "base_model_id": cfg.base_model_id,
        "arms": list(cfg.arms),
        "num_seeds": cfg.num_seeds,
        "train_depths": [int(d) for d in train_depths],
        "deeper_eval_depths": list(cfg.deeper_eval_depths),
        "chosen_kl_coef": chosen_kl_coef,
        "total_episodes_per_arm": total_episodes_per_arm,
        "batch_size": batch_size,
        "lr_lm": lr_lm,
        "lr_value": lr_value,
        "reward_mode": reward_mode,
        "protocol": {
            "rounds": cfg.rounds,
            "message_token_cap": cfg.message_token_cap,
            "min_agent_premise_tokens": cfg.min_agent_premise_tokens,
            "scratchpad_token_cap": cfg.scratchpad_token_cap,
        },
        "success_criteria": {
            "min_deeper_gain_points": cfg.min_deeper_gain_points,
            "min_deeper_abs_accuracy": min_deeper_abs_accuracy,
            "max_perplexity_ratio": cfg.max_perplexity_ratio,
            "min_entailed_message_share": cfg.min_entailed_message_share,
            "expected_gkl_vs_S": expected_vs_s,
            "expected_gkl_vs_S_trace": expected_vs_strace,
        },
        "eval_set_sha256": {
            name: meta["sha256"] for name, meta in sorted(manifest["sets"].items())
        },
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lock_data


def verify_phase3_lock(lock_path: Path, eval_dir: Path) -> Dict[str, Any]:
    if not lock_path.exists():
        raise FileNotFoundError(f"Lock file missing at {lock_path}.")
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    for set_name, expected_hash in lock_data["eval_set_sha256"].items():
        fpath = eval_dir / f"{set_name}.jsonl"
        actual_hash = sha256_file(fpath)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Locked evaluation set {set_name} hash mismatch! "
                f"Expected {expected_hash}, got {actual_hash}."
            )
    return lock_data


def save_drift_plot(
    histories_by_arm: Dict[str, List[List[Dict[str, Any]]]],
    out_png: Path,
    max_ppl_ratio: float = DEFAULT_CONFIG.max_perplexity_ratio,
    min_entailed_share: float = DEFAULT_CONFIG.min_entailed_message_share,
) -> None:
    """Plot checkpoint evolution of PPL ratio, parsed-fact rate, and solver entailment for G-KL vs G-free."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharex=True)
    specs = [
        ("perplexity_ratio", "Message / Premise Perplexity Ratio", max_ppl_ratio, "Max threshold (1.5x)"),
        ("parsed_fact_rate", "Well-Formed Fact Parse Rate", None, None),
        ("epistemic_entailed_share", "Solver-Entailed Share (of Parsed)", min_entailed_share, "Min threshold (80%)"),
    ]
    colors = {"G-KL": "#1f77b4", "G-free": "#d62728"}

    for ax, (metric_key, title, thresh, thresh_label) in zip(axes, specs):
        for arm in ("G-KL", "G-free"):
            seed_hists = histories_by_arm.get(arm, [])
            if not seed_hists:
                continue
            xs = [pt["episodes_seen"] for pt in seed_hists[0] if pt.get(metric_key) is not None]
            if not xs:
                continue
            mat = []
            for sh in seed_hists:
                vals = [pt[metric_key] for pt in sh if pt.get(metric_key) is not None]
                if len(vals) == len(xs):
                    mat.append(vals)
            if not mat:
                continue
            arr = np.asarray(mat, dtype=np.float64)
            mean = arr.mean(axis=0)
            sd = arr.std(axis=0) if len(arr) > 1 else np.zeros_like(mean)
            ax.plot(xs, mean, label=arm, color=colors[arm], linewidth=2.0)
            if len(arr) > 1:
                ax.fill_between(xs, mean - sd, mean + sd, color=colors[arm], alpha=0.18)

        if thresh is not None:
            ax.axhline(thresh, linestyle="--", color="#444444", linewidth=1.1, label=thresh_label)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Training Problems Seen")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.suptitle("Communication Drift & Legibility Across Training Checkpoints (GPT-2 124M)", fontsize=12)
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=160)
    plt.close(fig)


def _fmt_pct_ci(values: Sequence[float]) -> str:
    m, ci, _ = mean_and_ci95([v * 100.0 for v in values])
    if len(values) <= 1:
        return f"{m:.1f}%"
    return f"{m:.1f}% +/- {ci:.1f}"


def write_results_markdown(
    out_md: Path,
    lock_commit: str,
    lock_data: Dict[str, Any],
    total_compute_seconds: float,
    solo_results: Dict[str, Dict[str, List[SoloEvalMetrics]]],
    game_results: Dict[str, List[GameAndDriftMetrics]],
    deviations: Sequence[str] = (),
) -> Dict[str, Any]:
    """Generate `docs/RESULTS.md` summarizing transfer scores, lookback bars, drift, and 10 dialogues."""
    sets_order = ("in_distribution", "deeper", "reworded", "external")
    arms_order = ("P", "N", "S", "S-trace", "G-KL", "G-free")

    p_deeper_sp = solo_results["P"]["deeper"][0].scratchpad_accuracy * 100.0
    gkl_deeper_sp_seeds = [m.scratchpad_accuracy * 100.0 for m in solo_results["G-KL"]["deeper"]]
    deeper_diffs = [g - p_deeper_sp for g in gkl_deeper_sp_seeds]
    diff_mean, diff_ci, _ = mean_and_ci95(deeper_diffs)
    diff_low, diff_high = diff_mean - diff_ci, diff_mean + diff_ci

    s_deeper_sp_seeds = [m.scratchpad_accuracy * 100.0 for m in solo_results["S"]["deeper"]]
    strace_deeper_sp_seeds = [m.scratchpad_accuracy * 100.0 for m in solo_results["S-trace"]["deeper"]]
    gkl_vs_s = [g - s for g, s in zip(gkl_deeper_sp_seeds, s_deeper_sp_seeds)]
    gkl_vs_strace = [g - st for g, st in zip(gkl_deeper_sp_seeds, strace_deeper_sp_seeds)]
    vs_s_mean, vs_s_ci, _ = mean_and_ci95(gkl_vs_s)
    vs_st_mean, vs_st_ci, _ = mean_and_ci95(gkl_vs_strace)

    gkl_game = game_results["G-KL"]
    ppl_ratios = [m.perplexity_ratio for m in gkl_game]
    ent_epi = [m.epistemic_entailed_share for m in gkl_game]
    ent_own = [m.own_entailed_share for m in gkl_game]

    ppl_mean, ppl_ci, _ = mean_and_ci95(ppl_ratios)
    ent_mean, ent_ci, _ = mean_and_ci95([x * 100.0 for x in ent_epi])
    own_mean, _own_ci, _ = mean_and_ci95([x * 100.0 for x in ent_own])

    crit = lock_data["success_criteria"]
    c1_pass = (diff_mean >= crit["min_deeper_gain_points"]) and (diff_low > 0.0)
    c2_pass = ppl_mean <= crit["max_perplexity_ratio"]
    c3_pass = (ent_mean / 100.0) >= crit["min_entailed_message_share"]
    overall_positive = c1_pass and c2_pass and c3_pass

    hours = total_compute_seconds / 3600.0
    verdict_word = "POSITIVE" if overall_positive else "NEGATIVE"

    deeper_lookback = solo_results["P"]["deeper"][0].lookback_reference_by_steps
    lookback_ref_line = ", ".join(
        f"{k}-step={v*100:.1f}%" for k, v in sorted(deeper_lookback.items(), key=lambda kv: int(kv[0]))
    )

    lines: List[str] = [
        "# Emergent Inference: Technical Note & Results",
        "",
        f"**Overall Pre-Registered Outcome:** **{verdict_word}**",
        "",
        f"- **Base Model:** `{lock_data['base_model_id']}` (124M parameters; all model dialogues and scratchpads below were generated by GPT-2 or fine-tuned GPT-2 checkpoints under OpenAI's Modified MIT License)",
        f"- **Pre-Registration Lock Commit:** `{lock_commit}` (`KL coef = {lock_data['chosen_kl_coef']}`, `{lock_data['total_episodes_per_arm']}` training problems/arm, `{lock_data['num_seeds']}` seeds)",
        f"- **Total Compute Time:** `{total_compute_seconds:.1f}s` (`{hours:.2f} hours`)",
        f"- **Deeper Lookback Reference Curve:** {lookback_ref_line or 'n/a'}",
        "",
        "## 1. Pre-Registered Success Criteria",
        "",
        "| Criterion | Target | Observed (`G-KL`) | 95% Interval | Verdict |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| 1. Deeper transfer gain (`G-KL - P`, scratchpad) | `>= +{crit['min_deeper_gain_points']:.1f}` pts & CI > 0 | `{diff_mean:+.2f}` pts | `[{diff_low:+.2f}, {diff_high:+.2f}]` | **{'PASS' if c1_pass else 'FAIL'}** |",
        f"| 2. Message / Premise perplexity ratio | `<= {crit['max_perplexity_ratio']:.2f}x` | `{ppl_mean:.2f}x` | `+/- {ppl_ci:.2f}x` | **{'PASS' if c2_pass else 'FAIL'}** |",
        f"| 3. Entailed share of parsed messages | `>= {crit['min_entailed_message_share']*100:.0f}%` | `{ent_mean:.1f}%` *(own-only: `{own_mean:.1f}%`)* | `+/- {ent_ci:.1f}%` | **{'PASS' if c3_pass else 'FAIL'}** |",
        "",
        "**Control Comparisons on Deeper (Scratchpad, reported with 95% interval):**",
        f"- `G-KL - S`: `{vs_s_mean:+.2f} +/- {vs_s_ci:.2f}` percentage points",
        f"- `G-KL - S-trace`: `{vs_st_mean:+.2f} +/- {vs_st_ci:.2f}` percentage points",
        "",
        "## 2. Solo Transfer Accuracy Across Locked Evaluation Sets",
        "",
        "Primary score: **Scratchpad** ($\\le 48$ free-text tokens, then constrained `yes`/`no`). Secondary score in italics: *Direct* (immediate `yes`/`no`). Intervals are 95% Student-$t$ intervals across 5 seeds.",
        "",
        "| Arm | In-Distribution (d1-3) | Deeper (d4-5) | Reworded (d1-3) | External (`ProofWriter`) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for arm in arms_order:
        cells = [f"`{arm}`"]
        for sname in sets_order:
            sp_vals = [m.scratchpad_accuracy for m in solo_results[arm][sname]]
            dr_vals = [m.direct_accuracy for m in solo_results[arm][sname]]
            cells.append(f"**{_fmt_pct_ci(sp_vals)}** / *{_fmt_pct_ci(dr_vals)}*")
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 3. In-Game Accuracy, Drift, and Message-Shuffle Checks",
        "",
        "Evaluated on the locked `in_distribution` split problems (300 episodes per seed):",
        "",
        "| Arm | In-Game Win Rate | Shuffled-Message Win Rate | Msg / Premise PPL | Parsed Fact Rate | Entailed Share (Epistemic / Own) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])

    for arm in ("N", "G-KL", "G-free"):
        if arm not in game_results or not game_results[arm]:
            continue
        gms = game_results[arm]
        win_s = _fmt_pct_ci([g.in_game_accuracy for g in gms])
        shuf_s = _fmt_pct_ci([g.shuffled_in_game_accuracy for g in gms])
        if arm == "N":
            lines.append(f"| `{arm}` | {win_s} | {shuf_s} | n/a (blanked) | n/a | n/a |")
        else:
            pr_m, pr_ci, _ = mean_and_ci95([g.perplexity_ratio for g in gms])
            pf_s = _fmt_pct_ci([g.parsed_fact_rate for g in gms])
            ee_s = _fmt_pct_ci([g.epistemic_entailed_share for g in gms])
            eo_s = _fmt_pct_ci([g.own_entailed_share for g in gms])
            lines.append(
                f"| `{arm}` | {win_s} | {shuf_s} | `{pr_m:.2f}x +/- {pr_ci:.2f}` | {pf_s} | {ee_s} / {eo_s} |"
            )

    lines.extend([
        "",
        "![Drift across training checkpoints](figures/drift.png)",
        "",
        "## 4. Ten Sample Dialogues (`G-KL`, Seed 0, Chosen Deterministically by Seed)",
        "",
        "*Note: Dialogues below are selected deterministically by fixed RNG seed `20261223` over `in_distribution` (never cherry-picked by hand). All agent utterances were generated by fine-tuned GPT-2 (124M).*",
        "",
    ])

    sample_list = gkl_game[0].sample_dialogues[:10] if gkl_game else []
    for idx, dlg in enumerate(sample_list, start=1):
        lines.append(
            f"### Dialogue {idx}: `{dlg['problem_id']}` (depth {dlg['depth']}, gold `{dlg['label']}`, "
            f"upstream `{dlg['first_holder']}`, bridge `{dlg['intermediate_fact']}`)"
        )
        lines.append(f"- **Query:** {dlg['query_text']}")
        lines.append(f"- **Agent A premises:** {dlg['agent_a_premises']}")
        lines.append(f"- **Agent B premises:** {dlg['agent_b_premises']}")
        for t_i, m in enumerate(dlg["messages"], start=1):
            lines.append(f"  - Turn {t_i} (`Agent {m['sender']}`): `{m['text']}`")
        lines.append(
            f"- **Answers:** Agent A = `{dlg['agent_a_answer']}`, Agent B = `{dlg['agent_b_answer']}` "
            f"({'WIN' if dlg['both_correct'] else 'LOSS'})"
        )
        lines.append("")

    lines.extend([
        "## 5. Limitations & Deviations",
        "",
        "- **Model scale:** Results are measured at a single small scale (`openai-community/gpt2`, 124M parameters, 12 transformer layers). Larger models with stronger pretrained syntactic working memory may exhibit sharper phase transitions under self-play RL.",
        "- **Depth 1 channel vs. inference:** At depth 1 ($k = 0$), the first-part holder has no chain rules and selects which base fact binds to the query entity; in-game gains at depth 1 show channel use rather than multi-step deduction.",
        "- **Logical expressivity:** Problems are restricted to positive unary-predicate Horn clauses under the Closed-World Assumption; classical negation, existential quantifiers, relational predicates, and pragmatic implicature are out of scope.",
        "- **Purely cooperative reward:** Both agents share an exact solver-verified reward without an adversary or bounded learned verifier; adding a verifier agent or debate opponent is reserved for a separate study.",
        "- **Deviations from pre-registered plan:** "
        + ("None." if not deviations else "; ".join(deviations)),
        "",
    ])

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")

    return {
        "overall_positive": overall_positive,
        "deeper_gain_mean_pts": diff_mean,
        "deeper_gain_ci95_pts": [diff_low, diff_high],
        "gkl_vs_s_deeper_pts": [vs_s_mean, vs_s_ci],
        "gkl_vs_strace_deeper_pts": [vs_st_mean, vs_st_ci],
        "perplexity_ratio_mean": ppl_mean,
        "epistemic_entailed_mean": ent_mean / 100.0,
        "own_entailed_mean": own_mean / 100.0,
    }
