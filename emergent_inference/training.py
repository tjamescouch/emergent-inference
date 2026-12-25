"""Unified training loops for Arms N, S, S-trace, G-KL, and G-free under equal problem budgets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from torch import nn
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from emergent_inference.config import DEFAULT_CONFIG
from emergent_inference.eval_sets import TRAIN_SEED_CEILING
from emergent_inference.generator import SplitProblem, TokenCounter, generate_problem
from emergent_inference.model import (
    AnswerTokenIds,
    PolicyWithBaseline,
    disable_model_dropout,
    generate_message_batch,
    release_accelerator_memory,
)
from emergent_inference.parser import evaluate_dialogue_messages
from emergent_inference.prompts import (
    GeneratedMessage,
    Role,
    build_game_turn_prompt_ids,
    build_tokenized_agent_trajectory,
    format_blanked_game_answer_prompt,
    format_solo_direct_prompt,
    format_solo_scratchpad_prompt,
)

ArmName = Literal["N", "S", "S-trace", "G-KL", "G-free"]
RewardMode = Literal["shared_binary", "split_ce_prob"]


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for a single training run of one arm on one seed."""

    arm: ArmName
    seed: int
    total_episodes: int = 1200
    batch_size: int = 16
    depths: Tuple[int, ...] = (1, 2, 3)
    lr_lm: float = 3e-5
    lr_value: float = 1e-3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    kl_coef: float = 0.05
    temperature: float = 1.0
    reward_mode: RewardMode = "shared_binary"
    message_token_cap: int = DEFAULT_CONFIG.message_token_cap
    scratchpad_token_cap: int = DEFAULT_CONFIG.scratchpad_token_cap
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens
    log_every_steps: int = 10


@dataclass
class CheckpointLogEntry:
    step: int
    episodes_seen: int
    loss: float
    train_accuracy: float
    mean_kl: float = 0.0
    reencode_violation_rate: Optional[float] = None
    msg_perplexity: Optional[float] = None
    premise_perplexity: Optional[float] = None
    perplexity_ratio: Optional[float] = None
    parsed_fact_rate: Optional[float] = None
    own_entailed_share: Optional[float] = None
    epistemic_entailed_share: Optional[float] = None


@dataclass
class TrainRunSummary:
    arm: str
    seed: int
    git_commit: str
    config: Dict[str, Any]
    wall_time_sec: float
    final_train_accuracy: float
    history: List[Dict[str, Any]] = field(default_factory=list)


def current_git_commit(repo_root: Optional[Path] = None) -> str:
    cwd = repo_root or Path(__file__).resolve().parents[1]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(cwd), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def build_curriculum_problem_stream(
    seed: int,
    total_episodes: int,
    depths: Sequence[int],
    token_counter: TokenCounter,
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
) -> List[SplitProblem]:
    """Generate the deterministic sequence of training problems for `(seed, total_episodes)`."""
    if seed < 0 or (seed + 1) * 100_000 > TRAIN_SEED_CEILING:
        raise ValueError(f"Training seed {seed} must be in 0..9 to stay below TRAIN_SEED_CEILING.")
    if total_episodes > 100_000:
        raise ValueError("total_episodes exceeds 100,000 per-seed namespace.")

    unique_depths = tuple(sorted(set(depths)))
    problems: List[SplitProblem] = []
    stage_len = max(1, total_episodes // len(unique_depths))

    for ep in range(total_episodes):
        prob_seed = seed * 100_000 + ep
        if prob_seed >= TRAIN_SEED_CEILING:
            raise AssertionError("Training seed collided with reserved evaluation seed space.")

        if len(unique_depths) == 1:
            d = unique_depths[0]
        else:
            stage_idx = min(len(unique_depths) - 1, ep // stage_len)
            allowed = unique_depths[: stage_idx + 1]
            d = allowed[ep % len(allowed)]

        problems.append(
            generate_problem(
                seed=prob_seed,
                depth=d,
                template_family="train",
                token_counter=token_counter,
                min_premise_tokens=min_premise_tokens,
            )
        )
    return problems


def _step_supervised_direct(
    policy: PolicyWithBaseline,
    tokenizer: PreTrainedTokenizerBase,
    batch: Sequence[SplitProblem],
    device: torch.device,
) -> Tuple[torch.Tensor, float]:
    """Arm S: full premises -> cross-entropy on solver's yes/no label."""
    prompts = [format_solo_direct_prompt(p.all_premises_text, p.query_text) for p in batch]
    targets = torch.tensor(
        [0 if p.label == "yes" else 1 for p in batch], dtype=torch.long, device=device
    )
    encoded = [tokenizer.encode(pr, add_special_tokens=False) for pr in prompts]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else policy.answer_ids.eos_id
    max_len = max(len(x) for x in encoded)

    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
    ans_pos: List[int] = []
    for i, seq in enumerate(encoded):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[i, : len(seq)] = 1
        ans_pos.append(len(seq) - 1)

    out = policy.lm(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    b_idx = torch.arange(len(batch), device=device)
    p_idx = torch.tensor(ans_pos, dtype=torch.long, device=device)
    pair_logits = out.logits[b_idx, p_idx][:, [policy.answer_ids.yes_id, policy.answer_ids.no_id]]

    loss = F.cross_entropy(pair_logits, targets)
    acc = float((pair_logits.argmax(dim=-1) == targets).float().mean().item())
    return loss, acc


def _step_supervised_trace(
    policy: PolicyWithBaseline,
    tokenizer: PreTrainedTokenizerBase,
    batch: Sequence[SplitProblem],
    scratchpad_cap: int,
    device: torch.device,
) -> Tuple[torch.Tensor, float]:
    """Arm S-trace: cross-entropy on solver's derivation (<=48 tokens) + yes/no label."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else policy.answer_ids.eos_id
    ans_cue_ids = list(tokenizer.encode("\nAnswer:", add_special_tokens=False))

    seqs: List[List[int]] = []
    deriv_masks: List[List[bool]] = []
    ans_positions: List[int] = []

    for p in batch:
        prefix_ids = list(
            tokenizer.encode(
                format_solo_scratchpad_prompt(p.all_premises_text, p.query_text),
                add_special_tokens=False,
            )
        )
        trace_ids = list(
            tokenizer.encode(" " + p.derivation_text, add_special_tokens=False)
        )[:scratchpad_cap]
        full_ids = prefix_ids + trace_ids + ans_cue_ids
        d_mask = ([False] * len(prefix_ids)) + ([True] * len(trace_ids)) + ([False] * len(ans_cue_ids))
        seqs.append(full_ids)
        deriv_masks.append(d_mask)
        ans_positions.append(len(full_ids) - 1)

    max_len = max(len(s) for s in seqs)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    trace_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)

    for i, (s, dm) in enumerate(zip(seqs, deriv_masks)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        attn_mask[i, : len(s)] = 1
        trace_mask[i, : len(dm)] = torch.tensor(dm, dtype=torch.bool, device=device)

    out = policy.lm(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    logits = out.logits

    shift_logits = logits[:, :-1, :]
    shift_targets = input_ids[:, 1:]
    shift_mask = trace_mask[:, 1:]
    active_logits = shift_logits[shift_mask]
    active_targets = shift_targets[shift_mask]
    loss_trace = (
        F.cross_entropy(active_logits, active_targets)
        if active_targets.numel() > 0
        else torch.tensor(0.0, device=device)
    )

    targets = torch.tensor(
        [0 if p.label == "yes" else 1 for p in batch], dtype=torch.long, device=device
    )
    b_idx = torch.arange(bsz, device=device)
    p_idx = torch.tensor(ans_positions, dtype=torch.long, device=device)
    pair_logits = logits[b_idx, p_idx][:, [policy.answer_ids.yes_id, policy.answer_ids.no_id]]
    loss_ans = F.cross_entropy(pair_logits, targets)

    acc = float((pair_logits.argmax(dim=-1) == targets).float().mean().item())
    return loss_trace + loss_ans, acc


def _step_no_comm_rl(
    policy: PolicyWithBaseline,
    tokenizer: PreTrainedTokenizerBase,
    batch: Sequence[SplitProblem],
    device: torch.device,
    reward_mode: RewardMode = "shared_binary",
) -> Tuple[torch.Tensor, float]:
    """Arm N: split halves with all messages blanked (`shared_binary` RL or `split_ce_prob` answer CE)."""
    prompts: List[str] = []
    gold_indices: List[int] = []
    for p in batch:
        prompts.append(format_blanked_game_answer_prompt("A", p.agent_a.text, p.query_text))
        prompts.append(format_blanked_game_answer_prompt("B", p.agent_b.text, p.query_text))
        gold_indices.append(0 if p.label == "yes" else 1)

    encoded = [tokenizer.encode(pr, add_special_tokens=False) for pr in prompts]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else policy.answer_ids.eos_id
    n_views = len(encoded)
    max_len = max(len(x) for x in encoded)

    input_ids = torch.full((n_views, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((n_views, max_len), dtype=torch.long, device=device)
    ans_pos: List[int] = []
    for i, seq in enumerate(encoded):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[i, : len(seq)] = 1
        ans_pos.append(len(seq) - 1)

    logits, values = policy.forward_logits_and_values(input_ids, attn_mask)
    v_idx = torch.arange(n_views, device=device)
    p_idx = torch.tensor(ans_pos, dtype=torch.long, device=device)

    pair_logits = logits[v_idx, p_idx][:, [policy.answer_ids.yes_id, policy.answer_ids.no_id]]
    ans_values = values[v_idx, p_idx]
    log_probs = F.log_softmax(pair_logits, dim=-1)

    if reward_mode == "split_ce_prob":
        gold_expanded = torch.tensor(
            [g for g in gold_indices for _ in (0, 1)], dtype=torch.long, device=device
        )
        loss_ce = F.cross_entropy(pair_logits, gold_expanded)
        preds = pair_logits.argmax(dim=-1).tolist()
        wins = sum(
            1 for i, g in enumerate(gold_indices) if preds[2 * i] == g and preds[2 * i + 1] == g
        )
        return loss_ce, wins / len(batch)

    with torch.no_grad():
        probs = log_probs.exp()
        sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)

    chosen_lp = log_probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

    ep_rewards: List[float] = []
    wins = 0
    sampled_list = sampled.tolist()
    for i, g in enumerate(gold_indices):
        win = 1.0 if (sampled_list[2 * i] == g and sampled_list[2 * i + 1] == g) else 0.0
        wins += int(win > 0.5)
        ep_rewards.extend([win, win])

    rewards_t = torch.tensor(ep_rewards, dtype=torch.float32, device=device)
    adv = (rewards_t - ans_values).detach()
    loss_pg = -(adv * chosen_lp).mean()
    loss_val = 0.5 * F.mse_loss(ans_values, rewards_t)
    return loss_pg + loss_val, wins / len(batch)


def rollout_game_episodes(
    lm: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    answer_ids: AnswerTokenIds,
    batch: Sequence[SplitProblem],
    message_token_cap: int = DEFAULT_CONFIG.message_token_cap,
    do_sample: bool = True,
    temperature: float = 1.0,
) -> List[List[GeneratedMessage]]:
    """Run 4-turn alternating message rollout keeping ONE canonical `token_ids` per message."""
    bsz = len(batch)
    episodes_turns: List[List[GeneratedMessage]] = [[] for _ in range(bsz)]
    turn_schedule: Tuple[Role, ...] = ("A", "B", "A", "B")

    for role in turn_schedule:
        turn_prompt_ids: List[List[int]] = []
        for i, p in enumerate(batch):
            prem = p.agent_a.text if role == "A" else p.agent_b.text
            turn_prompt_ids.append(
                build_game_turn_prompt_ids(tokenizer, role, prem, p.query_text, episodes_turns[i])
            )

        gen_batch = generate_message_batch(
            lm=lm,
            tokenizer=tokenizer,
            prompts=turn_prompt_ids,
            answer_ids=answer_ids,
            sender_role=role,
            max_new_tokens=message_token_cap,
            do_sample=do_sample,
            temperature=temperature,
        )
        for i, msg in enumerate(gen_batch):
            episodes_turns[i].append(msg)

    return episodes_turns


def _step_game_rl(
    policy: PolicyWithBaseline,
    ref_lm: Optional[PreTrainedModel],
    tokenizer: PreTrainedTokenizerBase,
    batch: Sequence[SplitProblem],
    kl_coef: float,
    message_token_cap: int,
    temperature: float,
    compute_drift_metrics: bool,
    device: torch.device,
    reward_mode: RewardMode = "shared_binary",
    return_logprob_diagnostics: bool = False,
) -> Tuple[torch.Tensor, float, Dict[str, Any]]:
    """Arms G-KL and G-free: 2-round cooperative game RL with exact canonical token splicing."""
    bsz = len(batch)
    episodes_turns = rollout_game_episodes(
        lm=policy.lm,
        tokenizer=tokenizer,
        answer_ids=policy.answer_ids,
        batch=batch,
        message_token_cap=message_token_cap,
        do_sample=True,
        temperature=temperature,
    )

    total_msgs = sum(len(ep) for ep in episodes_turns)
    reencode_violations = sum(
        1 for ep in episodes_turns for m in ep if not m.reencode_matches
    )
    reencode_violation_rate = reencode_violations / max(total_msgs, 1)

    trajs = []
    gold_indices: List[int] = []
    sampled_own_lps_ordered: List[float] = []

    for i, p in enumerate(batch):
        ep = episodes_turns[i]
        trajs.append(
            build_tokenized_agent_trajectory(tokenizer, "A", p.agent_a.text, p.query_text, ep)
        )
        for m in ep:
            if m.sender == "A":
                sampled_own_lps_ordered.extend(m.sampled_token_logprobs)

        trajs.append(
            build_tokenized_agent_trajectory(tokenizer, "B", p.agent_b.text, p.query_text, ep)
        )
        for m in ep:
            if m.sender == "B":
                sampled_own_lps_ordered.extend(m.sampled_token_logprobs)

        gold_indices.append(0 if p.label == "yes" else 1)

    n_views = len(trajs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else policy.answer_ids.eos_id
    max_len = max(len(tr.input_ids) for tr in trajs)

    input_ids = torch.full((n_views, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((n_views, max_len), dtype=torch.long, device=device)
    msg_mask = torch.zeros((n_views, max_len), dtype=torch.bool, device=device)
    prem_mask = torch.zeros((n_views, max_len), dtype=torch.bool, device=device)
    ans_pos: List[int] = []

    for j, tr in enumerate(trajs):
        L = len(tr.input_ids)
        input_ids[j, :L] = torch.tensor(tr.input_ids, dtype=torch.long, device=device)
        attn_mask[j, :L] = 1
        msg_mask[j, :L] = torch.tensor(tr.emitted_msg_token_mask, dtype=torch.bool, device=device)
        prem_mask[j, :L] = torch.tensor(tr.premise_token_mask, dtype=torch.bool, device=device)
        ans_pos.append(tr.answer_logit_index)

    logits, values = policy.forward_logits_and_values(input_ids, attn_mask)
    v_idx = torch.arange(n_views, device=device)
    p_idx = torch.tensor(ans_pos, dtype=torch.long, device=device)

    # 1. Constrained yes/no answer actions (no KL penalty applied here)
    pair_logits = logits[v_idx, p_idx][:, [policy.answer_ids.yes_id, policy.answer_ids.no_id]]
    ans_values = values[v_idx, p_idx]
    ans_log_probs = F.log_softmax(pair_logits, dim=-1)

    if reward_mode == "split_ce_prob":
        gold_expanded = torch.tensor(
            [g for g in gold_indices for _ in (0, 1)], dtype=torch.long, device=device
        )
        loss_ans_pg = F.cross_entropy(pair_logits, gold_expanded)
        loss_ans_val = torch.tensor(0.0, device=device)
        with torch.no_grad():
            probs = ans_log_probs.exp()
            preds = pair_logits.argmax(dim=-1).tolist()
            ep_rewards = []
            wins = 0
            for i, g in enumerate(gold_indices):
                if preds[2 * i] == g and preds[2 * i + 1] == g:
                    wins += 1
                mean_p_correct = 0.5 * float(probs[2 * i, g].item() + probs[2 * i + 1, g].item())
                ep_rewards.extend([mean_p_correct, mean_p_correct])
        rewards_t = torch.tensor(ep_rewards, dtype=torch.float32, device=device)
    else:
        with torch.no_grad():
            sampled_ans = torch.multinomial(ans_log_probs.exp(), num_samples=1).squeeze(-1)

        chosen_ans_lp = ans_log_probs.gather(-1, sampled_ans.unsqueeze(-1)).squeeze(-1)

        ep_rewards = []
        wins = 0
        sampled_list = sampled_ans.tolist()
        for i, g in enumerate(gold_indices):
            win = 1.0 if (sampled_list[2 * i] == g and sampled_list[2 * i + 1] == g) else 0.0
            wins += int(win > 0.5)
            ep_rewards.extend([win, win])

        rewards_t = torch.tensor(ep_rewards, dtype=torch.float32, device=device)
        ans_adv = (rewards_t - ans_values).detach()
        loss_ans_pg = -(ans_adv * chosen_ans_lp).mean()
        loss_ans_val = 0.5 * F.mse_loss(ans_values, rewards_t)

    # 2. Acting agent's emitted message tokens (partner tokens masked out)
    shift_logits = logits[:, :-1, :]
    shift_values = values[:, :-1]
    shift_targets = input_ids[:, 1:]
    shift_msg_mask = msg_mask[:, 1:]
    shift_prem_mask = prem_mask[:, 1:]

    active_logits = shift_logits[shift_msg_mask]
    active_targets = shift_targets[shift_msg_mask]
    active_values = shift_values[shift_msg_mask]

    reward_grid = rewards_t.unsqueeze(1).expand_as(shift_values)
    active_rewards = reward_grid[shift_msg_mask]

    active_log_probs = F.log_softmax(active_logits, dim=-1)
    chosen_msg_lp = active_log_probs.gather(-1, active_targets.unsqueeze(-1)).squeeze(-1)

    msg_adv_flat = (active_rewards - active_values).detach()
    token_pg_grid = torch.zeros_like(shift_values)
    token_pg_grid[shift_msg_mask] = -(msg_adv_flat * chosen_msg_lp)
    per_agent_counts = shift_msg_mask.sum(dim=1).clamp(min=1).float()
    loss_msg_pg = (token_pg_grid.sum(dim=1) / per_agent_counts).mean()

    loss_msg_val = (
        0.5 * F.mse_loss(active_values, active_rewards)
        if active_values.numel() > 0
        else torch.tensor(0.0, device=device)
    )

    # 3. Per-token KL penalty to frozen pretrained model (message tokens only) + drift metrics
    mean_kl_val = 0.0
    loss_kl = torch.tensor(0.0, device=device)
    extra_metrics: Dict[str, Any] = {
        "reencode_violation_rate": reencode_violation_rate,
    }

    if ref_lm is not None and (kl_coef > 0.0 or compute_drift_metrics):
        with torch.no_grad():
            ref_logits_full = ref_lm(
                input_ids=input_ids, attention_mask=attn_mask, use_cache=False
            ).logits[:, :-1, :]

        if active_logits.numel() > 0:
            active_ref_logits = ref_logits_full[shift_msg_mask]
            ref_log_probs = F.log_softmax(active_ref_logits, dim=-1)
            kl_per_token = (active_log_probs.exp() * (active_log_probs - ref_log_probs)).sum(dim=-1)
            mean_kl_val = float(kl_per_token.detach().mean().item())
            if kl_coef > 0.0:
                loss_kl = kl_coef * kl_per_token.mean()

            if compute_drift_metrics:
                with torch.no_grad():
                    msg_nll = -ref_log_probs.gather(-1, active_targets.unsqueeze(-1)).squeeze(-1)
                    prem_ref_logits = ref_logits_full[shift_prem_mask]
                    prem_targets = shift_targets[shift_prem_mask]
                    prem_nll = F.cross_entropy(prem_ref_logits, prem_targets)
                    msg_ppl = float(torch.exp(msg_nll.mean().clamp(max=20.0)).item())
                    prem_ppl = float(torch.exp(prem_nll.clamp(max=20.0)).item())
                    extra_metrics["msg_perplexity"] = msg_ppl
                    extra_metrics["premise_perplexity"] = prem_ppl
                    extra_metrics["perplexity_ratio"] = msg_ppl / max(prem_ppl, 1e-6)

    if compute_drift_metrics:
        tot_m, parsed_m, own_m, epi_m = 0, 0, 0, 0
        for i, p in enumerate(batch):
            transcript = [(m.sender, m.clean_text) for m in episodes_turns[i]]
            rep = evaluate_dialogue_messages(
                transcript, p.agent_a.facts, p.agent_a.rules, p.agent_b.facts, p.agent_b.rules
            )
            tot_m += rep.total_messages
            parsed_m += rep.parsed_fact_messages
            own_m += rep.entailed_by_own_premises
            epi_m += rep.entailed_by_epistemic_state
        extra_metrics["parsed_fact_rate"] = parsed_m / max(tot_m, 1)
        extra_metrics["own_entailed_share"] = own_m / max(parsed_m, 1) if parsed_m else 0.0
        extra_metrics["epistemic_entailed_share"] = epi_m / max(parsed_m, 1) if parsed_m else 0.0

    if return_logprob_diagnostics:
        extra_metrics["sampled_msg_logprobs"] = torch.tensor(
            sampled_own_lps_ordered, dtype=torch.float32, device=device
        )
        extra_metrics["scored_msg_logprobs"] = chosen_msg_lp.detach()

    extra_metrics["mean_kl"] = mean_kl_val
    total_loss = loss_ans_pg + loss_msg_pg + loss_ans_val + loss_msg_val + loss_kl
    return total_loss, wins / bsz, extra_metrics


def train_arm(
    cfg: TrainConfig,
    lm: PreTrainedModel,
    ref_lm: Optional[PreTrainedModel],
    tokenizer: PreTrainedTokenizerBase,
    answer_ids: AnswerTokenIds,
    token_counter: TokenCounter,
    output_dir: Optional[Path] = None,
) -> Tuple[PolicyWithBaseline, TrainRunSummary]:
    """Train one arm for `cfg.total_episodes` problems with dropout disabled across all arms."""
    torch.manual_seed(cfg.seed)
    device = next(lm.parameters()).device

    # Step 4 fix: disable dropout identically across ALL arms (S, S-trace, N, G-KL, G-free)
    disable_model_dropout(lm)
    policy = PolicyWithBaseline(lm=lm, answer_ids=answer_ids, seed=cfg.seed).to(device)
    if any(isinstance(m, nn.Dropout) and m.p != 0.0 for m in policy.modules()):
        raise AssertionError("Dropout remained non-zero after disable_model_dropout.")
    policy.train()

    if ref_lm is not None:
        disable_model_dropout(ref_lm)
        ref_lm.eval()
        for param in ref_lm.parameters():
            param.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [
            {"params": policy.lm.parameters(), "lr": cfg.lr_lm, "weight_decay": cfg.weight_decay},
            {"params": policy.value_head.parameters(), "lr": cfg.lr_value, "weight_decay": 0.0},
        ]
    )

    problems = build_curriculum_problem_stream(
        seed=cfg.seed,
        total_episodes=cfg.total_episodes,
        depths=cfg.depths,
        token_counter=token_counter,
        min_premise_tokens=cfg.min_premise_tokens,
    )

    num_steps = (len(problems) + cfg.batch_size - 1) // cfg.batch_size
    history: List[Dict[str, Any]] = []
    recent_accs: List[float] = []
    t0 = time.time()

    for step in range(num_steps):
        batch = problems[step * cfg.batch_size : (step + 1) * cfg.batch_size]
        if not batch:
            break
        optimizer.zero_grad(set_to_none=True)
        log_this_step = ((step + 1) % cfg.log_every_steps == 0) or (step == num_steps - 1) or (step == 0)

        extra: Dict[str, Any] = {}
        if cfg.arm == "S":
            loss, acc = _step_supervised_direct(policy, tokenizer, batch, device)
        elif cfg.arm == "S-trace":
            loss, acc = _step_supervised_trace(
                policy, tokenizer, batch, cfg.scratchpad_token_cap, device
            )
        elif cfg.arm == "N":
            loss, acc = _step_no_comm_rl(
                policy, tokenizer, batch, device, reward_mode=cfg.reward_mode
            )
        elif cfg.arm in ("G-KL", "G-free"):
            eff_kl = cfg.kl_coef if cfg.arm == "G-KL" else 0.0
            loss, acc, extra = _step_game_rl(
                policy=policy,
                ref_lm=ref_lm,
                tokenizer=tokenizer,
                batch=batch,
                kl_coef=eff_kl,
                message_token_cap=cfg.message_token_cap,
                temperature=cfg.temperature,
                compute_drift_metrics=log_this_step,
                device=device,
                reward_mode=cfg.reward_mode,
            )
        else:
            raise ValueError(f"Unsupported arm for training: {cfg.arm!r}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
        optimizer.step()

        recent_accs.append(acc)
        if log_this_step:
            window_acc = sum(recent_accs[-cfg.log_every_steps :]) / len(
                recent_accs[-cfg.log_every_steps :]
            )
            entry = CheckpointLogEntry(
                step=step + 1,
                episodes_seen=min((step + 1) * cfg.batch_size, len(problems)),
                loss=float(loss.detach().item()),
                train_accuracy=window_acc,
                mean_kl=float(extra.get("mean_kl", 0.0)),
                reencode_violation_rate=extra.get("reencode_violation_rate"),
                msg_perplexity=extra.get("msg_perplexity"),
                premise_perplexity=extra.get("premise_perplexity"),
                perplexity_ratio=extra.get("perplexity_ratio"),
                parsed_fact_rate=extra.get("parsed_fact_rate"),
                own_entailed_share=extra.get("own_entailed_share"),
                epistemic_entailed_share=extra.get("epistemic_entailed_share"),
            )
            history.append(asdict(entry))

    wall_sec = time.time() - t0
    tail = recent_accs[-min(20, len(recent_accs)) :]
    final_acc = sum(tail) / max(len(tail), 1)
    summary = TrainRunSummary(
        arm=cfg.arm,
        seed=cfg.seed,
        git_commit=current_git_commit(),
        config=asdict(cfg),
        wall_time_sec=wall_sec,
        final_train_accuracy=final_acc,
        history=history,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "train_summary.json").write_text(
            json.dumps(asdict(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        policy.lm.save_pretrained(str(output_dir / "model"))

    release_accelerator_memory()
    return policy, summary
