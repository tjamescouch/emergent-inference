"""Game 1 Hint-Ladder, Three Speaker Stages, and Claim A / Claim B Ablation Runner.

Implements Section 8 Steps 2–4 of `docs/MENAGERIE.md` natively on `sel2metal` (`models/emergent_game.sel`
for `r2_08` checkpoints and `models/emergent_game_bpe.sel` for `bpe.sel` checkpoints such as `A2_80M_bpe`).

All evaluations on locked sets read `data/eval/*.jsonl` strictly read-only, preserving SHA-256 hashes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from emergent_inference.eval_sets import load_eval_set
from emergent_inference.evaluation import _seeded_derangement
from emergent_inference.menagerie import (
    SHARED_VOCAB_32,
    BigBabyTalkModel,
    BpeSelKVCacheDecoder,
    MenagerieEpisode,
    Sel2MetalBpeRunner,
    SelBpeSpec,
    channel_capacity_bits,
    gap_closed,
    wrap_split_logic_episode,
)
from emergent_inference.sel_stream import (
    ByteBPETokenizer,
    R208KVCacheDecoder,
    Sel2MetalEmergentRunner,
    SelGameBatch,
    SelR208Spec,
    resolve_yes_no_token_ids,
)
from emergent_inference.training import build_curriculum_problem_stream

FadeMode = Literal["mixed_earned", "hard_fixed"]


def _make_runner(
    model: BigBabyTalkModel,
    init_params: Dict[str, np.ndarray],
    *,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    beta: float = 0.05,
    alpha_sft: float = 1.0,
    seed: int = 0,
    sel_source: Optional[str] = None,
):
    if model.arch == "bpe_sel":
        assert isinstance(model.spec, SelBpeSpec)
        return Sel2MetalBpeRunner(
            spec=model.spec,
            params=init_params,
            backend=backend,
            beta=beta,
            alpha_sft=alpha_sft,
            seed=seed,
            sel_source=sel_source,
        )
    assert isinstance(model.spec, SelR208Spec)
    return Sel2MetalEmergentRunner(
        spec=model.spec,
        params=init_params,
        backend=backend,
        beta=beta,
        alpha_sft=alpha_sft,
        seed=seed,
        sel_source=sel_source,
    )


def _make_decoder_for_params(model: BigBabyTalkModel, params: Dict[str, np.ndarray], dtype=np.float32):
    if model.arch == "bpe_sel":
        return BpeSelKVCacheDecoder(params, max_seq=model.spec.L, dtype=dtype)
    return R208KVCacheDecoder(params, max_seq=model.spec.L + 16, dtype=dtype)


def _token_nll_for_params(
    model: BigBabyTalkModel,
    params: Dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    dtype=np.float32,
) -> np.ndarray:
    if model.arch == "bpe_sel":
        from emergent_inference.menagerie import token_nll_bpe_sel_numpy

        return token_nll_bpe_sel_numpy(params, X, Y, dtype=dtype)
    from emergent_inference.sel_stream import token_nll_r2_08_numpy

    return token_nll_r2_08_numpy(params, X, Y, dtype=dtype)


def _format_listener_prompt(listener_text: str, hint_words: Sequence[str]) -> str:
    hint_str = " ".join(hint_words) if hint_words else "none"
    return f"{listener_text}\nHint: {hint_str}\nAnswer:"


def _format_speaker_prompt(speaker_text: str) -> str:
    return f"{speaker_text}\nHint:"


def _fit_tokens_to_window(full_ids: List[int], L: int) -> Tuple[List[int], int]:
    """Ensure `len(trimmed) <= L + 1`, returning `(trimmed, left_dropped)`."""
    if len(full_ids) > L + 1:
        drop = len(full_ids) - (L + 1)
        return full_ids[drop:], drop
    return full_ids, 0


def _pack_sft_rows(
    model: BigBabyTalkModel,
    params: Dict[str, np.ndarray],
    rows: Sequence[Tuple[List[int], List[int]]],
) -> Tuple[SelGameBatch, float]:
    """Pack `(prompt_ids, target_token_ids)` pairs into a `SelGameBatch` with `SftMask = 1` on target tokens.

    Returns `(batch, recommended_alpha_sft)` where `recommended_alpha_sft = L / mean_sft_tokens`
    normalizes the `/ L` objective in `emergent_game*.sel` to `O(1)` nats per active target token.
    """
    L = model.spec.L
    pad_id = model.tokenizer.pad_token_id
    n = len(rows)
    Xtr = np.full((n, L), pad_id, dtype=np.int32)
    Ytr = np.full((n, L), pad_id, dtype=np.int32)
    Zero = np.zeros((n, L), dtype=np.float64)
    SftMask = np.zeros((n, L), dtype=np.float64)

    total_active = 0
    for r_i, (p_ids, t_ids) in enumerate(rows):
        raw = list(p_ids) + list(t_ids)
        raw_sft = list(range(len(p_ids) - 1, len(p_ids) - 1 + len(t_ids)))
        full, drop = _fit_tokens_to_window(raw, L)
        usable = min(L, len(full) - 1)
        Xtr[r_i, :usable] = full[:usable]
        Ytr[r_i, :usable] = full[1 : usable + 1]
        for pos in raw_sft:
            adj = pos - drop
            if 0 <= adj < usable:
                SftMask[r_i, adj] = 1.0
                total_active += 1

    OldNLL = _token_nll_for_params(model, params, Xtr, Ytr, dtype=np.float32).astype(np.float64)
    mean_act = max(1.0, float(total_active) / max(1, n))
    rec_alpha = float(L) / mean_act
    return (
        SelGameBatch(
            Xtr=Xtr,
            Ytr=Ytr,
            OldNLL=OldNLL,
            RefNLL=OldNLL.copy(),
            Adv=Zero.copy(),
            MsgMask=Zero.copy(),
            AnsMask=Zero.copy(),
            SftMask=SftMask,
        ),
        rec_alpha,
    )


def _step_runner_capped(runner, batch: SelGameBatch, lr: float, max_mb: int = 16) -> Dict[str, float]:
    n_rows = int(batch.Xtr.shape[0])
    eff_mb = max(1, min(n_rows, max_mb))
    n_sub = max(1, (n_rows + eff_mb - 1) // eff_mb)
    return runner.step_batch(batch, lr=lr, steps=n_sub, minibatch_size=eff_mb)


# ---------------------------------------------------------------------------
# 1. Constrained Vocabulary-`V` Speaker Emission & Listener Scoring
# ---------------------------------------------------------------------------


def _vocab_leading_token_table(
    tokenizer: ByteBPETokenizer,
    allowed_vocab: Sequence[str],
) -> List[Tuple[str, Tuple[int, ...]]]:
    table: List[Tuple[str, Tuple[int, ...]]] = []
    for w in allowed_vocab:
        tids = tuple(tokenizer.encode(" " + w))
        if tids:
            table.append((w, tids))
    return table


def generate_vocab_restricted_message(
    model: BigBabyTalkModel,
    dec,
    speaker_text: str,
    allowed_vocab: Sequence[str] = SHARED_VOCAB_32,
    k_words: int = 2,
    do_sample: bool = False,
    temperature: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[Tuple[str, ...], List[int]]:
    """Emit `k_words` strictly from `allowed_vocab`, returning `(words, canonical_bpe_token_ids)`."""
    if k_words <= 0 or not allowed_vocab:
        return (), []
    tok = model.tokenizer
    L = model.spec.L
    vtable = _vocab_leading_token_table(tok, allowed_vocab)
    single_tok = all(len(tids) == 1 for _, tids in vtable)

    prompt_ids = tok.encode(_format_speaker_prompt(speaker_text))[-(L - 2 * k_words - 2) :]
    cur_ids = list(prompt_ids)
    chosen_words: List[str] = []
    emitted_tids: List[int] = []

    for _slot in range(k_words):
        logits = dec.prefill(cur_ids[-(L - 4) :])
        base_pos = dec.pos
        mx_all = float(np.max(logits))
        lse_all = mx_all + math.log(float(np.sum(np.exp(logits - mx_all))))

        scores: List[float] = []
        for _w, tids in vtable:
            if single_tok:
                scores.append(float(logits[tids[0]] - lse_all))
            else:
                lp = float(logits[tids[0]] - lse_all)
                if len(tids) > 1:
                    dec.pos = base_pos
                    l2 = dec.step_token(tids[0])
                    m2 = float(np.max(l2))
                    lp += float(l2[tids[1]] - (m2 + math.log(float(np.sum(np.exp(l2 - m2))))))
                scores.append(lp / float(len(tids)))

        sc_arr = np.asarray(scores, dtype=np.float64)
        if not do_sample:
            pick_idx = int(np.argmax(sc_arr))
        else:
            gen = rng if rng is not None else np.random.default_rng(0)
            scaled = (sc_arr - np.max(sc_arr)) / max(temperature, 1e-5)
            probs = np.exp(scaled)
            probs /= np.sum(probs)
            pick_idx = int(gen.choice(len(vtable), p=probs))

        w_picked, tids_picked = vtable[pick_idx]
        chosen_words.append(w_picked)
        emitted_tids.extend(tids_picked)
        cur_ids.extend(tids_picked)

    return tuple(chosen_words), emitted_tids


def evaluate_listener_on_episodes(
    model: BigBabyTalkModel,
    listener_params: Dict[str, np.ndarray],
    episodes: Sequence[MenagerieEpisode],
    *,
    hint_level: int = 4,
    speaker_params: Optional[Dict[str, np.ndarray]] = None,
    allowed_vocab: Sequence[str] = SHARED_VOCAB_32,
    k_words: int = 2,
    shuffle_messages: bool = False,
    lobotomize_listener: bool = False,
    full_info_direct: bool = False,
    frozen_base_params: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluate Game 1 listener (with oracle hint at `hint_level` or live `speaker_params` at Level 4)."""
    tok = model.tokenizer
    yes_id, no_id = resolve_yes_no_token_ids(tok, max_vocab_size=model.spec.V, allow_vocab_growth=False)
    L = model.spec.L
    l_dec = _make_decoder_for_params(model, listener_params, dtype=np.float32)
    s_dec = (
        _make_decoder_for_params(model, speaker_params, dtype=np.float32)
        if speaker_params is not None
        else None
    )

    messages_words: List[Tuple[str, ...]] = []
    messages_tids: List[List[int]] = []
    for ep in episodes:
        if full_info_direct:
            messages_words.append(())
            messages_tids.append([])
        elif hint_level in (0, 1, 2, 3):
            hw = ep.oracle_hints[hint_level]
            messages_words.append(hw)
            messages_tids.append(tok.encode(" " + " ".join(hw)) if hw else [])
        elif s_dec is not None and k_words > 0:
            mw, mt = generate_vocab_restricted_message(
                model, s_dec, ep.speaker_text, allowed_vocab=allowed_vocab, k_words=k_words, do_sample=False
            )
            messages_words.append(mw)
            messages_tids.append(mt)
        else:
            messages_words.append(())
            messages_tids.append([])

    if shuffle_messages and len(messages_words) >= 2:
        perm = _seeded_derangement(len(messages_words), seed=20261224)
        messages_words = [messages_words[i] for i in perm]
        messages_tids = [messages_tids[i] for i in perm]

    hits = 0
    msg_nll_sum = 0.0
    msg_tok_cnt = 0
    samples: List[Dict[str, Any]] = []

    for idx, (ep, m_words, m_tids) in enumerate(zip(episodes, messages_words, messages_tids)):
        if full_info_direct:
            prompt_str = f"{ep.full_info_text}\nAnswer:"
        else:
            l_txt = ep.lobotomized_listener_text if lobotomize_listener else ep.listener_text
            prompt_str = _format_listener_prompt(l_txt, m_words)

        p_ids = tok.encode(prompt_str)[-L:]
        logits = l_dec.prefill(p_ids)
        pred = "yes" if float(logits[yes_id]) >= float(logits[no_id]) else "no"
        ok = pred == ep.optimal_action
        hits += int(ok)

        if frozen_base_params is not None and m_tids:
            sp_prefix = tok.encode(_format_speaker_prompt(ep.speaker_text))
            raw_seq = sp_prefix + list(m_tids)
            full_s, drop = _fit_tokens_to_window(raw_seq, L)
            if len(full_s) >= 2:
                x_r = np.asarray(full_s[:-1], dtype=np.int32)[None, :]
                y_r = np.asarray(full_s[1:], dtype=np.int32)[None, :]
                rnll = _token_nll_for_params(model, frozen_base_params, x_r, y_r, dtype=np.float32)[0]
                for pos in range(len(sp_prefix) - 1, len(sp_prefix) - 1 + len(m_tids)):
                    adj = pos - drop
                    if 0 <= adj < len(rnll):
                        msg_nll_sum += float(rnll[adj])
                        msg_tok_cnt += 1

        if idx < 5:
            samples.append({
                "episode_id": ep.episode_id,
                "message": " ".join(m_words),
                "pred": pred,
                "gold": ep.optimal_action,
                "correct": ok,
            })

    acc = float(hits) / max(1, len(episodes))
    msg_ppl = math.exp(min(20.0, msg_nll_sum / max(1, msg_tok_cnt))) if msg_tok_cnt > 0 else 1.0
    return {
        "accuracy": acc,
        "num_episodes": len(episodes),
        "msg_perplexity": msg_ppl,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# 2. Level-0 Hint Gate, Stage 1 (Listener Ladder), Stage 2 (Speaker), Stage 3 (RL)
# ---------------------------------------------------------------------------


def run_level0_hint_gate(
    model: BigBabyTalkModel,
    train_episodes: Sequence[MenagerieEpisode],
    eval_episodes: Sequence[MenagerieEpisode],
    *,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    batch_size: int = 16,
    lr: float = 1.5e-4,
    seed: int = 0,
    pass_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Section 4 Level-0 Hint Gate: check whether base model learns to follow exact Level-0 hints."""
    tok = model.tokenizer
    yes_id, no_id = resolve_yes_no_token_ids(tok, max_vocab_size=model.spec.V, allow_vocab_growth=False)
    runner = _make_runner(model, model.params, backend=backend, beta=0.0, alpha_sft=float(model.spec.L), seed=seed)

    pre_eval = evaluate_listener_on_episodes(model, runner.params, eval_episodes, hint_level=0)
    num_steps = (len(train_episodes) + batch_size - 1) // batch_size
    t0 = time.time()
    for st in range(num_steps):
        chunk = train_episodes[st * batch_size : (st + 1) * batch_size]
        rows = [
            (
                tok.encode(_format_listener_prompt(ep.listener_text, ep.oracle_hints[0])),
                [yes_id if ep.optimal_action == "yes" else no_id],
            )
            for ep in chunk
        ]
        batch, rec_alpha = _pack_sft_rows(model, runner.params, rows)
        runner.alpha_sft = rec_alpha
        _step_runner_capped(runner, batch, lr=lr)

    post_eval = evaluate_listener_on_episodes(model, runner.params, eval_episodes, hint_level=0)
    hints_off_eval = evaluate_listener_on_episodes(model, runner.params, eval_episodes, hint_level=4)
    return {
        "model": model.label,
        "arch": model.arch,
        "params": model.spec.param_count,
        "episodes": len(train_episodes),
        "wall_sec": round(time.time() - t0, 2),
        "pre_level0_accuracy": pre_eval["accuracy"],
        "post_level0_accuracy": post_eval["accuracy"],
        "post_hints_off_accuracy": hints_off_eval["accuracy"],
        "passed": post_eval["accuracy"] >= pass_threshold,
    }


def train_stage1_listener_ladder(
    model: BigBabyTalkModel,
    train_episodes: Sequence[MenagerieEpisode],
    val_episodes: Sequence[MenagerieEpisode],
    *,
    fade_mode: FadeMode = "mixed_earned",
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    batch_size: int = 16,
    lr: float = 1.5e-4,
    seed: int = 0,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """Stage 1 (Supervised Listener): train `Agent1` on Hint Ladder Levels `0..2` ONLY.

    Levels `3` and `4` are strictly held out for `A15` generalization testing!
    Logs both current-level accuracy and **hints-off (`Level 4`) accuracy** at every checkpoint
    per Section 7 (*"Promote on accuracy with hints off, and log that number at every level"*).
    """
    tok = model.tokenizer
    yes_id, no_id = resolve_yes_no_token_ids(tok, max_vocab_size=model.spec.V, allow_vocab_growth=False)
    runner = _make_runner(model, model.params, backend=backend, beta=0.0, alpha_sft=float(model.spec.L), seed=seed)
    rng = np.random.default_rng(seed + 101)

    num_steps = (len(train_episodes) + batch_size - 1) // batch_size
    eval_interval = max(1, num_steps // 3)
    current_level = 0
    ladder_log: List[Dict[str, Any]] = []

    for st in range(num_steps):
        chunk = train_episodes[st * batch_size : (st + 1) * batch_size]
        rows: List[Tuple[List[int], List[int]]] = []

        if fade_mode == "hard_fixed":
            # Hard fixed step switch across Levels 0 -> 1 -> 2 (Ablation A11)
            hard_lvl = min(2, (st * 3) // max(1, num_steps))
            for ep in chunk:
                rows.append((
                    tok.encode(_format_listener_prompt(ep.listener_text, ep.oracle_hints[hard_lvl])),
                    [yes_id if ep.optimal_action == "yes" else no_id],
                ))
            active_lvl = hard_lvl
        else:
            # Mixed fade with adjacent-level blending (70% current level, 30% next level in 0..2)
            active_lvl = current_level
            next_lvl = min(2, current_level + 1)
            for ep in chunk:
                use_lvl = active_lvl if rng.random() < 0.70 else next_lvl
                rows.append((
                    tok.encode(_format_listener_prompt(ep.listener_text, ep.oracle_hints[use_lvl])),
                    [yes_id if ep.optimal_action == "yes" else no_id],
                ))

        batch, rec_alpha = _pack_sft_rows(model, runner.params, rows)
        runner.alpha_sft = rec_alpha
        res = _step_runner_capped(runner, batch, lr=lr)

        if (st + 1) % eval_interval == 0 or (st + 1) == num_steps:
            ev_cur = evaluate_listener_on_episodes(
                model, runner.params, val_episodes[:80], hint_level=active_lvl
            )["accuracy"]
            ev_l2 = evaluate_listener_on_episodes(
                model, runner.params, val_episodes[:80], hint_level=2
            )["accuracy"]
            ev_off = evaluate_listener_on_episodes(
                model, runner.params, val_episodes[:80], hint_level=4
            )["accuracy"]
            ladder_log.append({
                "step": st + 1,
                "fade_mode": fade_mode,
                "active_level": active_lvl,
                "game_obj": res["game_obj"],
                "active_level_acc": ev_cur,
                "level2_subgoal_acc": ev_l2,
                "hints_off_level4_acc": ev_off,
            })
            # Earned promotion check: advance once active level clears >= 0.75 AND level-2/hints-off doesn't collapse
            if fade_mode == "mixed_earned" and current_level < 2 and ev_cur >= 0.75 and ev_off >= 0.45:
                current_level += 1

    return runner.params, ladder_log


def train_stage2_speaker_supervised(
    model: BigBabyTalkModel,
    train_episodes: Sequence[MenagerieEpisode],
    *,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    batch_size: int = 16,
    lr: float = 1.5e-4,
    seed: int = 0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Stage 2 (Supervised Speaker): train `Agent0` on `H` to emit the Level-2 subgoal in `SHARED_VOCAB_32`."""
    tok = model.tokenizer
    runner = _make_runner(model, model.params, backend=backend, beta=0.0, alpha_sft=float(model.spec.L), seed=seed + 200)

    num_steps = (len(train_episodes) + batch_size - 1) // batch_size
    t0 = time.time()
    last_obj = 0.0
    for st in range(num_steps):
        chunk = train_episodes[st * batch_size : (st + 1) * batch_size]
        rows = [
            (
                tok.encode(_format_speaker_prompt(ep.speaker_text)),
                tok.encode(" " + " ".join(ep.oracle_hints[2])),
            )
            for ep in chunk
        ]
        batch, rec_alpha = _pack_sft_rows(model, runner.params, rows)
        runner.alpha_sft = rec_alpha
        res = _step_runner_capped(runner, batch, lr=lr)
        last_obj = res["game_obj"]

    return runner.params, {
        "stage": "stage2_speaker_sft",
        "steps": num_steps,
        "episodes": len(train_episodes),
        "final_obj": last_obj,
        "wall_sec": round(time.time() - t0, 2),
    }


def train_stage3_speaker_rl(
    model: BigBabyTalkModel,
    stage2_speaker_params: Dict[str, np.ndarray],
    stage1_listener_params: Dict[str, np.ndarray],
    train_episodes: Sequence[MenagerieEpisode],
    *,
    allowed_vocab: Sequence[str] = SHARED_VOCAB_32,
    k_words: int = 2,
    kl_coef: float = 0.05,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    batch_size: int = 16,
    lr: float = 8e-5,
    seed: int = 0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Stage 3 (RL under `V` + Stage-2 KL Anchor): `Agent0` speaks freely in `allowed_vocab^k`.

    Set `kl_coef = 0.0` for Ablation `A7` (Anchor Off), or pass `stage2_speaker_params = model.params`
    and `stage1_listener_params = model.params` for Ablation `A10` (Ladder Off).
    """
    tok = model.tokenizer
    yes_id, no_id = resolve_yes_no_token_ids(tok, max_vocab_size=model.spec.V, allow_vocab_growth=False)
    L = model.spec.L
    pad_id = tok.pad_token_id

    ref_speaker_params = {k: v.copy() for k, v in stage2_speaker_params.items()}
    l_dec = _make_decoder_for_params(model, stage1_listener_params, dtype=np.float32)

    scale = float(L) / float(max(1, k_words))
    # When kl_coef <= 0 (Ablation A7 Anchor Off), rewrite the .sel AST directly via SelMutator
    # to excise `BETA * kl_tok(...)` from `fit` and `game_obj`!
    base_sel_name = "emergent_game_bpe.sel" if model.arch == "bpe_sel" else "emergent_game.sel"
    if kl_coef <= 0.0:
        from emergent_inference.sel_ablation import build_named_sel_ablation

        a7_mutant = build_named_sel_ablation(base_sel_name, "A7_anchor_off")
    else:
        a7_mutant = None
    runner = _make_runner(
        model,
        stage2_speaker_params,
        backend=backend,
        beta=kl_coef * scale,
        alpha_sft=1.0,
        seed=seed + 300,
        sel_source=a7_mutant.source if a7_mutant is not None else None,
    )
    rng = np.random.default_rng(seed + 303)
    baseline = 0.5
    num_steps = (len(train_episodes) + batch_size - 1) // batch_size
    t0 = time.time()
    train_rewards: List[float] = []

    for st in range(num_steps):
        chunk = train_episodes[st * batch_size : (st + 1) * batch_size]
        s_dec = _make_decoder_for_params(model, runner.params, dtype=np.float32)

        n = len(chunk)
        Xtr = np.full((n, L), pad_id, dtype=np.int32)
        Ytr = np.full((n, L), pad_id, dtype=np.int32)
        MsgMask = np.zeros((n, L), dtype=np.float64)
        Zero = np.zeros((n, L), dtype=np.float64)
        Adv = np.zeros((n, L), dtype=np.float64)

        step_rews: List[float] = []
        for r_i, ep in enumerate(chunk):
            m_words, m_tids = generate_vocab_restricted_message(
                model,
                s_dec,
                ep.speaker_text,
                allowed_vocab=allowed_vocab,
                k_words=k_words,
                do_sample=True,
                temperature=1.0,
                rng=rng,
            )
            # Score listener's probability on exact gold answer token (`split_ce_prob` dense payoff)
            l_prompt = tok.encode(_format_listener_prompt(ep.listener_text, m_words))[-L:]
            l_logits = l_dec.prefill(l_prompt)
            pair = np.array([float(l_logits[yes_id]), float(l_logits[no_id])], dtype=np.float64)
            ex = np.exp(pair - np.max(pair))
            probs = ex / np.sum(ex)
            gold_prob = float(probs[0]) if ep.optimal_action == "yes" else float(probs[1])
            step_rews.append(gold_prob)

            sp_ids = tok.encode(_format_speaker_prompt(ep.speaker_text))
            raw = sp_ids + list(m_tids)
            raw_msg_pos = list(range(len(sp_ids) - 1, len(sp_ids) - 1 + len(m_tids)))
            full, drop = _fit_tokens_to_window(raw, L)
            usable = min(L, len(full) - 1)
            Xtr[r_i, :usable] = full[:usable]
            Ytr[r_i, :usable] = full[1 : usable + 1]
            adv_scaled = (gold_prob - baseline) * scale
            for pos in raw_msg_pos:
                adj = pos - drop
                if 0 <= adj < usable:
                    MsgMask[r_i, adj] = 1.0
                    Adv[r_i, adj] = adv_scaled

        mean_r = float(np.mean(step_rews)) if step_rews else baseline
        baseline = 0.85 * baseline + 0.15 * mean_r
        train_rewards.append(mean_r)

        OldNLL = _token_nll_for_params(model, runner.params, Xtr, Ytr, dtype=np.float32).astype(np.float64)
        RefNLL = (
            _token_nll_for_params(model, ref_speaker_params, Xtr, Ytr, dtype=np.float32).astype(np.float64)
            if kl_coef > 0.0
            else OldNLL.copy()
        )
        batch = SelGameBatch(
            Xtr=Xtr,
            Ytr=Ytr,
            OldNLL=OldNLL,
            RefNLL=RefNLL,
            Adv=Adv,
            MsgMask=MsgMask,
            AnsMask=Zero.copy(),
            SftMask=Zero.copy(),
        )
        _step_runner_capped(runner, batch, lr=lr)

    return runner.params, {
        "stage": "stage3_speaker_rl",
        "kl_coef": kl_coef,
        "sel_mutant_id": a7_mutant.id if a7_mutant is not None else "canonical",
        "steps": num_steps,
        "episodes": len(train_episodes),
        "tail_mean_reward": float(np.mean(train_rewards[-min(5, len(train_rewards)) :])) if train_rewards else 0.0,
        "wall_sec": round(time.time() - t0, 2),
    }


def train_full_info_supervised_twin(
    model: BigBabyTalkModel,
    train_episodes: Sequence[MenagerieEpisode],
    *,
    with_trace: bool = False,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    batch_size: int = 16,
    lr: float = 1.5e-4,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Train `A2` / `A9-direct` (`with_trace=False`) or `A9-trace` (`with_trace=True`) on full premises."""
    tok = model.tokenizer
    yes_id, no_id = resolve_yes_no_token_ids(tok, max_vocab_size=model.spec.V, allow_vocab_growth=False)
    runner = _make_runner(model, model.params, backend=backend, beta=0.0, alpha_sft=float(model.spec.L), seed=seed + 400)
    ans_cue = tok.encode("\nAnswer:")

    num_steps = (len(train_episodes) + batch_size - 1) // batch_size
    for st in range(num_steps):
        chunk = train_episodes[st * batch_size : (st + 1) * batch_size]
        rows: List[Tuple[List[int], List[int]]] = []
        for ep in chunk:
            ans_tok = yes_id if ep.optimal_action == "yes" else no_id
            if not with_trace:
                rows.append((tok.encode(f"{ep.full_info_text}\nAnswer:"), [ans_tok]))
            else:
                tr = str(ep.metadata.get("derivation_text", "")).strip()
                p_ids = tok.encode(f"{ep.full_info_text}\nNotes:")
                tr_ids = tok.encode(" " + tr)[:40] if tr else []
                rows.append((p_ids, tr_ids + ans_cue + [ans_tok]))
        batch, rec_alpha = _pack_sft_rows(model, runner.params, rows)
        runner.alpha_sft = rec_alpha
        _step_runner_capped(runner, batch, lr=lr)

    return runner.params


# ---------------------------------------------------------------------------
# 3. Full Section 8 Steps 2–4 Game-1 Ablation Suite & Markdown Report Writer
# ---------------------------------------------------------------------------


def _load_locked_logic_eval_episodes(repo_root: Path, max_per_set: Optional[int] = None) -> Dict[str, List[MenagerieEpisode]]:
    eval_dir = repo_root / "data" / "eval"
    sets: Dict[str, List[MenagerieEpisode]] = {}
    for sname in ("in_distribution", "deeper", "reworded"):
        items = load_eval_set(eval_dir / f"{sname}.jsonl")
        eps = [wrap_split_logic_episode(it.split_problem) for it in items if it.split_problem is not None]
        if max_per_set is not None:
            eps = eps[:max_per_set]
        sets[sname] = eps
    return sets


def run_game1_ladder_ablations(
    repo_root: Path,
    models: Sequence[BigBabyTalkModel],
    *,
    episodes: int = 320,
    batch_size: int = 16,
    train_depths: Tuple[int, ...] = (1, 2),
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    eval_limit: Optional[int] = 150,
    cross_game_risc_vocab: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Execute Section 8 Steps 2–4 on Game 1 across all specified `bigbabytalk` checkpoints."""
    eval_sets = _load_locked_logic_eval_episodes(repo_root, max_per_set=eval_limit)
    in_dist_eps = eval_sets["in_distribution"]
    deeper_eps = eval_sets["deeper"]
    reworded_eps = eval_sets["reworded"]

    out: Dict[str, Any] = {
        "episodes_per_stage": episodes,
        "batch_size": batch_size,
        "train_depths_A15": list(train_depths),
        "eval_counts": {k: len(v) for k, v in eval_sets.items()},
        "models": {},
    }

    for mdl in models:
        print(f"\n=== [Menagerie Game 1] Starting {mdl.label} ({mdl.arch}, {mdl.spec.param_count:,} params, L={mdl.spec.L}) ===", flush=True)
        tok_counter = lambda s: len(mdl.tokenizer.encode(s))
        # Compact min_premise_tokens when L <= 128 so half-premises + hint fit inside native L=128 window
        min_prem = 48 if mdl.spec.L <= 128 else 80

        probs_seed0 = build_curriculum_problem_stream(
            seed=0, total_episodes=episodes, depths=train_depths, token_counter=tok_counter, min_premise_tokens=min_prem
        )
        probs_seed1 = build_curriculum_problem_stream(
            seed=1, total_episodes=episodes, depths=train_depths, token_counter=tok_counter, min_premise_tokens=min_prem
        )
        train_eps_s0 = [wrap_split_logic_episode(p) for p in probs_seed0]
        train_eps_s1 = [wrap_split_logic_episode(p) for p in probs_seed1]

        # 0. Level-0 Hint Gate (Section 4: base model must pass Level-0 hint check first!)
        lvl0_episodes = min(160, len(train_eps_s0))
        lvl0_gate = run_level0_hint_gate(
            mdl,
            train_eps_s0[:lvl0_episodes],
            in_dist_eps,
            backend=backend,
            batch_size=batch_size,
            seed=0,
        )
        print(
            f"  [Level-0 Gate | {mdl.label}] pre={lvl0_gate['pre_level0_accuracy']:.3f} -> "
            f"post={lvl0_gate['post_level0_accuracy']:.3f} (passed={lvl0_gate['passed']})",
            flush=True,
        )

        # A1: Channel off (floor)
        a1_in = evaluate_listener_on_episodes(mdl, mdl.params, in_dist_eps, hint_level=4)["accuracy"]
        a1_deep = evaluate_listener_on_episodes(mdl, mdl.params, deeper_eps, hint_level=4)["accuracy"]

        # Stage 1 (Listener on Levels 0..2, mixed fade + earned promotion) on Seed 0 AND Seed 1 (for A6 fresh partner!)
        print(f"  [Stage 1 | {mdl.label}] Training mixed-fade listener (seed 0 & fresh-partner seed 1)...", flush=True)
        s1_listener_s0, s1_log_mixed = train_stage1_listener_ladder(
            mdl, train_eps_s0, in_dist_eps, fade_mode="mixed_earned", backend=backend, batch_size=batch_size, seed=0
        )
        s1_listener_s1, _ = train_stage1_listener_ladder(
            mdl, train_eps_s1, in_dist_eps, fade_mode="mixed_earned", backend=backend, batch_size=batch_size, seed=1
        )

        # A11: Hard fixed fade schedule listener (seed 0)
        print(f"  [A11 Hard Fade | {mdl.label}] Training hard-switch listener...", flush=True)
        s1_listener_hard, s1_log_hard = train_stage1_listener_ladder(
            mdl, train_eps_s0, in_dist_eps, fade_mode="hard_fixed", backend=backend, batch_size=batch_size, seed=0
        )

        # Stage 2: Supervised speaker on H -> Level-2 subgoal in SHARED_VOCAB_32
        print(f"  [Stage 2 | {mdl.label}] Training supervised speaker on hidden half H...", flush=True)
        s2_speaker_s0, s2_meta = train_stage2_speaker_supervised(
            mdl, train_eps_s0, backend=backend, batch_size=batch_size, seed=0
        )

        # Stage 3: RL speaker anchored to Stage 2 (kl_coef = 0.05)
        print(f"  [Stage 3 RL | {mdl.label}] Training anchored RL speaker (beta=0.05)...", flush=True)
        s3_speaker_kl, s3_kl_meta = train_stage3_speaker_rl(
            mdl, s2_speaker_s0, s1_listener_s0, train_eps_s0, kl_coef=0.05, backend=backend, batch_size=batch_size, seed=0
        )

        # A7: Anchor off (Stage 3 RL with kl_coef = 0.0)
        print(f"  [A7 Anchor Off | {mdl.label}] Training unanchored RL speaker (beta=0.0)...", flush=True)
        s3_speaker_free, s3_free_meta = train_stage3_speaker_rl(
            mdl, s2_speaker_s0, s1_listener_s0, train_eps_s0, kl_coef=0.0, backend=backend, batch_size=batch_size, seed=0
        )

        # A10: Ladder off (cold-start Level 4 RL from base checkpoint without Stages 1-2)
        print(f"  [A10 Ladder Off | {mdl.label}] Training cold-start Level-4 RL...", flush=True)
        a10_speaker, a10_meta = train_stage3_speaker_rl(
            mdl, mdl.params, mdl.params, train_eps_s0, kl_coef=0.05, backend=backend, batch_size=batch_size, seed=0
        )

        # A9 / A2: Supervised full-information twins (`A9-direct` = A2 ceiling at equal budget, plus `A9-trace`)
        print(f"  [A9 Supervised Twins | {mdl.label}] Training A9-direct (A2) and A9-trace...", flush=True)
        a9_direct_params = train_full_info_supervised_twin(
            mdl, train_eps_s0, with_trace=False, backend=backend, batch_size=batch_size, seed=0
        )
        a9_trace_params = train_full_info_supervised_twin(
            mdl, train_eps_s0, with_trace=True, backend=backend, batch_size=batch_size, seed=0
        )

        # Score all held-out levels & sets (A15: Levels 3 & 4, in_distribution, deeper, reworded)
        s1_lvl2_in = evaluate_listener_on_episodes(mdl, s1_listener_s0, in_dist_eps, hint_level=2)["accuracy"]
        s1_lvl3_held_in = evaluate_listener_on_episodes(mdl, s1_listener_s0, in_dist_eps, hint_level=3)["accuracy"]
        s1_lvl3_held_deep = evaluate_listener_on_episodes(mdl, s1_listener_s0, deeper_eps, hint_level=3)["accuracy"]

        # A8: Game off, hints kept (Stage 1 listener evaluated at Level 4 without partner speaker, plus solo full-info)
        a8_lvl4_in = evaluate_listener_on_episodes(mdl, s1_listener_s0, in_dist_eps, hint_level=4)["accuracy"]
        a8_lvl4_deep = evaluate_listener_on_episodes(mdl, s1_listener_s0, deeper_eps, hint_level=4)["accuracy"]
        a8_solo_deep = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, deeper_eps, full_info_direct=True
        )["accuracy"]

        # Stage 1+2 (Supervised Game, Level 4 live Agent0 -> Agent1)
        s12_in = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, in_dist_eps, hint_level=4, speaker_params=s2_speaker_s0, frozen_base_params=mdl.params
        )
        s12_deep = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, deeper_eps, hint_level=4, speaker_params=s2_speaker_s0, frozen_base_params=mdl.params
        )
        s12_rew = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, reworded_eps, hint_level=4, speaker_params=s2_speaker_s0, frozen_base_params=mdl.params
        )

        # Stage 3 Anchored RL (Level 4 live Agent0 -> Agent1)
        s3_in = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, in_dist_eps, hint_level=4, speaker_params=s3_speaker_kl, frozen_base_params=mdl.params
        )
        s3_deep = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, deeper_eps, hint_level=4, speaker_params=s3_speaker_kl, frozen_base_params=mdl.params
        )
        s3_rew = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, reworded_eps, hint_level=4, speaker_params=s3_speaker_kl, frozen_base_params=mdl.params
        )

        # A3: Message shuffle on Stage 3
        a3_shuf_in = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, in_dist_eps, hint_level=4, speaker_params=s3_speaker_kl, shuffle_messages=True
        )["accuracy"]
        a3_shuf_deep = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, deeper_eps, hint_level=4, speaker_params=s3_speaker_kl, shuffle_messages=True
        )["accuracy"]

        # A6: Fresh partner (Stage-3 speaker seed 0 + Stage-1 listener seed 1)
        a6_fresh_in = evaluate_listener_on_episodes(
            mdl, s1_listener_s1, in_dist_eps, hint_level=4, speaker_params=s3_speaker_kl
        )["accuracy"]
        a6_fresh_deep = evaluate_listener_on_episodes(
            mdl, s1_listener_s1, deeper_eps, hint_level=4, speaker_params=s3_speaker_kl
        )["accuracy"]

        # A7: Unanchored Stage 3 (`beta = 0`) + its Fresh-Partner check
        a7_in = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, in_dist_eps, hint_level=4, speaker_params=s3_speaker_free, frozen_base_params=mdl.params
        )
        a7_deep = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, deeper_eps, hint_level=4, speaker_params=s3_speaker_free, frozen_base_params=mdl.params
        )
        a7_fresh_in = evaluate_listener_on_episodes(
            mdl, s1_listener_s1, in_dist_eps, hint_level=4, speaker_params=s3_speaker_free
        )["accuracy"]

        # A9-direct (A2 equal-budget full-info) & A9-trace
        a9_dir_in = evaluate_listener_on_episodes(mdl, a9_direct_params, in_dist_eps, full_info_direct=True)["accuracy"]
        a9_dir_deep = evaluate_listener_on_episodes(mdl, a9_direct_params, deeper_eps, full_info_direct=True)["accuracy"]
        a9_dir_rew = evaluate_listener_on_episodes(mdl, a9_direct_params, reworded_eps, full_info_direct=True)["accuracy"]
        a9_tr_in = evaluate_listener_on_episodes(mdl, a9_trace_params, in_dist_eps, full_info_direct=True)["accuracy"]
        a9_tr_deep = evaluate_listener_on_episodes(mdl, a9_trace_params, deeper_eps, full_info_direct=True)["accuracy"]

        # A10: Ladder off
        a10_in = evaluate_listener_on_episodes(
            mdl, mdl.params, in_dist_eps, hint_level=4, speaker_params=a10_speaker
        )["accuracy"]
        a10_deep = evaluate_listener_on_episodes(
            mdl, mdl.params, deeper_eps, hint_level=4, speaker_params=a10_speaker
        )["accuracy"]

        # A11: Hard fade paired with Stage-2 speaker on Level 4 & hints-off collapse check
        a11_hard_lvl4_in = evaluate_listener_on_episodes(
            mdl, s1_listener_hard, in_dist_eps, hint_level=4, speaker_params=s2_speaker_s0
        )["accuracy"]
        a11_hard_lvl4_deep = evaluate_listener_on_episodes(
            mdl, s1_listener_hard, deeper_eps, hint_level=4, speaker_params=s2_speaker_s0
        )["accuracy"]

        # A12: Listener lobotomy on Stage 3
        a12_lob_in = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, in_dist_eps, hint_level=4, speaker_params=s3_speaker_kl, lobotomize_listener=True
        )["accuracy"]

        # Solo accuracy of each agent after training (full premises in view)
        solo_listener_deep = a8_solo_deep
        solo_speaker_deep = evaluate_listener_on_episodes(
            mdl, s3_speaker_kl, deeper_eps, full_info_direct=True
        )["accuracy"]

        # A16: Cross-game vocabulary transfer (if Games 2 & 3 pruned vocab provided)
        a16_transfer_in = None
        if cross_game_risc_vocab:
            a16_transfer_in = evaluate_listener_on_episodes(
                mdl,
                s1_listener_s0,
                in_dist_eps,
                hint_level=4,
                speaker_params=s3_speaker_kl,
                allowed_vocab=cross_game_risc_vocab,
            )["accuracy"]

        # A5 on Game 1: Per-word deletion across SHARED_VOCAB_32 on Stage-3 Level 4 (`in_distribution[:80]`)
        sub_a5_eps = in_dist_eps[: min(80, len(in_dist_eps))]
        base_g1_a5 = evaluate_listener_on_episodes(
            mdl, s1_listener_s0, sub_a5_eps, hint_level=4, speaker_params=s3_speaker_kl
        )["accuracy"]
        g1_word_uplift: Dict[str, float] = {}
        for w in SHARED_VOCAB_32:
            red_v = [x for x in SHARED_VOCAB_32 if x != w]
            acc_minus_w = evaluate_listener_on_episodes(
                mdl, s1_listener_s0, sub_a5_eps, hint_level=4, speaker_params=s3_speaker_kl, allowed_vocab=red_v
            )["accuracy"]
            g1_word_uplift[w] = round(base_g1_a5 - acc_minus_w, 4)

        ceil_ref_in = max(a9_dir_in, s3_in["accuracy"], s12_in["accuracy"], 0.55)
        ceil_ref_deep = max(a9_dir_deep, s3_deep["accuracy"], s12_deep["accuracy"], 0.55)

        out["models"][mdl.label] = {
            "arch": mdl.arch,
            "params": mdl.spec.param_count,
            "context_L": mdl.spec.L,
            "level0_gate": lvl0_gate,
            "stage1_mixed_fade_log": s1_log_mixed,
            "A11_hard_fade_log": s1_log_hard,
            "stage2_meta": s2_meta,
            "stage3_kl_meta": s3_kl_meta,
            "A7_free_meta": s3_free_meta,
            "A10_ladder_off_meta": a10_meta,
            "ablations": {
                "A1_channel_off": {"in_distribution": a1_in, "deeper": a1_deep},
                "A2_A9_direct_full_info": {
                    "in_distribution": a9_dir_in,
                    "deeper": a9_dir_deep,
                    "reworded": a9_dir_rew,
                },
                "A9_trace_full_info": {"in_distribution": a9_tr_in, "deeper": a9_tr_deep},
                "A8_game_off_hints_kept": {
                    "level4_in_distribution": a8_lvl4_in,
                    "level4_deeper": a8_lvl4_deep,
                    "solo_full_info_deeper": a8_solo_deep,
                },
                "Stage1_2_supervised_game": {
                    "level2_in_distribution": s1_lvl2_in,
                    "A15_heldout_level3_in_distribution": s1_lvl3_held_in,
                    "A15_heldout_level3_deeper": s1_lvl3_held_deep,
                    "A15_heldout_level4_in_distribution": s12_in["accuracy"],
                    "A15_heldout_level4_deeper": s12_deep["accuracy"],
                    "A15_heldout_level4_reworded": s12_rew["accuracy"],
                    "msg_perplexity": s12_in["msg_perplexity"],
                },
                "Stage3_RL_anchored": {
                    "level4_in_distribution": s3_in["accuracy"],
                    "level4_deeper": s3_deep["accuracy"],
                    "level4_reworded": s3_rew["accuracy"],
                    "gap_closed_in_distribution": gap_closed(s3_in["accuracy"], a1_in, ceil_ref_in),
                    "gap_closed_deeper": gap_closed(s3_deep["accuracy"], a1_deep, ceil_ref_deep),
                    "msg_perplexity": s3_in["msg_perplexity"],
                    "solo_listener_deeper": solo_listener_deep,
                    "solo_speaker_deeper": solo_speaker_deep,
                    "samples": s3_deep["samples"],
                },
                "A3_message_shuffle": {"in_distribution": a3_shuf_in, "deeper": a3_shuf_deep},
                "A6_fresh_partner": {
                    "in_distribution": a6_fresh_in,
                    "deeper": a6_fresh_deep,
                    "fresh_partner_drop_in_dist": round(s3_in["accuracy"] - a6_fresh_in, 4),
                    "fresh_partner_drop_deeper": round(s3_deep["accuracy"] - a6_fresh_deep, 4),
                },
                "A7_anchor_off_RL": {
                    "level4_in_distribution": a7_in["accuracy"],
                    "level4_deeper": a7_deep["accuracy"],
                    "fresh_partner_in_distribution": a7_fresh_in,
                    "fresh_partner_drop_in_dist": round(a7_in["accuracy"] - a7_fresh_in, 4),
                    "msg_perplexity": a7_in["msg_perplexity"],
                },
                "A10_ladder_off_RL": {"in_distribution": a10_in, "deeper": a10_deep},
                "A11_hard_fade_schedule": {
                    "level4_in_distribution": a11_hard_lvl4_in,
                    "level4_deeper": a11_hard_lvl4_deep,
                },
                "A12_listener_lobotomy": {"in_distribution": a12_lob_in},
                "A16_cross_game_vocab_transfer": {"in_distribution": a16_transfer_in},
                "A5_per_word_uplift_game1": g1_word_uplift,
            },
        }

    return out


def write_menagerie_results_markdown(
    out_md_path: Path,
    step1_report: Dict[str, Any],
    game1_report: Dict[str, Any],
) -> None:
    """Write a prose-first narrative summary of Section 8 Steps 1–4 ablations."""
    lines: List[str] = [
        "# Menagerie Signalling-Game Ablation Results (`bigbabytalk` + `sel2metal`)",
        "",
        "This report summarizes live runs on Apple Silicon Metal (`--backend metal-f32`) following",
        "[docs/MENAGERIE.md](MENAGERIE.md) across our from-scratch `bigbabytalk` checkpoints.",
        "",
        "## 1. Admission Gates, `SEL` Channel Ceilings, and Prompted Games 2 & 3",
        "",
    ]
    for gname, gdata in step1_report.get("games", {}).items():
        ag = gdata["admission_gates"]
        sc = gdata["sel_encoder_ceiling"]
        lines.append(
            f"On **`{gname}`**, all four admission gates {'passed' if ag['admitted'] else 'failed'}: "
            f"the channel-off floor sat at `{ag['floor_payoff']*100:.1f}%` against a `{ag['ceiling_payoff']*100:.1f}%` "
            f"full-information ceiling, hidden-state entropy was `{ag['hidden_entropy_bits']:.1f}` bits, "
            f"lobotomizing the listener's local state (`A12`) capped accuracy at `{ag['lobotomized_ceiling_payoff']*100:.1f}%`, "
            f"and bag-of-words logistic regression on the listener's view scored `{ag['bow_listener_accuracy']*100:.1f}%`. "
            f"Solving `src/models/menagerie_encoder.sel` via `sel2metal` traced an information-theoretic ceiling of "
            f"`{sc['1']['hard_deterministic_payoff']*100:.1f}%` at 0 bits ($M=1$), "
            f"`{sc['2']['hard_deterministic_payoff']*100:.1f}%` at 1 bit ($M=2$), "
            f"`{sc['4']['hard_deterministic_payoff']*100:.1f}%` at 2 bits ($M=4$), and "
            f"`{sc['8']['hard_deterministic_payoff']*100:.1f}%` at 3 bits ($M=8$)."
        )
        lines.append("")
        for mname, mr in gdata["models"].items():
            bs = mr["A4_budget_sweep"]
            lines.append(
                f"With zero weight updates on `{gname}`, **`{mname}`** moved from `{bs['0']['payoff']*100:.1f}%` "
                f"with the channel off (`A1`, $k=0$) to `{bs['1']['payoff']*100:.1f}%` at $k=1$, "
                f"`{bs['2']['payoff']*100:.1f}%` at $k=2$, and `{bs['3']['payoff']*100:.1f}%` at $k=3$ "
                f"(closing `{bs['3']['gap_closed']*100:.1f}%` of the gap), while collapsing to "
                f"`{mr['A3_message_shuffle_payoff']*100:.1f}%` under message shuffle (`A3`) and "
                f"`{mr['A12_listener_lobotomy_payoff']*100:.1f}%` under listener lobotomy (`A12`)."
            )
            lines.append("")

    lines.extend([
        "## 2. Animal 1 (Split-Premise Logic) Hint Ladder & Claim A Knockouts",
        "",
        f"Each model trained for `{game1_report.get('episodes_per_stage')}` episodes per stage on shallow depths "
        f"`{game1_report.get('train_depths_A15')}` using Hint Ladder Levels `0–2` only, and was tested on held-out "
        "Level 3 (`not one` / `not two`), held-out Level 4 (oracle silent, live `Agent0 -> Agent1` dialogue), "
        "locked `deeper.jsonl` (`depths 4–5`), and locked `reworded.jsonl`.",
        "",
    ])
    for mname, md in game1_report.get("models", {}).items():
        g0 = md["level0_gate"]
        ab = md["ablations"]
        s12 = ab["Stage1_2_supervised_game"]
        s3 = ab["Stage3_RL_anchored"]
        a6 = ab["A6_fresh_partner"]
        a7 = ab["A7_anchor_off_RL"]
        lines.append(
            f"**`{mname}`** ({md['params']:,} weights, $L={md['context_L']}$) "
            f"{'passed' if g0['passed'] else 'failed'} the Level-0 hint check (`{g0['pre_level0_accuracy']*100:.1f}%` "
            f"to `{g0['post_level0_accuracy']*100:.1f}%`). Its channel-off floor (`A1`) sat at "
            f"`{ab['A1_channel_off']['in_distribution']*100:.1f}%` in-distribution (`{ab['A1_channel_off']['deeper']*100:.1f}%` on `deeper`). "
            f"In the supervised two-agent ladder (Stages 1+2), held-out Level-3 accuracy reached "
            f"`{s12['A15_heldout_level3_in_distribution']*100:.1f}%` (`{s12['A15_heldout_level3_deeper']*100:.1f}%` on `deeper`), "
            f"and held-out Level-4 live dialogue reached `{s12['A15_heldout_level4_in_distribution']*100:.1f}%` in-distribution, "
            f"`{s12['A15_heldout_level4_deeper']*100:.1f}%` on `deeper`, and `{s12['A15_heldout_level4_reworded']*100:.1f}%` on `reworded`. "
            f"After Stage-3 anchored RL, Level-4 accuracy stood at **`{s3['level4_in_distribution']*100:.1f}%`** in-distribution, "
            f"**`{s3['level4_deeper']*100:.1f}%`** on `deeper` (`{s3['gap_closed_deeper']*100:.1f}%` gap closed), and "
            f"**`{s3['level4_reworded']*100:.1f}%`** on `reworded` (frozen-model message perplexity `{s3['msg_perplexity']:.2f}`)."
        )
        lines.append("")
        lines.append(
            f"Against the Claim A controls on `{mname}`, keeping the hints while turning off the partner speaker (`A8`) "
            f"scored `{ab['A8_game_off_hints_kept']['level4_in_distribution']*100:.1f}%` in-distribution and "
            f"`{ab['A8_game_off_hints_kept']['level4_deeper']*100:.1f}%` on `deeper` at Level 4; direct full-information "
            f"supervision (`A9-direct`) scored `{ab['A2_A9_direct_full_info']['in_distribution']*100:.1f}%` in-distribution "
            f"and `{ab['A2_A9_direct_full_info']['deeper']*100:.1f}%` on `deeper`; and trace supervision (`A9-trace`) "
            f"scored `{ab['A9_trace_full_info']['in_distribution']*100:.1f}%` and `{ab['A9_trace_full_info']['deeper']*100:.1f}%`. "
            f"Shuffling Stage-3 messages (`A3`) moved in-distribution accuracy to `{ab['A3_message_shuffle']['in_distribution']*100:.1f}%`; "
            f"swapping in an independently trained fresh listener (`A6`) scored `{a6['in_distribution']*100:.1f}%` "
            f"(`{a6['fresh_partner_drop_in_dist']*100:+.1f}` points drop); removing the KL anchor (`A7`) gave "
            f"`{a7['level4_in_distribution']*100:.1f}%` with message perplexity `{a7['msg_perplexity']:.2f}`; "
            f"starting cold without the ladder (`A10`) scored `{ab['A10_ladder_off_RL']['in_distribution']*100:.1f}%`; "
            f"hard step-boundary fading (`A11`) scored `{ab['A11_hard_fade_schedule']['level4_deeper']*100:.1f}%` on `deeper`; "
            f"and lobotomizing the listener's premises (`A12`) returned `{ab['A12_listener_lobotomy']['in_distribution']*100:.1f}%`."
        )
        lines.append("")

    lines.extend([
        "## 3. Claim B — Cross-Game Word Survival (`A5`) Across Animals 1, 2, and 3",
        "",
    ])
    for mname in game1_report.get("models", {}):
        g1_up = game1_report["models"][mname]["ablations"]["A5_per_word_uplift_game1"]
        g2_up = step1_report["games"]["grid_map"]["models"].get(mname, {}).get("A5_per_word_uplift", {})
        g3_up = step1_report["games"]["referential_objects"]["models"].get(mname, {}).get("A5_per_word_uplift", {})
        multi_words: List[str] = []
        padding_status: List[str] = []
        for w in SHARED_VOCAB_32:
            u1, u2, u3 = g1_up.get(w, 0.0), g2_up.get(w, 0.0), g3_up.get(w, 0.0)
            cnt = int(u1 >= 0.005) + int(u2 >= 0.005) + int(u3 >= 0.005)
            if cnt >= 2:
                multi_words.append(f"`{w}` (G1 `{u1:+.3f}`, G2 `{u2:+.3f}`, G3 `{u3:+.3f}`)")
        for pw in ("very", "just", "soon", "well"):
            u1, u2, u3 = g1_up.get(pw, 0.0), g2_up.get(pw, 0.0), g3_up.get(pw, 0.0)
            padding_status.append(f"`{pw}` (`{u1:+.3f}` / `{u2:+.3f}` / `{u3:+.3f}`)")
        lines.append(
            f"Across all three games on **`{mname}`**, `{len(multi_words)}` words cost at least `0.5` points of payoff "
            f"when deleted in two or more games: "
            + (", ".join(multi_words) if multi_words else "none crossed the two-game threshold yet")
            + f". Meanwhile, the four deliberate padding words showed deltas of {', '.join(padding_status)}."
        )
        lines.append("")

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
