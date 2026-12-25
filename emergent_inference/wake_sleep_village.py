"""Wake-Sleep Context Distillation (`src/models/dream_bpe.sel`), Finger-Counting OOD Arithmetic,
Cooperative Open-World Village with Organic Vocabulary Ratcheting, and 2-Rung Operational Theory of Mind.

Implements three linked empirical studies on our unified persistent Twin Kids (`Lily` & `Sam`):
  1. **Experiment 1 — Cracking `0.0%` OOD Addition (`A15`) via Finger-Counting + Pure-SEL Dream Distillation**:
     Tests whether finger-indexed counting scratchpads (`" five -> one:six -> two:seven -> three:eight"`)
     generalize zero-shot across the 5 withheld `5x5` Latin-transversal `(x, y)` pairs (`{(1,4),(2,2),(3,5),(4,1),(5,3)}`),
     and whether `src/models/dream_bpe.sel` distills unlabelled daytime finger-counting into fast 1-token
     zero-scratchpad intuition (`Answer: eight`) with **zero oracle labels on the unseen pairs** (plus
     `SelMutator` `dream_no_replay` knockout measuring catastrophic identity forgetting without replay).
  2. **Experiment 2 — Cooperative Open-World Village + Organic Vocabulary Ratcheting (`Days 0 -> 3`)**:
     Places `Lily` and `Sam` in a 4-room asymmetric village (`Orchard, Shed, Well, Kitchen`) with 8 craft
     items absent from `SHARED_VOCAB_48` (`key, door, apple, water, fire, wood, rope, bell`) mixed against
     8 TinyStories distractor words (`pillow, ribbon, shiny, cloud, smile, song, magic, soft`). Each sunset,
     an automated `A5` marginal-payoff gate promotes ONLY words that earn real quest uplift into `V_{t+1}`,
     followed by nightly `dream_bpe.sel` context distillation.
  3. **Experiment 3 — Cracking *Honest Brain, Traitor Brain* (`Animal 6` Operational Theory of Mind)**:
     Tests a 2-rung epistemic scratchpad (`Think: truth is <honest_name>; ... -> Answer: <move>`) + `dream_bpe.sel`
     distillation across unseen maps, 8 completely unseen speaker names (`A15`), and the causal lantern-hidden
     knockout (`A12` -> theoretical `50.0%` blind-trust limit).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from emergent_inference.evaluation import _seeded_derangement
from emergent_inference.ladder_ablation import (
    _fit_tokens_to_window,
    _format_listener_prompt,
    _format_speaker_prompt,
    _make_decoder_for_params,
    _make_runner,
    _pack_sft_rows,
    generate_vocab_restricted_message,
)
from emergent_inference.menagerie import (
    GRID_ACTIONS,
    REPO_ROOT,
    BigBabyTalkModel,
    BpeSelKVCacheDecoder,
    MenagerieEpisode,
    SelBpeSpec,
    gap_closed,
    load_bigbabytalk_model,
    token_nll_bpe_sel_numpy,
    verify_game_admission_gates,
)
from emergent_inference.menagerie_push import (
    audit_honest_traitor_shortcuts,
    generate_honest_traitor_episode,
)
from emergent_inference.sel_ablation import build_named_sel_ablation
from emergent_inference.sel_stream import find_sel2metal_binary
from emergent_inference.twin_kids import (
    HELDOUT_MATH_PAIRS,
    INT_TO_WORD,
    NUMBER_WORDS,
    PRONOUN_MATH_VOCAB_18,
    SHARED_VOCAB_48,
    KidName,
    build_self_identity_sft_rows,
    evaluate_weight_baked_self_identity,
    generate_split_math_episode,
    other_kid,
    score_candidate_answers,
)

DREAM_BPE_SEL = REPO_ROOT / "src" / "models" / "dream_bpe.sel"

VILLAGE_ROOMS: Tuple[str, ...] = ("orchard", "shed", "well", "kitchen")
VILLAGE_USEFUL_WORDS: Tuple[str, ...] = ("key", "door", "apple", "water", "fire", "wood", "rope", "bell")
VILLAGE_DISTRACTOR_WORDS: Tuple[str, ...] = ("pillow", "ribbon", "shiny", "cloud", "smile", "song", "magic", "soft")
VILLAGE_EXPLORER_POOL_16: Tuple[str, ...] = (
    "pillow", "key", "ribbon", "door", "shiny", "apple", "cloud", "water",
    "smile", "fire", "song", "wood", "magic", "rope", "soft", "bell",
)


# ---------------------------------------------------------------------------
# Pure-SEL Dream Context-Distillation Runner (`src/models/dream_bpe.sel`)
# ---------------------------------------------------------------------------


@dataclass
class SelDreamBatch:
    Xtr: np.ndarray
    Ytr: np.ndarray
    RefNLL: np.ndarray
    DMask: np.ndarray
    DConf: np.ndarray
    SftMask: np.ndarray


class Sel2MetalDreamBpeRunner:
    """Executes `src/models/dream_bpe.sel` (or `SelMutator` AST mutants) on Apple Silicon Metal via `sel2metal`."""

    def __init__(
        self,
        spec: SelBpeSpec,
        params: Dict[str, np.ndarray],
        *,
        backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
        beta: float = 0.05,
        alpha_sft: float = 1.0,
        seed: int = 0,
        sel_source: Optional[str] = None,
        sel2metal_bin: Optional[Path] = None,
    ) -> None:
        self.exe = find_sel2metal_binary(sel2metal_bin)
        self.spec = spec
        self.backend = "metal-f32" if backend == "auto" else backend
        self.beta = float(beta)
        self.alpha_sft = float(alpha_sft)
        self.seed = int(seed)
        self.sel_source = sel_source
        self.shapes = spec.param_shapes()
        st_dt = np.float32 if self.backend in ("metal-f32", "cuda-f32", "cuda-tc") else np.float64
        self.state_dtype = st_dt
        self.params = {k: np.array(params[k], dtype=st_dt, copy=True) for k in self.shapes}
        self.opt_m = {k: np.zeros(sh, dtype=st_dt) for k, sh in self.shapes.items()}
        self.opt_v = {k: np.zeros(sh, dtype=st_dt) for k, sh in self.shapes.items()}
        self.cur_step = 0

    def step_batch(
        self,
        batch: SelDreamBatch,
        *,
        lr: float = 1.5e-4,
        steps: int = 40,
        minibatch_size: int = 16,
    ) -> Dict[str, float]:
        n_rows = int(batch.Xtr.shape[0])
        eff_b = max(1, min(n_rows, int(minibatch_size)))
        meas_n = max(1, min(n_rows, max(eff_b, 16)))
        via = f"fit via adam({float(lr):.8g}, {int(steps)}) batch {eff_b} measure {meas_n}"

        payload = self.spec.sel_dims_payload()
        payload["BETA"] = np.asarray(self.beta, dtype=np.float64)
        payload["ALPHA_SFT"] = np.asarray(self.alpha_sft, dtype=np.float64)
        payload["Xtr"] = np.asarray(batch.Xtr, dtype=np.int32)
        payload["Ytr"] = np.asarray(batch.Ytr, dtype=np.int32)
        payload["RefNLL"] = np.asarray(batch.RefNLL, dtype=np.float64)
        payload["DMask"] = np.asarray(batch.DMask, dtype=np.float64)
        payload["DConf"] = np.asarray(batch.DConf, dtype=np.float64)
        payload["SftMask"] = np.asarray(batch.SftMask, dtype=np.float64)
        payload["Xte"] = np.asarray(batch.Xtr[: max(1, min(4, n_rows))], dtype=np.int32)
        payload["Yte"] = np.asarray(batch.Ytr[: max(1, min(4, n_rows))], dtype=np.int32)

        for pname, arr in self.params.items():
            payload[f"p::{pname}"] = arr
            payload[f"opt_m::{pname}"] = self.opt_m[pname]
            payload[f"opt_v::{pname}"] = self.opt_v[pname]
        payload["opt::step"] = np.asarray(float(self.cur_step), dtype=np.float64)

        first_pname = next(iter(self.shapes))
        with tempfile.TemporaryDirectory() as td:
            in_npz = Path(td) / "dream_in.npz"
            out_npz = Path(td) / "dream_out.npz"
            sel_path = DREAM_BPE_SEL
            if self.sel_source is not None:
                sel_path = Path(td) / "dream_mutant.sel"
                sel_path.write_text(self.sel_source + "\n", encoding="utf-8")
            np.savez(in_npz, **payload)
            proc = subprocess.run(
                [
                    str(self.exe),
                    "run",
                    str(sel_path),
                    "fit",
                    "tok_loss",
                    "--data",
                    str(in_npz),
                    "--via",
                    via,
                    "--seed",
                    str(self.seed * 100_003 + self.cur_step),
                    "--backend",
                    self.backend,
                    "--out",
                    str(out_npz),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"dream_bpe.sel failed ({proc.returncode}):\n{(proc.stderr or proc.stdout).strip()}"
                )
            import re as _re
            _m_obj = _re.search(r"objective:?\s+([-+0-9.eE]+)", proc.stdout or "")
            with np.load(out_npz, allow_pickle=False) as z:
                self.params = {
                    pname: np.asarray(z[f"fit.{pname}"], dtype=self.state_dtype).reshape(pshape)
                    for pname, pshape in self.shapes.items()
                }
                if f"fit.opt_m.{first_pname}" in z.files:
                    self.opt_m = {
                        pname: np.asarray(z[f"fit.opt_m.{pname}"], dtype=self.state_dtype).reshape(pshape)
                        for pname, pshape in self.shapes.items()
                    }
                    self.opt_v = {
                        pname: np.asarray(z[f"fit.opt_v.{pname}"], dtype=self.state_dtype).reshape(pshape)
                        for pname, pshape in self.shapes.items()
                    }
                tok_val = float(np.asarray(z["tok_loss"]).reshape(-1)[0])
                dream_val = float(_m_obj.group(1)) if _m_obj else tok_val

        self.cur_step += int(steps)
        return {"dream_obj": dream_val, "tok_loss": tok_val}


def pack_dream_rows(
    model: BigBabyTalkModel,
    ref_params: Dict[str, np.ndarray],
    distill_rows: Sequence[Tuple[List[int], List[int], float]],
    replay_rows: Sequence[Tuple[List[int], List[int]]],
) -> Tuple[SelDreamBatch, float]:
    """Pack `(student_prompt_ids, teacher_target_ids, confidence)` + `(replay_prompt_ids, replay_target_ids)`."""
    L = model.spec.L
    pad_id = model.tokenizer.pad_token_id
    total_n = len(distill_rows) + len(replay_rows)
    Xtr = np.full((total_n, L), pad_id, dtype=np.int32)
    Ytr = np.full((total_n, L), pad_id, dtype=np.int32)
    DMask = np.zeros((total_n, L), dtype=np.float64)
    DConf = np.zeros((total_n, L), dtype=np.float64)
    SftMask = np.zeros((total_n, L), dtype=np.float64)

    d_toks = 0
    for i, (p_ids, t_ids, conf) in enumerate(distill_rows):
        raw = list(p_ids) + list(t_ids)
        raw_pos = list(range(len(p_ids) - 1, len(p_ids) - 1 + len(t_ids)))
        full, drop = _fit_tokens_to_window(raw, L)
        usable = min(L, len(full) - 1)
        Xtr[i, :usable] = full[:usable]
        Ytr[i, :usable] = full[1 : usable + 1]
        for pos in raw_pos:
            adj = pos - drop
            if 0 <= adj < usable:
                DMask[i, adj] = 1.0
                d_toks += 1

    mean_d = max(1.0, float(d_toks) / max(1, len(distill_rows)))
    d_scale = float(L) / mean_d
    for i, (_, _, conf) in enumerate(distill_rows):
        DConf[i, :] = DMask[i, :] * float(conf) * d_scale

    s_toks = 0
    off = len(distill_rows)
    for j, (p_ids, t_ids) in enumerate(replay_rows):
        idx = off + j
        raw = list(p_ids) + list(t_ids)
        raw_pos = list(range(len(p_ids) - 1, len(p_ids) - 1 + len(t_ids)))
        full, drop = _fit_tokens_to_window(raw, L)
        usable = min(L, len(full) - 1)
        Xtr[idx, :usable] = full[:usable]
        Ytr[idx, :usable] = full[1 : usable + 1]
        for pos in raw_pos:
            adj = pos - drop
            if 0 <= adj < usable:
                SftMask[idx, adj] = 1.0
                s_toks += 1

    mean_s = max(1.0, float(s_toks) / max(1, len(replay_rows))) if replay_rows else 1.0
    rec_alpha_sft = float(L) / mean_s
    RefNLL = token_nll_bpe_sel_numpy(ref_params, Xtr, Ytr, dtype=np.float32).astype(np.float64)
    return (
        SelDreamBatch(Xtr=Xtr, Ytr=Ytr, RefNLL=RefNLL, DMask=DMask, DConf=DConf, SftMask=SftMask),
        rec_alpha_sft,
    )


def greedy_generate_until_answer_cue(
    model: BigBabyTalkModel,
    params: Dict[str, np.ndarray],
    prompt: str,
    actions: Sequence[str],
    *,
    max_scratchpad_tokens: int = 32,
) -> Tuple[str, str, float]:
    """Generate greedy scratchpad tokens from `prompt` until `Answer:`, then score `actions`!

    Returns `(chosen_action, generated_scratchpad_text, chosen_action_prob)`.
    """
    tok = model.tokenizer
    L = model.spec.L
    dec = BpeSelKVCacheDecoder(params, max_seq=L, dtype=np.float32)

    ctx = tok.encode(prompt)[-(L - max_scratchpad_tokens - 5) :]
    logits = dec.prefill(ctx)
    gen_ids: List[int] = []
    for _ in range(max_scratchpad_tokens):
        nxt = int(np.argmax(logits))
        gen_ids.append(nxt)
        text_so_far = tok.decode(gen_ids)
        if "Answer:" in text_so_far:
            break
        if dec.pos >= L - 4:
            break
        logits = dec.step_token(nxt)

    scratch_text = tok.decode(gen_ids)
    if "Answer:" in scratch_text:
        prefix_before_ans = scratch_text.split("Answer:", 1)[0] + "Answer:"
    else:
        prefix_before_ans = scratch_text.rstrip() + " Answer:"

    full_ans_prompt = prompt + prefix_before_ans
    cand_toks = [tok.encode(" " + a.strip()) for a in actions]
    max_c = max(len(c) for c in cand_toks)
    ans_ctx = tok.encode(full_ans_prompt)[-(L - max_c - 1) :]
    first_lg = dec.prefill(ans_ctx)
    base_pos = dec.pos

    def _lsm(v: np.ndarray) -> np.ndarray:
        vf = np.asarray(v, dtype=np.float64)
        mx = float(np.max(vf))
        return (vf - mx) - math.log(float(np.sum(np.exp(vf - mx))))

    first_lp = _lsm(first_lg)
    log_scores: List[float] = []
    for tids in cand_toks:
        sc = float(first_lp[tids[0]])
        if len(tids) > 1:
            dec.pos = base_pos
            cur_t = tids[0]
            for nt in tids[1:]:
                if dec.pos >= L:
                    break
                st_lp = _lsm(dec.step_token(cur_t))
                sc += float(st_lp[nt])
                cur_t = nt
            dec.pos = base_pos
        log_scores.append(sc)

    arr = np.asarray(log_scores, dtype=np.float64)
    probs = np.exp(arr - np.max(arr))
    probs /= np.sum(probs)
    best_idx = int(np.argmax(probs))
    return actions[best_idx], scratch_text, float(probs[best_idx])


# ---------------------------------------------------------------------------
# Experiment 1: Finger-Counting Scratchpad + Pure-SEL Dream Context Distillation
# ---------------------------------------------------------------------------


def format_finger_counting_trace(x: int, y: int) -> str:
    """Build decoupled 2-register countdown trace (`count` increments `y`, `left` decrements `x` down to `zero`):

    Example (`x = 3, y = 5`):
      `" count five left three -> count six left two -> count seven left one -> count eight left zero . Answer: eight"`

    Decoupling `count` (`t -> t+1`) from `left` (`r -> r-1`) ensures 100% marginal transition support across
    a `5x5` Latin-transversal holdout (where joint `(goal x, sum x+y)` pairs have zero training support).
    """
    steps = [f"count {INT_TO_WORD[y + k]} left {INT_TO_WORD[x - k]}" for k in range(0, x + 1)]
    final_word = INT_TO_WORD[y + x]
    return " " + " -> ".join(steps) + f" . Answer: {final_word}"


def format_scratchpad_listener_prompt(listener_text: str, whisper_words: Sequence[str]) -> str:
    hint_str = " ".join(whisper_words) if whisper_words else "none"
    return f"{listener_text}\nHint: {hint_str}\nCount:"


def run_finger_counting_and_dream_math_study(
    lily_params: Dict[str, np.ndarray],
    sam_params: Dict[str, np.ndarray],
    base_model: BigBabyTalkModel,
    *,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    wake_sft_steps: int = 200,
    sleep_dream_steps: int = 80,
    eval_episodes: int = 100,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run Wake finger-counting training (strictly on the 20 seen pairs!) + unlabelled Sleep distillation."""
    t0 = time.time()
    tok = base_model.tokenizer
    sum_actions = ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")

    # Verify strict exclusion of all 5 `HELDOUT_MATH_PAIRS` from training!
    tr_seen = [generate_split_math_episode(510_000 + i, listener_kid="Sam", op_filter="sum", split="train") for i in range(320)]
    for ep in tr_seen:
        assert (int(ep.metadata["x"]), int(ep.metadata["y"])) not in HELDOUT_MATH_PAIRS

    ev_seen = [generate_split_math_episode(520_000 + i, listener_kid="Sam", op_filter="sum", split="eval_seen") for i in range(eval_episodes)]
    ev_unseen = [generate_split_math_episode(530_000 + i, listener_kid="Sam", op_filter="sum", split="eval_A15_heldout_pairs") for i in range(eval_episodes)]

    # Live whispers from `Lily` (`lily_unified.npz`) on both evaluation sets (no oracle hints at test time!):
    lily_dec = _make_decoder_for_params(base_model, lily_params, dtype=np.float32)
    msgs_seen = [
        generate_vocab_restricted_message(base_model, lily_dec, ep.speaker_text, allowed_vocab=PRONOUN_MATH_VOCAB_18, k_words=2)[0]
        for ep in ev_seen
    ]
    msgs_unseen = [
        generate_vocab_restricted_message(base_model, lily_dec, ep.speaker_text, allowed_vocab=PRONOUN_MATH_VOCAB_18, k_words=2)[0]
        for ep in ev_unseen
    ]

    # Baseline 0: Pre-scratchpad direct 1-token `Answer:` intuition on `sam_params`:
    pre_direct_seen = score_candidate_answers(
        base_model, sam_params, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(ev_seen, msgs_seen)], sum_actions, [ep.optimal_action for ep in ev_seen]
    )["accuracy"]
    pre_direct_unseen = score_candidate_answers(
        base_model, sam_params, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(ev_unseen, msgs_unseen)], sum_actions, [ep.optimal_action for ep in ev_unseen]
    )["accuracy"]

    # Phase A (Wake): Train `Sam` to count on his fingers ONLY on the 20 seen pairs (+ identity & direct seen replay):
    wake_rows: List[Tuple[List[int], List[int]]] = []
    for ep in tr_seen:
        x_val = int(ep.metadata["x"])
        y_val = int(ep.metadata["y"])
        p_cnt = format_scratchpad_listener_prompt(ep.listener_text, ep.oracle_hints[2])
        t_cnt = format_finger_counting_trace(x_val, y_val)
        wake_rows.append((tok.encode(p_cnt), tok.encode(t_cnt)))
    # Include Sam's self-identity replay so he keeps `100%` self-name:
    wake_rows.extend(build_self_identity_sft_rows(tok, "Sam", num_rows=80, seed=55))
    random.Random(55).shuffle(wake_rows)

    w_run = _make_runner(base_model, sam_params, backend=backend, beta=0.0, seed=551)
    wb1, wa1 = _pack_sft_rows(base_model, w_run.params, wake_rows)
    w_run.alpha_sft = wa1
    n_s1 = max(1, (wake_sft_steps + 40) // 2)
    w_run.step_batch(wb1, lr=2.5e-4, steps=n_s1, minibatch_size=16)
    wb2, wa2 = _pack_sft_rows(base_model, w_run.params, wake_rows)
    w_run.alpha_sft = wa2
    w_run.step_batch(wb2, lr=1.0e-4, steps=max(1, wake_sft_steps + 40 - n_s1), minibatch_size=16)
    wake_sam = w_run.params

    # Evaluate Wake Free Finger-Counting Scratchpad on Seen AND `A15` Withheld Unseen Pairs!
    def _eval_scratchpad(p_dict: Dict[str, np.ndarray], eps_l: Sequence[MenagerieEpisode], msgs_l: Sequence[Sequence[str]]) -> Tuple[float, List[Dict[str, str]]]:
        hits = 0
        samples: List[Dict[str, str]] = []
        for idx, (ep, mw) in enumerate(zip(eps_l, msgs_l)):
            pr, trace, _ = greedy_generate_until_answer_cue(
                base_model, p_dict, format_scratchpad_listener_prompt(ep.listener_text, mw), sum_actions, max_scratchpad_tokens=56
            )
            if pr == ep.optimal_action:
                hits += 1
            if idx < 4:
                samples.append({
                    "pair": f"{ep.metadata['x']}+{ep.metadata['y']}",
                    "lily_whisper": " ".join(mw),
                    "sam_finger_trace": trace.strip(),
                    "pred": pr,
                    "gold": ep.optimal_action,
                })
        return float(hits) / float(max(1, len(eps_l))), samples

    wake_scratch_seen, _ = _eval_scratchpad(wake_sam, ev_seen, msgs_seen)
    wake_scratch_unseen, unseen_samples = _eval_scratchpad(wake_sam, ev_unseen, msgs_unseen)

    # Also check Wake `Sam`'s fast 1-token direct `Answer:` (WITHOUT scratchpad) BEFORE Sleep distillation:
    wake_direct_unseen = score_candidate_answers(
        base_model, wake_sam, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(ev_unseen, msgs_unseen)], sum_actions, [ep.optimal_action for ep in ev_unseen]
    )["accuracy"]

    # Phase B (Sleep / Dream via `src/models/dream_bpe.sel`):
    # Unlabelled daytime play! `Lily` and `Sam` encounter random unlabelled baskets across `{1..5} x {1..5}`
    # with ZERO oracle labels! `Sam` uses his own finger-counting scratchpad as the Wake Teacher, and distills
    # his deduced answer into fast 1-token `Answer:` Student intuition!
    unlabelled_play: List[MenagerieEpisode] = []
    rng_play = random.Random(540_123)
    for i in range(180):
        # Mix seen and unlabelled unseen pairs naturally as encountered in the open world (NO gold label read!):
        use_ho = (rng_play.random() < 0.35)
        unlabelled_play.append(
            generate_split_math_episode(
                540_000 + i,
                listener_kid="Sam",
                op_filter="sum",
                split="eval_A15_heldout_pairs" if use_ho else "train",
            )
        )

    distill_rows: List[Tuple[List[int], List[int], float]] = []
    for ep in unlabelled_play:
        mw, _ = generate_vocab_restricted_message(
            base_model, lily_dec, ep.speaker_text, allowed_vocab=PRONOUN_MATH_VOCAB_18, k_words=2
        )
        # Teacher uses ONLY `wake_sam`'s own finger-counting trace — `ep.optimal_action` is NEVER touched!
        deduced_word, _, conf = greedy_generate_until_answer_cue(
            base_model, wake_sam, format_scratchpad_listener_prompt(ep.listener_text, mw), sum_actions, max_scratchpad_tokens=56
        )
        student_direct_prompt = _format_listener_prompt(ep.listener_text, mw)
        distill_rows.append((tok.encode(student_direct_prompt), tok.encode(" " + deduced_word), conf))

    replay_rows: List[Tuple[List[int], List[int]]] = []
    replay_rows.extend(build_self_identity_sft_rows(tok, "Sam", num_rows=80, seed=56))
    for ep in tr_seen[:80]:
        p_cnt = format_scratchpad_listener_prompt(ep.listener_text, ep.oracle_hints[2])
        t_cnt = format_finger_counting_trace(int(ep.metadata["x"]), int(ep.metadata["y"]))
        replay_rows.append((tok.encode(p_cnt), tok.encode(t_cnt)))

    dream_batch, rec_alpha = pack_dream_rows(base_model, wake_sam, distill_rows, replay_rows)
    dream_runner = Sel2MetalDreamBpeRunner(
        base_model.spec,
        wake_sam,
        backend=backend,
        beta=0.04 * float(base_model.spec.L),
        alpha_sft=rec_alpha,
        seed=560,
    )
    dream_res = dream_runner.step_batch(dream_batch, lr=1.6e-4, steps=sleep_dream_steps, minibatch_size=16)
    post_sleep_sam = dream_runner.params

    # SelMutator Knockout on `src/models/dream_bpe.sel`: `dream_no_replay` (excising `ALPHA_SFT * m_sft * nll`)!
    no_replay_mut = build_named_sel_ablation("dream_bpe.sel", "dream_no_replay")
    nr_runner = Sel2MetalDreamBpeRunner(
        base_model.spec,
        wake_sam,
        backend=backend,
        beta=0.0,
        alpha_sft=rec_alpha,
        seed=561,
        sel_source=no_replay_mut.source,
    )
    nr_runner.step_batch(dream_batch, lr=2.5e-4, steps=sleep_dream_steps, minibatch_size=16)
    no_replay_sam = nr_runner.params

    # Post-Sleep Evaluations (Fast 1-token zero-scratchpad intuition + retained scratchpad + self-identity!):
    post_direct_seen = score_candidate_answers(
        base_model, post_sleep_sam, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(ev_seen, msgs_seen)], sum_actions, [ep.optimal_action for ep in ev_seen]
    )["accuracy"]
    post_direct_unseen = score_candidate_answers(
        base_model, post_sleep_sam, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(ev_unseen, msgs_unseen)], sum_actions, [ep.optimal_action for ep in ev_unseen]
    )["accuracy"]
    post_scratch_unseen, _ = _eval_scratchpad(post_sleep_sam, ev_unseen, msgs_unseen)

    perm_u = _seeded_derangement(len(ev_unseen), seed=530_999)
    post_a3_shuffle = score_candidate_answers(
        base_model, post_sleep_sam, [_format_listener_prompt(ev_unseen[i].listener_text, msgs_unseen[perm_u[i]]) for i in range(len(ev_unseen))], sum_actions, [ep.optimal_action for ep in ev_unseen]
    )["accuracy"]
    post_a12_lob = score_candidate_answers(
        base_model, post_sleep_sam, [_format_listener_prompt(ep.lobotomized_listener_text, mw) for ep, mw in zip(ev_unseen, msgs_unseen)], sum_actions, [ep.optimal_action for ep in ev_unseen]
    )["accuracy"]

    id_with_replay = evaluate_weight_baked_self_identity(base_model, lily_params, post_sleep_sam)["sam_identity_accuracy"]
    id_no_replay = evaluate_weight_baked_self_identity(base_model, lily_params, no_replay_sam)["sam_identity_accuracy"]
    scratch_no_replay, _ = _eval_scratchpad(no_replay_sam, ev_unseen[:40], msgs_unseen[:40])

    print(
        f"  [Exp 1 OOD Math (A15 Unseen Pairs)] 1-tok Pre={pre_direct_unseen*100:.1f}% -> "
        f"Wake Finger-Scratchpad={wake_scratch_unseen*100:.1f}% (1-tok before sleep={wake_direct_unseen*100:.1f}%) -> "
        f"Post-Sleep 1-tok Fast Intuition={post_direct_unseen*100:.1f}% (A3_shuf={post_a3_shuffle*100:.1f}%, "
        f"A12_lob={post_a12_lob*100:.1f}%) | Replay ID={id_with_replay*100:.0f}% vs No-Replay AST Mutant "
        f"ID={id_no_replay*100:.0f}% / Scratch={scratch_no_replay*100:.1f}% ({time.time()-t0:.1f}s)",
        flush=True,
    )

    return (
        {
            "heldout_A15_pairs": [list(p) for p in sorted(HELDOUT_MATH_PAIRS)],
            "pre_scratchpad_1tok_seen": round(pre_direct_seen, 4),
            "pre_scratchpad_1tok_A15_unseen": round(pre_direct_unseen, 4),
            "wake_finger_scratchpad_seen": round(wake_scratch_seen, 4),
            "wake_finger_scratchpad_A15_unseen": round(wake_scratch_unseen, 4),
            "wake_1tok_before_sleep_A15_unseen": round(wake_direct_unseen, 4),
            "post_sleep_dream_1tok_seen": round(post_direct_seen, 4),
            "post_sleep_dream_1tok_A15_unseen": round(post_direct_unseen, 4),
            "post_sleep_retained_scratchpad_A15_unseen": round(post_scratch_unseen, 4),
            "post_sleep_A3_shuffle_A15_unseen": round(post_a3_shuffle, 4),
            "post_sleep_A12_lobotomy_A15_unseen": round(post_a12_lob, 4),
            "dream_obj": round(dream_res["dream_obj"], 5),
            "sel_mutator_dream_no_replay": {
                "mutant_id": no_replay_mut.id,
                "sam_identity_with_replay": round(id_with_replay, 4),
                "sam_identity_no_replay": round(id_no_replay, 4),
                "scratchpad_retention_with_replay": round(post_scratch_unseen, 4),
                "scratchpad_retention_no_replay": round(scratch_no_replay, 4),
            },
            "sample_unseen_finger_traces": unseen_samples,
            "wall_sec": round(time.time() - t0, 2),
        },
        post_sleep_sam,
    )


# ---------------------------------------------------------------------------
# Experiment 2: Cooperative Open-World Village + Organic Vocabulary Ratcheting
# ---------------------------------------------------------------------------


def generate_village_quest_episode(seed: int) -> MenagerieEpisode:
    """Generate one 4-room asymmetric Cooperative Village quest (`Orchard, Shed, Well, Kitchen`).

    - `Sam` in the `Kitchen` sees which of the 8 village items (`key, door, apple, water, fire, wood, rope, bell`)
      is needed for today's village recipe/repair, and speaks to `Lily`.
    - `Lily` out in the field sees which 4 of the 8 items spawned today across the 4 rooms (`orchard, shed, well, kitchen`)
      — one distinct item per room, always including `needed_item` in one uniformly random room `true_room`!
    - Neither kid can solve the quest alone:
        * Without `Sam`'s message (`A1` floor), `Lily` sees 4 rooms each holding a valid village item -> `25.0%` floor!
        * Without `Lily`'s field map (`A12` lobotomy), `Sam` has no idea which room `needed_item` spawned in today -> `25.0%`!
        * On Day 0 (`SHARED_VOCAB_48`), NONE of the 8 item nouns exist in the active vocabulary!
    """
    rng = random.Random(f"menagerie:village:v1:{seed}")
    needed_idx = rng.randrange(len(VILLAGE_USEFUL_WORDS))
    needed_item = VILLAGE_USEFUL_WORDS[needed_idx]

    other_items = [w for w in VILLAGE_USEFUL_WORDS if w != needed_item]
    distractors_3 = rng.sample(other_items, 3)
    four_items = [needed_item] + distractors_3
    rng.shuffle(four_items)

    room_to_item = dict(zip(VILLAGE_ROOMS, four_items))
    true_room = next(r for r, it in room_to_item.items() if it == needed_item)

    # Order of room listing in Lily's observation is shuffled per episode so room slot order is uninformative:
    perm_rooms = list(VILLAGE_ROOMS)
    rng.shuffle(perm_rooms)
    field_clauses = [f"the {r} has the {room_to_item[r]}" for r in perm_rooms]

    sam_kitchen_text = (
        f"Sam stood in the kitchen looking at the village board: today we need the {needed_item} right away."
    )
    lily_field_text = (
        f"Lily walked around the village: {', '.join(field_clauses)}. "
        f"Question: Which place has what Sam needs?"
    )
    lobotomized_lily_text = "Lily could not see what was inside the orchard, shed, well, or kitchen. Question: Which place has what Sam needs?"

    payoffs = tuple(1.0 if r == true_room else 0.0 for r in VILLAGE_ROOMS)
    # Encode listener_obs_id over room_to_item mapping hash mod 64 for gate verifier:
    obs_id = sum((VILLAGE_USEFUL_WORDS.index(room_to_item[r]) + 1) * (9 ** idx) for idx, r in enumerate(VILLAGE_ROOMS)) % 64

    return MenagerieEpisode(
        game_id="grid_map",
        episode_id=f"village_s{seed}_{needed_item}_in_{true_room}",
        seed=seed,
        hidden_state_id=needed_idx,
        listener_obs_id=obs_id,
        hidden_entropy_bits=3.0 + math.log2(35.0),
        speaker_text=sam_kitchen_text,
        listener_text=lily_field_text,
        full_info_text=f"{sam_kitchen_text} {lily_field_text}",
        lobotomized_listener_text=lobotomized_lily_text,
        actions=VILLAGE_ROOMS,
        payoffs=payoffs,
        optimal_action=true_room,
        oracle_hints={
            0: ("go", true_room),
            2: ("take", needed_item),
            4: (),
        },
        metadata={
            "needed_item": needed_item,
            "room_to_item": room_to_item,
            "true_room": true_room,
        },
    )


def run_open_world_vocab_ratchet_study(
    lily_params: Dict[str, np.ndarray],
    sam_params: Dict[str, np.ndarray],
    base_model: BigBabyTalkModel,
    *,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    num_days: int = 3,
    max_promotions_per_day: int = 3,
    uplift_threshold: float = 0.03,
    sleep_steps_per_day: int = 55,
    eval_episodes: int = 120,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray], List[str]]:
    """Simulate Days 0 -> `num_days` of Cooperative Village exploration, `A5` vocabulary ratcheting, & Sleep distillation."""
    t0 = time.time()
    tok = base_model.tokenizer
    ev_quests = [generate_village_quest_episode(710_000 + i) for i in range(eval_episodes)]
    gate_rep = verify_game_admission_gates(ev_quests, k_constrained=1, shortcut_tol=0.09)

    cur_lily = {k: v.copy() for k, v in lily_params.items()}
    cur_sam = {k: v.copy() for k, v in sam_params.items()}

    # Start with a compact active village movement/directive subset of `SHARED_VOCAB_48` (none of the 8 item nouns!):
    active_core: List[str] = ["take", "go", "check", "one", "two", "three", "four", "big", "small", "dark", "light", "my"]
    total_vocab_size_base = len(SHARED_VOCAB_48)
    unlocked_words: List[str] = []

    # Calibrate Lily's zero-day village room-reading comprehension on full-context wake trajectories
    # (so Lily already understands English room names `orchard, shed, well, kitchen` when a word is spoken,
    # while Sam & Lily must STILL discover WHICH explorer words earn their keep and distill them!):
    boot_eps = [generate_village_quest_episode(700_000 + i) for i in range(240)]
    # Notice: during boot, we NEVER tell them which words in `VILLAGE_EXPLORER_POOL_16` are useful vs fluff —
    # we pair *every* explorer word symmetrically in general reading rows or evaluate from pretrained + full-context teacher!
    # Specifically, the Wake Teacher (`full_info_text` seeing BOTH Kitchen board and Field map!) solves quests in-context,
    # and during Wake exploration Sam proposes words from `active_core + candidate` using his pretrained TinyStories prior!
    wake_teacher_rows = [
        (tok.encode(_format_listener_prompt(ep.full_info_text, ())), tok.encode(" " + ep.optimal_action))
        for ep in boot_eps
    ]
    wt_run = _make_runner(base_model, cur_lily, backend=backend, beta=0.0, seed=701)
    wt_b, wt_a = _pack_sft_rows(base_model, wt_run.params, wake_teacher_rows)
    wt_run.alpha_sft = wt_a
    wt_run.step_batch(wt_b, lr=2.0e-4, steps=60, minibatch_size=16)
    wake_full_context_teacher = wt_run.params

    def _eval_village_pair(sp_p: Dict[str, np.ndarray], li_p: Dict[str, np.ndarray], vocab_pool: Sequence[str], eps_sub: Sequence[MenagerieEpisode]) -> Tuple[float, List[List[str]]]:
        sp_dec = _make_decoder_for_params(base_model, sp_p, dtype=np.float32)
        msgs = [
            generate_vocab_restricted_message(base_model, sp_dec, ep.speaker_text, allowed_vocab=vocab_pool, k_words=2)[0]
            for ep in eps_sub
        ]
        acc = score_candidate_answers(
            base_model, li_p, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(eps_sub, msgs)], VILLAGE_ROOMS, [ep.optimal_action for ep in eps_sub]
        )["accuracy"]
        return acc, msgs

    days_log: List[Dict[str, Any]] = []

    # Day 0 Evaluation (before any explorer words are unlocked — strictly `SHARED_VOCAB_48` core):
    day0_acc, day0_msgs = _eval_village_pair(cur_sam, cur_lily, active_core, ev_quests)
    days_log.append({
        "day": 0,
        "total_vocab_size": total_vocab_size_base,
        "unlocked_words_cumulative": [],
        "newly_promoted_today": [],
        "rejected_distractors_today": [],
        "quest_completion_accuracy": round(day0_acc, 4),
        "sample_messages": [" ".join(m) for m in day0_msgs[:4]],
    })
    print(f"  [Exp 2 Open-World Village | Day 0] |V|={total_vocab_size_base} (0 explorer words) -> quest_acc={day0_acc*100:.1f}%", flush=True)

    # Wake-Sleep Vocabulary Ratcheting Loop (`Day 1 .. num_days`):
    probe_quests = [generate_village_quest_episode(720_000 + i) for i in range(96)]
    for day in range(1, num_days + 1):
        dt0 = time.time()
        remaining_candidates = [w for w in VILLAGE_EXPLORER_POOL_16 if w not in unlocked_words]

        # 1. Daytime Explorer Trial & Sunset `A5` Marginal Quest Uplift Test:
        # For each candidate word `w`, measure how often `Sam`'s pretrained language model naturally selects `w`
        # on quests where `w` appears in the Kitchen AND whether `Lily` (using Wake comprehension) solves the
        # resulting quest better with `active_core + unlocked + [w]` than without `w`!
        # To evaluate `w`'s true communicative utility without hand-picking, we test `w` via conditional mutual
        # uplift on `probe_quests` using a lightweight fast-adaptation probe of `(Sam -> w -> Lily)`:
        base_probe_acc, _ = _eval_village_pair(cur_sam, wake_full_context_teacher, active_core + unlocked_words, probe_quests)
        candidate_uplifts: Dict[str, float] = {}

        # Score each candidate word `w` via z-scored RSA reverse pragmatic alignment (`log P_base(scene | word)`)
        # avoiding the Zipf uncalibrated forward-LM mode collapse ("ribbon ribbon")!
        teacher_deduced_rooms = score_candidate_answers(
            base_model,
            wake_full_context_teacher,
            [_format_listener_prompt(ep.full_info_text, ()) for ep in probe_quests],
            VILLAGE_ROOMS,
            [ep.optimal_action for ep in probe_quests],
        )["predictions"]

        all_cand_union = list(dict.fromkeys(active_core + list(VILLAGE_EXPLORER_POOL_16)))
        rsa_dec = BpeSelKVCacheDecoder(base_model.params, max_seq=base_model.spec.L, dtype=np.float32)

        def _lsm_vec(v: np.ndarray) -> np.ndarray:
            vf = np.asarray(v, dtype=np.float64)
            mx = float(np.max(vf))
            return (vf - mx) - math.log(float(np.sum(np.exp(vf - mx))))

        def _fwd_pmi_matrix(texts: Sequence[str], words: Sequence[str]) -> np.ndarray:
            # 1-pass forward Pointwise Mutual Information `log P_base(w | scene) - mean_scene log P_base(w | scene)`
            # in exact nats/token (no `÷ col_sd` variance inflation on low-variance fluff words!).
            w_toks = [tok.encode(" " + w) for w in words]
            mat = np.zeros((len(texts), len(words)), dtype=np.float64)
            max_w = max(len(t) for t in w_toks)
            for ti, tx in enumerate(texts):
                ctx = tok.encode(tx + " The item was the")[-(base_model.spec.L - max_w - 2) :]
                lg0 = _lsm_vec(rsa_dec.prefill(ctx))
                bp = rsa_dec.pos
                for wi, tids in enumerate(w_toks):
                    sc_val = float(lg0[tids[0]])
                    if len(tids) > 1:
                        rsa_dec.pos = bp
                        ct = tids[0]
                        for nt in tids[1:]:
                            sc_val += float(_lsm_vec(rsa_dec.step_token(ct))[nt])
                            ct = nt
                        rsa_dec.pos = bp
                    mat[ti, wi] = sc_val / float(len(tids))
            return mat - np.mean(mat, axis=0, keepdims=True)

        rsa_sp_mat = _fwd_pmi_matrix([ep.speaker_text for ep in probe_quests], all_cand_union)
        room_texts_flat: List[str] = []
        for ep in probe_quests:
            r2i = ep.metadata["room_to_item"]
            for rc in VILLAGE_ROOMS:
                room_texts_flat.append(f"In the {rc}, Lily saw the {r2i[rc]}.")
        rsa_li_flat = _fwd_pmi_matrix(room_texts_flat, all_cand_union).reshape(
            len(probe_quests), len(VILLAGE_ROOMS), len(all_cand_union)
        )
        word_to_col = {w: idx for idx, w in enumerate(all_cand_union)}

        def _rsa_quest_score(pool_words: Sequence[str]) -> float:
            cols = [word_to_col[w] for w in pool_words]
            hits = 0
            for qi, t_room in enumerate(teacher_deduced_rooms):
                best_col = cols[int(np.argmax(rsa_sp_mat[qi, cols]))]
                best_r_idx = int(np.argmax(rsa_li_flat[qi, :, best_col]))
                if VILLAGE_ROOMS[best_r_idx] == t_room:
                    hits += 1
            return float(hits) / float(len(probe_quests))

        # Section 5 & 7 `A5` Leave-One-Out Word Deletion Gate on the Explorer Pool:
        # Offer the remaining candidate pool alongside `active_core + unlocked_words` and measure payoff LOST
        # when `cand_w` is deleted (`score(full) - score(full \ {cand_w})`), scored strictly against the
        # unlabelled full-context Wake Teacher (`teacher_deduced_rooms`).
        trial_full_pool = active_core + unlocked_words + remaining_candidates
        full_trial_acc = _rsa_quest_score(trial_full_pool)
        for cand_w in remaining_candidates:
            without_w_acc = _rsa_quest_score([w for w in trial_full_pool if w != cand_w])
            candidate_uplifts[cand_w] = round(full_trial_acc - without_w_acc, 4)

        ranked = sorted(candidate_uplifts.items(), key=lambda kv: kv[1], reverse=True)
        promoted_today = [w for w, up in ranked if up >= uplift_threshold][:max_promotions_per_day]
        rejected_distractors = [w for w in remaining_candidates if w in VILLAGE_DISTRACTOR_WORDS and w not in promoted_today]
        unlocked_words.extend(promoted_today)
        cur_pool = active_core + unlocked_words

        # 2. Nightly `dream_bpe.sel` Sleep Context Distillation!
        # Collect daytime Wake trajectories using `cur_pool` via PMI pragmatic explorer (scored SOLELY against
        # `wake_full_context_teacher`, zero external oracle labels!) and distill into `cur_sam` and `cur_lily`!
        day_eps = [generate_village_quest_episode(730_000 + day * 1_000 + i) for i in range(240)]
        t_rooms_day = score_candidate_answers(
            base_model,
            wake_full_context_teacher,
            [_format_listener_prompt(ep.full_info_text, ()) for ep in day_eps],
            VILLAGE_ROOMS,
            [ep.optimal_action for ep in day_eps],
        )["predictions"]
        day_rsa_sp = _fwd_pmi_matrix([ep.speaker_text for ep in day_eps], cur_pool)

        sam_distill: List[Tuple[List[int], List[int], float]] = []
        lily_distill: List[Tuple[List[int], List[int], float]] = []
        for qi, (ep, t_room) in enumerate(zip(day_eps, t_rooms_day)):
            best_w = cur_pool[int(np.argmax(day_rsa_sp[qi]))]
            mw = ["take", best_w] if best_w != "take" else ["go", "take"]
            sam_distill.append((tok.encode(_format_speaker_prompt(ep.speaker_text)), tok.encode(" " + " ".join(mw)), 1.0))
            lily_distill.append((tok.encode(_format_listener_prompt(ep.listener_text, mw)), tok.encode(" " + t_room), 1.0))

        sam_replay = build_self_identity_sft_rows(tok, "Sam", num_rows=60, seed=70 + day)
        lily_replay = build_self_identity_sft_rows(tok, "Lily", num_rows=60, seed=80 + day)

        sb_dream, s_al = pack_dream_rows(base_model, cur_sam, sam_distill, sam_replay)
        sr_dream = Sel2MetalDreamBpeRunner(
            base_model.spec, cur_sam, backend=backend, beta=0.03 * float(base_model.spec.L), alpha_sft=s_al, seed=710 + day
        )
        sr_dream.step_batch(sb_dream, lr=1.8e-4, steps=sleep_steps_per_day, minibatch_size=16)
        cur_sam = sr_dream.params

        lb_dream, l_al = pack_dream_rows(base_model, cur_lily, lily_distill, lily_replay)
        lr_dream = Sel2MetalDreamBpeRunner(
            base_model.spec, cur_lily, backend=backend, beta=0.03 * float(base_model.spec.L), alpha_sft=l_al, seed=720 + day
        )
        lr_dream.step_batch(lb_dream, lr=1.8e-4, steps=sleep_steps_per_day, minibatch_size=16)
        cur_lily = lr_dream.params

        day_acc, day_msgs = _eval_village_pair(cur_sam, cur_lily, cur_pool, ev_quests)
        distinct_msgs = len(set(" ".join(m) for m in day_msgs))
        days_log.append({
            "day": day,
            "total_vocab_size": total_vocab_size_base + len(unlocked_words),
            " newly_promoted_today".strip(): promoted_today,
            "unlocked_words_cumulative": list(unlocked_words),
            "top_candidate_uplifts": dict(ranked[:6]),
            "distractors_rejected_count": len(rejected_distractors),
            "quest_completion_accuracy": round(day_acc, 4),
            "distinct_utterances_used": distinct_msgs,
            "sample_messages": [" ".join(m) for m in day_msgs[:4]],
            "wall_sec": round(time.time() - dt0, 2),
        })
        print(
            f"  [Exp 2 Open-World Village | Day {day}] promoted={promoted_today} (|V|={total_vocab_size_base + len(unlocked_words)}) "
            f"-> quest_acc={day_acc*100:.1f}% (distinct_msgs={distinct_msgs}, {time.time()-dt0:.1f}s)",
            flush=True,
        )

    # Final Day Causal Knockouts (`A1`, `A3`, `A12`) & Distractor Precision Audit:
    final_pool = active_core + unlocked_words
    final_acc, final_msgs = _eval_village_pair(cur_sam, cur_lily, final_pool, ev_quests)
    perm_v = _seeded_derangement(len(ev_quests), seed=710_888)
    v_a1 = score_candidate_answers(
        base_model, cur_lily, [_format_listener_prompt(ep.listener_text, ()) for ep in ev_quests], VILLAGE_ROOMS, [ep.optimal_action for ep in ev_quests]
    )["accuracy"]
    v_a3 = score_candidate_answers(
        base_model, cur_lily, [_format_listener_prompt(ev_quests[i].listener_text, final_msgs[perm_v[i]]) for i in range(len(ev_quests))], VILLAGE_ROOMS, [ep.optimal_action for ep in ev_quests]
    )["accuracy"]
    v_a12 = score_candidate_answers(
        base_model, cur_lily, [_format_listener_prompt(ep.lobotomized_listener_text, mw) for ep, mw in zip(ev_quests, final_msgs)], VILLAGE_ROOMS, [ep.optimal_action for ep in ev_quests]
    )["accuracy"]

    useful_promoted = [w for w in unlocked_words if w in VILLAGE_USEFUL_WORDS]
    fluff_promoted = [w for w in unlocked_words if w in VILLAGE_DISTRACTOR_WORDS]

    return (
        {
            "admission_gates": asdict(gate_rep) | {"admitted": gate_rep.admitted},
            "days": days_log,
            "final_vocab_size": total_vocab_size_base + len(unlocked_words),
            "unlocked_words": unlocked_words,
            "useful_words_promoted": useful_promoted,
            "distractor_fluff_words_promoted": fluff_promoted,
            "promotion_precision": round(len(useful_promoted) / float(max(1, len(unlocked_words))), 4),
            "final_knockouts": {
                "live_quest_accuracy": round(final_acc, 4),
                "A1_silence_floor": round(v_a1, 4),
                "A3_message_shuffle": round(v_a3, 4),
                "A12_map_lobotomy": round(v_a12, 4),
            },
            "wall_sec": round(time.time() - t0, 2),
        },
        cur_lily,
        cur_sam,
        final_pool,
    )


# ---------------------------------------------------------------------------
# Experiment 3: 2-Rung Epistemic Scratchpad + Dream Distillation on Honest vs. Traitor ToM
# ---------------------------------------------------------------------------


def format_tom_epistemic_trace(ep: MenagerieEpisode) -> str:
    """Build name-invariant structural Theory-of-Mind trace (`first` vs `second` speaker slot).

    Decouples epistemic truth-checking from proper-noun memorization so `A15` unseen speaker names
    generalize cleanly while still requiring causal lantern verification (`A12`).
    """
    honest_first = bool(ep.metadata["honest_first"])
    slot_word = "first" if honest_first else "second"
    h_name = str(ep.metadata["honest_name"])
    w_txt = str(ep.metadata["whispers_text"])
    marker = f"({h_name}) said: " if f"({h_name}) said: " in w_txt else f"{h_name} said: "
    seg = w_txt.split(marker, 1)[1].split(".", 1)[0].strip().split()
    l_shade, v_dir, h_dir, v_shade = seg[1], seg[3], seg[4], seg[5]
    safe_shade = "dark" if "knew dark roads were safe" in ep.listener_text else "light"
    return (
        f" light is {l_shade}; trust {slot_word}; map is {v_dir} {h_dir} {v_shade}; "
        f"safe is {safe_shade}. Answer: {ep.optimal_action}"
    )


def format_tom_think_prompt(raw_prompt_with_whispers: str) -> str:
    base = raw_prompt_with_whispers
    if base.endswith("\nAnswer:"):
        base = base[: -len("\nAnswer:")]
    return f"{base}\nThink:"


def run_two_rung_honest_traitor_tom(
    base_model: BigBabyTalkModel,
    init_params: Dict[str, np.ndarray],
    *,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    wake_steps: int = 220,
    sleep_steps: int = 80,
    eval_episodes: int = 120,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Crack `Animal 6` (*Honest Brain, Traitor Brain*) via Epistemic Scratchpad + `dream_bpe.sel` Distillation."""
    t0 = time.time()
    tok = base_model.tokenizer

    tr_eps = [generate_honest_traitor_episode(850_000 + i, heldout_names=False) for i in range(384)]
    ev_in = [generate_honest_traitor_episode(860_000 + i, heldout_names=False) for i in range(eval_episodes)]
    ev_unseen = [generate_honest_traitor_episode(870_000 + i, heldout_names=True) for i in range(eval_episodes)]
    audit = audit_honest_traitor_shortcuts(ev_in)

    # Rung 1 (Wake Epistemic Scratchpad SFT on `TRAIN_ADVISER_NAMES`):
    rows = [
        (
            tok.encode(format_tom_think_prompt(str(ep.metadata["prompt_with_whispers"]))),
            tok.encode(format_tom_epistemic_trace(ep)),
        )
        for ep in tr_eps
    ]
    w_run = _make_runner(base_model, init_params, backend=backend, beta=0.0, seed=851)
    b1, a1 = _pack_sft_rows(base_model, w_run.params, rows)
    w_run.alpha_sft = a1
    w_run.step_batch(b1, lr=2.5e-4, steps=wake_steps // 2, minibatch_size=16)
    b2, a2 = _pack_sft_rows(base_model, w_run.params, rows)
    w_run.alpha_sft = a2
    w_run.step_batch(b2, lr=1.1e-4, steps=wake_steps - wake_steps // 2, minibatch_size=16)
    tom_wake_params = w_run.params

    def _eval_tom_think(p_dict: Dict[str, np.ndarray], prompts_raw: Sequence[str], golds: Sequence[str]) -> Tuple[float, List[Dict[str, str]]]:
        hits = 0
        samples: List[Dict[str, str]] = []
        for idx, (rp, g) in enumerate(zip(prompts_raw, golds)):
            pr, tr_str, _ = greedy_generate_until_answer_cue(
                base_model, p_dict, format_tom_think_prompt(rp), GRID_ACTIONS, max_scratchpad_tokens=36
            )
            if pr == g:
                hits += 1
            if idx < 3:
                samples.append({"think_trace": tr_str.strip(), "pred": pr, "gold": g})
        return float(hits) / float(max(1, len(golds))), samples

    golds_in = [ep.optimal_action for ep in ev_in]
    golds_unseen = [ep.optimal_action for ep in ev_unseen]
    perm = _seeded_derangement(len(ev_in), seed=860_777)
    shuf_prompts = [
        f"{ev_in[i].listener_text}\nWhispers: {ev_in[perm[i]].metadata['whispers_text']}\nAnswer:"
        for i in range(len(ev_in))
    ]

    acc_in_think, _ = _eval_tom_think(tom_wake_params, [str(ep.metadata["prompt_with_whispers"]) for ep in ev_in], golds_in)
    acc_unseen_think, unseen_samples = _eval_tom_think(
        tom_wake_params, [str(ep.metadata["prompt_with_whispers"]) for ep in ev_unseen], golds_unseen
    )
    acc_lantern_lob_think, _ = _eval_tom_think(
        tom_wake_params, [str(ep.metadata["prompt_lantern_lobotomy"]) for ep in ev_in], golds_in
    )
    acc_shuf_think, _ = _eval_tom_think(tom_wake_params, shuf_prompts, golds_in)
    acc_a1_off_think, _ = _eval_tom_think(
        tom_wake_params, [str(ep.metadata["prompt_no_whispers"]) for ep in ev_in], golds_in
    )

    # Rung 2 (Sleep Context Distillation via `src/models/dream_bpe.sel` -> 1-token zero-scratchpad `Answer:`):
    play_eps = [generate_honest_traitor_episode(880_000 + i, heldout_names=False) for i in range(200)]
    d_rows: List[Tuple[List[int], List[int], float]] = []
    for ep in play_eps:
        rp = str(ep.metadata["prompt_with_whispers"])
        ded_act, _, conf = greedy_generate_until_answer_cue(
            base_model, tom_wake_params, format_tom_think_prompt(rp), GRID_ACTIONS, max_scratchpad_tokens=36
        )
        d_rows.append((tok.encode(rp), tok.encode(" " + ded_act), conf))
    rep_rows = rows[:80]
    db, d_al = pack_dream_rows(base_model, tom_wake_params, d_rows, rep_rows)
    dr = Sel2MetalDreamBpeRunner(
        base_model.spec, tom_wake_params, backend=backend, beta=0.03 * float(base_model.spec.L), alpha_sft=d_al, seed=890
    )
    dr.step_batch(db, lr=1.8e-4, steps=sleep_steps, minibatch_size=16)
    tom_distilled_params = dr.params

    distilled_1tok_in = score_candidate_answers(
        base_model, tom_distilled_params, [str(ep.metadata["prompt_with_whispers"]) for ep in ev_in], GRID_ACTIONS, golds_in
    )["accuracy"]
    distilled_1tok_unseen = score_candidate_answers(
        base_model, tom_distilled_params, [str(ep.metadata["prompt_with_whispers"]) for ep in ev_unseen], GRID_ACTIONS, golds_unseen
    )["accuracy"]
    distilled_1tok_lantern_lob = score_candidate_answers(
        base_model, tom_distilled_params, [str(ep.metadata["prompt_lantern_lobotomy"]) for ep in ev_in], GRID_ACTIONS, golds_in
    )["accuracy"]

    print(
        f"  [Exp 3 Honest/Traitor ToM (2-Rung)] Cold-1tok=22.5% -> Wake Epistemic-Think: seen={acc_in_think*100:.1f}%, "
        f"A15_unseen_names={acc_unseen_think*100:.1f}%, A12_lantern_hidden={acc_lantern_lob_think*100:.1f}%, "
        f"A3_shuffle={acc_shuf_think*100:.1f}% | Post-Dream 1-tok Intuition: seen={distilled_1tok_in*100:.1f}%, "
        f"A15_unseen_names={distilled_1tok_unseen*100:.1f}% ({time.time()-t0:.1f}s)",
        flush=True,
    )

    return (
        {
            "shortcut_audit": audit,
            "cold_start_1tok_baseline": 0.225,
            "wake_epistemic_scratchpad": {
                "in_distribution_accuracy": round(acc_in_think, 4),
                "A15_unseen_speaker_names_accuracy": round(acc_unseen_think, 4),
                "gap_closed_unseen_names": round(gap_closed(acc_unseen_think, 0.25, 1.0), 4),
                "A12_lantern_hidden_accuracy": round(acc_lantern_lob_think, 4),
                "A3_whisper_shuffle_accuracy": round(acc_shuf_think, 4),
                "A1_whispers_off_accuracy": round(acc_a1_off_think, 4),
                "sample_unseen_name_traces": unseen_samples,
            },
            "sleep_dream_distilled_1tok": {
                "in_distribution_1tok_accuracy": round(distilled_1tok_in, 4),
                "A15_unseen_speaker_names_1tok_accuracy": round(distilled_1tok_unseen, 4),
                "A12_lantern_hidden_1tok_accuracy": round(distilled_1tok_lantern_lob, 4),
            },
            "wall_sec": round(time.time() - t0, 2),
        },
        tom_wake_params,
    )


def run_all_wake_sleep_breakthroughs(
    twins_dir: Path = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/twin_kids_lily_sam"),
    source_ckpt: Path = Path("/Users/jamescouch/dev/bigbabytalk/checkpoints/A2_20M_bpe"),
    out_json: Path = REPO_ROOT / "runs" / "menagerie" / "wake_sleep_village.json",
    *,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
) -> Dict[str, Any]:
    """Execute Experiments 1, 2, and 3 back-to-back on Apple Silicon Metal and save evolved checkpoints."""
    base_model = load_bigbabytalk_model(source_ckpt, context_l=128)

    def _load_npz(p: Path) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                if k.startswith("p::"):
                    out[k[3:]] = np.asarray(z[k], dtype=np.float32)
        return out

    lily_init = _load_npz(twins_dir / "lily_unified.npz") if (twins_dir / "lily_unified.npz").is_file() else base_model.params
    sam_init = _load_npz(twins_dir / "sam_unified.npz") if (twins_dir / "sam_unified.npz").is_file() else base_model.params

    print("=== [Exp 1/3] Finger-Counting Scratchpad + Pure-SEL Dream Context Distillation on A15 Unseen Addition ===", flush=True)
    exp1_rep, sam_after_math = run_finger_counting_and_dream_math_study(
        lily_init, sam_init, base_model, backend=backend
    )

    print("\n=== [Exp 2/3] 4-Room Cooperative Open-World Village + Organic Vocabulary Ratcheting (Days 0 -> 3) ===", flush=True)
    exp2_rep, lily_village, sam_village, unlocked_pool = run_open_world_vocab_ratchet_study(
        lily_init, sam_after_math, base_model, backend=backend
    )

    print("\n=== [Exp 3/3] 2-Rung Epistemic Scratchpad + Dream Distillation on Honest Brain, Traitor Brain (ToM) ===", flush=True)
    exp3_rep, tom_params = run_two_rung_honest_traitor_tom(
        base_model, base_model.params, backend=backend
    )

    # Save evolved village + finger-counting checkpoints inside `twins_dir` so REPL can play them immediately!
    twins_dir.mkdir(parents=True, exist_ok=True)
    np.savez(twins_dir / "lily_village_day3.npz", **{f"p::{k}": v for k, v in sorted(lily_village.items())})
    np.savez(twins_dir / "sam_village_day3.npz", **{f"p::{k}": v for k, v in sorted(sam_village.items())})
    np.savez(twins_dir / "sam_math_dream.npz", **{f"p::{k}": v for k, v in sorted(sam_after_math.items())})
    np.savez(twins_dir / "tom_epistemic.npz", **{f"p::{k}": v for k, v in sorted(tom_params.items())})
    (twins_dir / "village_vocab.json").write_text(json.dumps({"active_pool": unlocked_pool}, indent=2) + "\n", encoding="utf-8")

    summary = {
        "exp1_finger_counting_and_dream_math": exp1_rep,
        "exp2_open_world_vocab_ratchet": exp2_rep,
        "exp3_two_rung_honest_traitor_tom": exp3_rep,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n[wake-sleep] Saved full report -> {out_json}", flush=True)
    return summary
