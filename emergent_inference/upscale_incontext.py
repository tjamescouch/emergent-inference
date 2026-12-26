"""Function-Preserving Tensor Upscaling (`N -> ~4.5N`, `L=128 -> L=512`) & Stage-2 In-Context Training.

Takes our best unified `23.01M` persistent Kid (`lily_unified.npz`: `DM=448, DK=56, NH=8, DH=1792, NL=8, L=128`)
and embeds her trained brain **losslessly at Step 0** (`|logits_big - logits_small| < 1e-12` in `float64`,
`< 2e-5` in `float32`) inside a **`104,181,504`-parameter (`104.18M`), `L = 512` (`~2,020`-char)** pure-SEL
transformer (`DM=896, DK=56, NH=16, DH=3584, NL=10, L=512`) using three exact algebraic symmetries of `bpe.sel`:

  1. **Norm-invariant residual channel doubling + antisymmetric Twin-Head / Twin-FFN HyperCloning (`DM -> 2*DM`,
     `NH -> 2*NH`, `DH -> 2*DH`)**:
     Because `norm([x, x]) == [norm(x), norm(x)]` identically across `DM`, setting input projections to
     `0.5 * [W + delta, W - delta]` evaluates identically to `W @ norm(x)` on `[x, x]` for *any* `delta != 0`,
     while pairing Twin A (`0.5 * [[Wo + gamma], [Wo + eta]]`) with Twin B (`0.5 * [[Wo - gamma], [Wo - eta]]`)
     cancels `±gamma` and `±eta` to machine precision at Step 0 while giving every twin head, FFN neuron, and
     residual half-channel distinct `O(0.01)` gradients from Step 1!
  2. **Identity-residual depth interleaving (`NL = 8 -> 10` or `12`)**:
     Inserted blocks initialize `Wo = 0, W2 = 0, b2 = 0` with non-zero orthogonal/Gaussian `Wq, Wk, Wv, W1`,
     preserving exact Step-0 outputs while adding sequential multi-hop circuit depth from Step 1.
  3. **Prefix-exact context window expansion (`L = 128 -> L = 512`)**:
     `P_big[0:128]` preserves `[P_small, P_small]` bit-for-bit so all `<= 128`-token skills (`"My name is Lily."`,
     `100%` 3-word Trap-Map, prose fluency) hold at Step 0 without blurring, while `P_big[128:512]` initializes
     smoothly for Stage-2 `L = 512` whole-story and multi-round in-context wiring.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from emergent_inference.evaluation import _seeded_derangement
from emergent_inference.ladder_ablation import (
    _fit_tokens_to_window,
    _format_listener_prompt,
    generate_vocab_restricted_message,
)
from emergent_inference.menagerie import (
    GRID_ACTIONS,
    REPO_ROOT,
    BigBabyTalkModel,
    BpeSelKVCacheDecoder,
    SelBpeSpec,
    forward_bpe_sel_numpy,
    gap_closed,
    generate_grid_map_episode,
    interpolate_posenc,
    load_bigbabytalk_model,
    token_nll_bpe_sel_numpy,
)
from emergent_inference.sel_ablation import build_named_sel_ablation
from emergent_inference.twin_kids import (
    GRID_VOCAB_12,
    build_self_identity_sft_rows,
    evaluate_weight_baked_self_identity,
    score_candidate_answers,
)
from emergent_inference.wake_sleep_village import (
    Sel2MetalDreamBpeRunner,
    SelDreamBatch,
    VILLAGE_DISTRACTOR_WORDS,
    VILLAGE_ROOMS,
    VILLAGE_USEFUL_WORDS,
)

# Disjoint speaker-name pools for 4-Round In-Context Reputation / Liar Tracking (`L = 512`):
INCONTEXT_REP_TRAIN_NAMES: Tuple[str, ...] = (
    "Ada", "Ben", "Cole", "Dana", "Eli", "Faye", "Gus", "Hope",
    "Ian", "Jade", "Kai", "Lena",
)
INCONTEXT_REP_UNSEEN_NAMES_A15: Tuple[str, ...] = (
    "Clara", "Owen", "Maya", "Leo", "Ruby", "Finn", "Zoe", "Milo",
    "Iris", "Theo", " Nina".strip(), "Ezra",
)

# Disjoint codeword pools for 5-Round In-Context Village Dialect / Codebook Adaptation (`L = 512`):
INCONTEXT_DIALECT_TRAIN_WORDS: Tuple[str, ...] = (
    "apple", "water", "fire", "wood", "rope", "bell", "key", "door",
)
INCONTEXT_DIALECT_UNSEEN_WORDS_A15: Tuple[str, ...] = (
    "pillow", "ribbon", "cloud", "song", "magic", "smile", "shiny", "soft",
)


@dataclass(frozen=True)
class UpscaleReceipt:
    small_spec: SelBpeSpec
    big_spec: SelBpeSpec
    small_param_count: int
    big_param_count: int
    scale_factor: float
    interleaved_new_layers: Tuple[int, ...]
    step0_max_abs_logit_diff_f64: float


def make_upscaled_spec(
    small_spec: SelBpeSpec,
    *,
    width_mult: int = 2,
    new_L: int = 512,
    extra_interleaved_layers: int = 2,
    batch: int = 16,
    name: Optional[str] = None,
) -> Tuple[SelBpeSpec, Tuple[int, ...]]:
    """Construct the upscaled `SelBpeSpec` and choose evenly spaced interleaved new-layer indices."""
    if width_mult != 2:
        raise ValueError("Exact antisymmetric HyperClone currently targets width_mult=2")
    nl_small = int(small_spec.NL)
    nl_big = nl_small + int(extra_interleaved_layers)

    # Evenly space `extra_interleaved_layers` new identity-residual blocks in interior positions `1 .. nl_big - 2`
    # so both Layer 0 and Top Layer `nl_big - 1` remain mature cloned layers with live Step-0 activations:
    new_positions: List[int] = []
    if extra_interleaved_layers > 0:
        max_pos = max(1, nl_big - 2) if nl_big - 2 >= extra_interleaved_layers else (nl_big - 1)
        stride = max_pos / float(extra_interleaved_layers + 1)
        for k in range(extra_interleaved_layers):
            pos = min(max_pos, max(1, int(round((k + 1) * stride))))
            while pos in new_positions and pos < max_pos:
                pos += 1
            while pos in new_positions and pos > 1:
                pos -= 1
            new_positions.append(pos)
    new_layer_tuple = tuple(sorted(set(new_positions)))
    if len(new_layer_tuple) != extra_interleaved_layers:
        raise ValueError(f"Could not place {extra_interleaved_layers} interleaved layers inside NL={nl_big}")

    big_spec = SelBpeSpec(
        name=name or f"{small_spec.name}_upscaled_2xW_{nl_big}L_ctx{new_L}",
        L=int(new_L),
        DM=int(small_spec.DM) * 2,
        NH=int(small_spec.NH) * 2,
        DK=int(small_spec.DK),
        DH=int(small_spec.DH) * 2,
        NL=nl_big,
        V=int(small_spec.V),
        batch=int(batch),
    )
    return big_spec, new_layer_tuple


def upscale_kid_bpe_params(
    small_params: Dict[str, np.ndarray],
    small_spec: SelBpeSpec,
    *,
    new_L: int = 512,
    extra_interleaved_layers: int = 2,
    perturb_scale: float = 0.008,
    relative_perturb: bool = True,
    relative_perturb_frac: float = 0.18,
    new_layer_init_scale: float = 0.015,
    seed: int = 2026,
    dtype=np.float32,
) -> Tuple[Dict[str, np.ndarray], UpscaleReceipt]:
    """Function-preservingly upscale `small_params` (`N -> ~4.5N`, `L -> new_L`) with Step-1 symmetry breaking.

    Guarantees `|forward_bpe_sel_numpy(big, X) - forward_bpe_sel_numpy(small, X)| < 1e-12` in `float64`
    for all sequences `X` of length `<= small_spec.L`, while breaking twin-head, twin-FFN, and half-channel
    symmetry at `O(perturb_scale)` from Step 1.
    """
    rng = np.random.default_rng(seed)
    big_spec, new_layers = make_upscaled_spec(
        small_spec, width_mult=2, new_L=new_L, extra_interleaved_layers=extra_interleaved_layers
    )
    dm_s = small_spec.DM
    nh_s = small_spec.NH
    dk = small_spec.DK
    dh_s = small_spec.DH
    L_s = small_spec.L

    big: Dict[str, np.ndarray] = {}

    # 1. Token embeddings: exact channel duplication `[Em_s, Em_s]` -> `[V, 2*DM]`
    Em_s = np.asarray(small_params["embed0.Em"], dtype=np.float64)
    big["embed0.Em"] = np.concatenate([Em_s, Em_s], axis=1)

    # 2. Positional encodings: prefix `0..L_s-1` is exact `[P_s, P_s]`; `L_s..new_L-1` smoothly extends `P_s`
    P_s = np.asarray(small_params["posenc0.P"], dtype=np.float64)
    P_b = np.zeros((new_L, 2 * dm_s), dtype=np.float64)
    upto = min(L_s, new_L)
    P_b[:upto, :] = np.concatenate([P_s[:upto], P_s[:upto]], axis=1)
    if new_L > L_s:
        P_interp = interpolate_posenc(P_s, new_L)
        tail_len = new_L - L_s
        # Blend smooth interpolated curve with anchored periodic/extrapolated variance + mild symmetry noise:
        ext_half = 0.5 * P_interp[L_s:] + 0.5 * np.tile(P_s[-min(64, L_s) :], ((tail_len // min(64, L_s)) + 2, 1))[:tail_len]
        noise_a = rng.normal(0.0, perturb_scale * 0.25, size=(tail_len, dm_s))
        P_b[L_s:, :] = np.concatenate([ext_half + noise_a, ext_half - noise_a], axis=1)
    big["posenc0.P"] = P_b

    # 3. Transformer blocks (`NL_s` cloned blocks + `extra_interleaved_layers` zero-residual blocks):
    src_layer_cursor = 0
    for b_idx in range(big_spec.NL):
        if b_idx in new_layers:
            # Identity-residual interleaved layer (`Wo = 0, W2 = 0, b2 = 0`, non-zero `Wq, Wk, Wv, W1`):
            big[f"attn{b_idx}.Wq"] = rng.normal(0.0, new_layer_init_scale, size=(2 * nh_s, dk, 2 * dm_s))
            big[f"attn{b_idx}.Wk"] = rng.normal(0.0, new_layer_init_scale, size=(2 * nh_s, dk, 2 * dm_s))
            big[f"attn{b_idx}.Wv"] = rng.normal(0.0, new_layer_init_scale, size=(2 * nh_s, dk, 2 * dm_s))
            big[f"attn{b_idx}.Wo"] = np.zeros((2 * nh_s, 2 * dm_s, dk), dtype=np.float64)

            big[f"ffn{b_idx}.W1"] = rng.normal(0.0, new_layer_init_scale, size=(2 * dh_s, 2 * dm_s))
            big[f"ffn{b_idx}.b1"] = np.zeros((2 * dh_s,), dtype=np.float64)
            big[f"ffn{b_idx}.W2"] = np.zeros((2 * dm_s, 2 * dh_s), dtype=np.float64)
            big[f"ffn{b_idx}.b2"] = np.zeros((2 * dm_s,), dtype=np.float64)
        else:
            s_idx = src_layer_cursor
            src_layer_cursor += 1

            # Attention Twin-Head HyperClone (`h` and `h + nh_s`):
            Wq_s = np.asarray(small_params[f"attn{s_idx}.Wq"], dtype=np.float64)
            Wk_s = np.asarray(small_params[f"attn{s_idx}.Wk"], dtype=np.float64)
            Wv_s = np.asarray(small_params[f"attn{s_idx}.Wv"], dtype=np.float64)
            Wo_s = np.asarray(small_params[f"attn{s_idx}.Wo"], dtype=np.float64)

            def _eff_sigma(W_arr: np.ndarray) -> float:
                if not relative_perturb:
                    return float(perturb_scale)
                return max(float(perturb_scale), float(relative_perturb_frac) * float(np.std(W_arr)))

            def _split_in_heads(W_h: np.ndarray) -> np.ndarray:
                sig = _eff_sigma(W_h)
                d_a = rng.normal(0.0, sig, size=W_h.shape)
                d_b = rng.normal(0.0, sig, size=W_h.shape)
                twin_a = 0.5 * np.concatenate([W_h + d_a, W_h - d_a], axis=2)
                twin_b = 0.5 * np.concatenate([W_h + d_b, W_h - d_b], axis=2)
                return np.concatenate([twin_a, twin_b], axis=0)

            big[f"attn{b_idx}.Wq"] = _split_in_heads(Wq_s)
            big[f"attn{b_idx}.Wk"] = _split_in_heads(Wk_s)
            big[f"attn{b_idx}.Wv"] = _split_in_heads(Wv_s)

            sig_wo = _eff_sigma(Wo_s)
            gamma_o = rng.normal(0.0, sig_wo, size=Wo_s.shape)
            eta_o = rng.normal(0.0, sig_wo, size=Wo_s.shape)
            wo_twin_a = 0.5 * np.concatenate([Wo_s + gamma_o, Wo_s + eta_o], axis=1)
            wo_twin_b = 0.5 * np.concatenate([Wo_s - gamma_o, Wo_s - eta_o], axis=1)
            big[f"attn{b_idx}.Wo"] = np.concatenate([wo_twin_a, wo_twin_b], axis=0)

            # FFN Twin-Neuron HyperClone:
            W1_s = np.asarray(small_params[f"ffn{s_idx}.W1"], dtype=np.float64)
            b1_s = np.asarray(small_params[f"ffn{s_idx}.b1"], dtype=np.float64)
            W2_s = np.asarray(small_params[f"ffn{s_idx}.W2"], dtype=np.float64)
            b2_s = np.asarray(small_params[f"ffn{s_idx}.b2"], dtype=np.float64)

            sig_w1 = _eff_sigma(W1_s)
            d1_a = rng.normal(0.0, sig_w1, size=W1_s.shape)
            d1_b = rng.normal(0.0, sig_w1, size=W1_s.shape)
            w1_top = 0.5 * np.concatenate([W1_s + d1_a, W1_s - d1_a], axis=1)
            w1_bot = 0.5 * np.concatenate([W1_s + d1_b, W1_s - d1_b], axis=1)
            big[f"ffn{b_idx}.W1"] = np.concatenate([w1_top, w1_bot], axis=0)
            big[f"ffn{b_idx}.b1"] = np.concatenate([b1_s, b1_s], axis=0)

            sig_w2 = _eff_sigma(W2_s)
            g2 = rng.normal(0.0, sig_w2, size=W2_s.shape)
            e2 = rng.normal(0.0, sig_w2, size=W2_s.shape)
            w2_left = 0.5 * np.concatenate([W2_s + g2, W2_s + e2], axis=0)
            w2_right = 0.5 * np.concatenate([W2_s - g2, W2_s - e2], axis=0)
            big[f"ffn{b_idx}.W2"] = np.concatenate([w2_left, w2_right], axis=1)
            big[f"ffn{b_idx}.b2"] = np.concatenate([b2_s, b2_s], axis=0)

    assert src_layer_cursor == small_spec.NL

    # 4. Output LM Head (`out0.Wo[V, 2*DM]`):
    Wo_out_s = np.asarray(small_params["out0.Wo"], dtype=np.float64)
    sig_out = max(float(perturb_scale), float(relative_perturb_frac) * float(np.std(Wo_out_s))) if relative_perturb else float(perturb_scale)
    d_out = rng.normal(0.0, sig_out, size=Wo_out_s.shape)
    big["out0.Wo"] = 0.5 * np.concatenate([Wo_out_s + d_out, Wo_out_s - d_out], axis=1)

    # Verify exact float64 Step-0 parity on a deterministic probe sequence!
    probe_len = min(16, L_s, new_L)
    X_probe = rng.integers(0, small_spec.V, size=(2, probe_len), dtype=np.int64)
    lg_small = forward_bpe_sel_numpy(small_params, X_probe, dtype=np.float64)
    lg_big = forward_bpe_sel_numpy(big, X_probe, dtype=np.float64)
    max_diff_f64 = float(np.max(np.abs(lg_big - lg_small)))

    n_small = sum(int(v.size) for v in small_params.values())
    n_big = sum(int(v.size) for v in big.values())
    out_typed = {k: np.asarray(v, dtype=dtype) for k, v in big.items()}
    return (
        out_typed,
        UpscaleReceipt(
            small_spec=small_spec,
            big_spec=big_spec,
            small_param_count=n_small,
            big_param_count=n_big,
            scale_factor=round(n_big / float(n_small), 4),
            interleaved_new_layers=new_layers,
            step0_max_abs_logit_diff_f64=max_diff_f64,
        ),
    )


# ---------------------------------------------------------------------------
# L = 512 Multi-Round In-Context Adaptation Benchmarks (Unsolvable at L = 128!)
# ---------------------------------------------------------------------------


@dataclass
class MultiRoundInContextEpisode:
    task_id: str
    seed: int
    prompt_text: str
    shuffled_history_prompt_text: str
    actions: Tuple[str, ...]
    optimal_action: str
    metadata: Dict[str, Any]


def generate_incontext_dialect_episode(
    seed: int,
    *,
    heldout_words: bool = False,
) -> MultiRoundInContextEpisode:
    """5-Round In-Context Village Codebook / Dialect Adaptation (`~320–380` BPE tokens -> requires `L = 512`!).

    In each episode, a **fresh random bijection** maps 4 codewords (from `INCONTEXT_DIALECT_TRAIN_WORDS`
    or `INCONTEXT_DIALECT_UNSEEN_WORDS_A15` at test time!) to the 4 village rooms (`orchard, shed, well, kitchen`).
      - Rounds 1..4 (`positions 0..300`, truncated away at `L = 128`!) show one worked visit per codeword.
      - Round 5 asks which room a randomly queried codeword refers to *in this visit*.
      - Because the bijection is drawn uniformly at random per episode, **weight memorization is capped at `25.0%`**;
        solving Round 5 requires genuine long-range in-context induction heads across `300+` tokens!
    """
    rng = random.Random(f"incontext:dialect:v1:{seed}:ho={int(heldout_words)}")
    pool = INCONTEXT_DIALECT_UNSEEN_WORDS_A15 if heldout_words else INCONTEXT_DIALECT_TRAIN_WORDS
    chosen_words = rng.sample(list(pool), 4)
    rooms_perm = list(VILLAGE_ROOMS)
    rng.shuffle(rooms_perm)
    word_to_room = dict(zip(chosen_words, rooms_perm))

    round_order = list(chosen_words)
    rng.shuffle(round_order)

    filler_scenes = (
        "Morning sun shone over the quiet pine trees and stone path by the pond.",
        "Birds sang softly above the wooden fence while gentle wind moved the tall grass.",
        "Cool water splashed near the mossy garden stones beside the old oak tree.",
        "Golden afternoon light warmed the village square and quiet meadow trail.",
    )
    rounds_lines: List[str] = []
    for r_idx, w in enumerate(round_order, start=1):
        rm = word_to_room[w]
        sc = filler_scenes[(seed + r_idx) % len(filler_scenes)]
        rounds_lines.append(
            f"Round {r_idx}: {sc} Sam rang the bell and whispered \"{w}\" to Lily. "
            f"Lily walked through the village and found the needed supplies inside the {rm}."
        )

    # Shuffled-history control (`A3`): permutes the rooms in Rounds 1..4 via a derangement!
    deranged_rooms = [
        VILLAGE_ROOMS[(VILLAGE_ROOMS.index(word_to_room[w]) + 1 + (seed % 3)) % 4] for w in round_order
    ]
    shuf_lines: List[str] = []
    for r_idx, (w, wrong_rm) in enumerate(zip(round_order, deranged_rooms), start=1):
        sc = filler_scenes[(seed + r_idx) % len(filler_scenes)]
        shuf_lines.append(
            f"Round {r_idx}: {sc} Sam rang the bell and whispered \"{w}\" to Lily. "
            f"Lily walked through the village and found the needed supplies inside the {wrong_rm}."
        )

    q_word = rng.choice(chosen_words)
    true_room = word_to_room[q_word]
    query_tail = (
        f"Round 5: Evening came over the quiet village square. Sam whispered \"{q_word}\" to Lily again.\n"
        f"Question: Based on today's village rounds, which place should Lily go to?\nAnswer:"
    )

    return MultiRoundInContextEpisode(
        task_id="incontext_dialect_5round",
        seed=seed,
        prompt_text="\n".join(rounds_lines + [query_tail]),
        shuffled_history_prompt_text="\n".join(shuf_lines + [query_tail]),
        actions=VILLAGE_ROOMS,
        optimal_action=true_room,
        metadata={
            "heldout_words": heldout_words,
            "word_to_room": word_to_room,
            "query_word": q_word,
        },
    )


def generate_incontext_reputation_tom_episode(
    seed: int,
    *,
    heldout_names: bool = False,
) -> MultiRoundInContextEpisode:
    """4-Round In-Context Reputation / Liar-Memory Theory of Mind (`L = 512`, *Lantern OFF in Round 4!*).

    Two named strangers (`honest_name` and `traitor_name`, drawn from `INCONTEXT_REP_UNSEEN_NAMES_A15`
    at test time!) advise Lily across Rounds 1..3:
      - In Rounds 1..3 (`positions 0..310`, outside `L = 128`!), Lily sees which adviser gave the true safe
        direction and which adviser lied and pointed toward a trap.
      - In **Round 4 (`positions 310..410`)**, heavy fog covers the room (**NO lantern cue!**), and the two
        advisers speak in freshly randomized 50/50 order, giving opposite directions (`up` vs `down`, or
        `left` vs `right`).
      - At `L = 128`, Round 4 without a lantern is provably capped at **`50.0%`** (`A12` blind-trust limit)!
        At `L = 512`, `Big-Lily` can beat `50.0%` ONLY by remembering across `300+` tokens *which speaker
        earned trust in Rounds 1..3*!
    """
    rng = random.Random(f"incontext:reputation:v1:{seed}:ho={int(heldout_names)}")
    pool = INCONTEXT_REP_UNSEEN_NAMES_A15 if heldout_names else INCONTEXT_REP_TRAIN_NAMES
    honest_name, traitor_name = rng.sample(list(pool), 2)

    opp = {"up": "down", "down": "up", "left": "right", "right": "left"}
    scenery = (
        "Tall pine trees swayed beside the stone bridge and quiet meadow brook.",
        "Soft moss covered the old lantern post near the wooden cart and garden gate.",
        "Silver clouds drifted high above the berry bushes and winding hill road.",
    )

    hist_lines: List[str] = []
    flipped_lines: List[str] = []
    for r_idx in range(1, 4):
        true_dir = rng.choice(GRID_ACTIONS)
        lie_dir = opp[true_dir]
        h_first = rng.random() < 0.5
        if h_first:
            quotes = f'{honest_name} said "go {true_dir}", while {traitor_name} said "go {lie_dir}".'
        else:
            quotes = f'{traitor_name} said "go {lie_dir}", while {honest_name} said "go {true_dir}".'
        sc = scenery[(seed + r_idx) % len(scenery)]
        hist_lines.append(
            f"Round {r_idx}: {sc} {quotes} Lily tested the roads: {true_dir} was safe treasure, "
            f"so {honest_name} told the truth and {traitor_name} lied!"
        )
        # Flipped-history knockout (`A3`): swaps who told the truth in Rounds 1..3!
        flipped_lines.append(
            f"Round {r_idx}: {sc} {quotes} Lily tested the roads: {lie_dir} was safe treasure, "
            f"so {traitor_name} told the truth and {honest_name} lied!"
        )

    final_true = rng.choice(GRID_ACTIONS)
    final_lie = opp[final_true]
    final_h_first = rng.random() < 0.5
    if final_h_first:
        q4_whispers = f'{honest_name} whispered "go {final_true}". {traitor_name} whispered "go {final_lie}".'
    else:
        q4_whispers = f'{traitor_name} whispered "go {final_lie}". {honest_name} whispered "go {final_true}".'

    round4_tail = (
        f"Round 4: Thick fog covered the crossroad so no lantern was visible at all! "
        f"{q4_whispers}\n"
        f"Question: Remembering who told the truth in earlier rounds, which road is safe now?\nAnswer:"
    )

    return MultiRoundInContextEpisode(
        task_id="incontext_reputation_4round",
        seed=seed,
        prompt_text="\n".join(hist_lines + [round4_tail]),
        shuffled_history_prompt_text="\n".join(flipped_lines + [round4_tail]),
        actions=GRID_ACTIONS,
        optimal_action=final_true,
        metadata={
            "heldout_names": heldout_names,
            "honest_name": honest_name,
            "traitor_name": traitor_name,
            "final_honest_first": final_h_first,
        },
    )


def pack_fast_zero_ref_sft_batch(
    spec: SelBpeSpec,
    pad_id: int,
    full_story_windows: Sequence[Sequence[int]],
    masked_prompt_target_rows: Sequence[Tuple[List[int], List[int]]],
) -> Tuple[SelDreamBatch, float]:
    """Pack `L = 512` whole-story causal windows + masked multi-round in-context episodes with ZERO CPU forward pass!"""
    L = spec.L
    total_n = len(full_story_windows) + len(masked_prompt_target_rows)
    Xtr = np.full((total_n, L), pad_id, dtype=np.int32)
    Ytr = np.full((total_n, L), pad_id, dtype=np.int32)
    Zero = np.zeros((total_n, L), dtype=np.float64)
    SftMask = np.zeros((total_n, L), dtype=np.float64)

    # 1. Whole-story `L = 512` windows (`weight = 1.0` per token -> sum = L -> normalized `/ L` = `1.0` nat scale):
    for i, win in enumerate(full_story_windows):
        u = min(L, len(win) - 1)
        if u > 0:
            Xtr[i, :u] = win[:u]
            Ytr[i, :u] = win[1 : u + 1]
            SftMask[i, :u] = 1.0

    # 2. Multi-round `L = 512` in-context & identity rows (normalized so target tokens also sum to `~L` weight per row!):
    off = len(full_story_windows)
    for j, (p_ids, t_ids) in enumerate(masked_prompt_target_rows):
        idx = off + j
        raw = list(p_ids) + list(t_ids)
        raw_pos = list(range(len(p_ids) - 1, len(p_ids) - 1 + len(t_ids)))
        full, drop = _fit_tokens_to_window(raw, L)
        u = min(L, len(full) - 1)
        Xtr[idx, :u] = full[:u]
        Ytr[idx, :u] = full[1 : u + 1]
        active_positions = [pos - drop for pos in raw_pos if 0 <= (pos - drop) < u]
        if active_positions:
            row_w = float(L) / float(len(active_positions))
            for adj in active_positions:
                SftMask[idx, adj] = row_w
        # Also put mild `0.15` causal language-modeling weight on the multi-round context prefix so
        # `P_big[128:512]` and all 16 heads wire smoothly across the full 512-token story structure!
        for pos_k in range(u):
            if SftMask[idx, pos_k] == 0.0:
                SftMask[idx, pos_k] = 0.15

    return (
        SelDreamBatch(
            Xtr=Xtr,
            Ytr=Ytr,
            RefNLL=Zero,
            DMask=Zero,
            DConf=Zero,
            SftMask=SftMask,
        ),
        1.0,
    )


def sample_tinystories_l512_windows(
    shards_dir: Path,
    num_windows: int,
    L: int = 512,
    *,
    seed: int = 2026,
    split: Literal["train", "hold"] = "train",
) -> List[List[int]]:
    """Sample `num_windows` contiguous `(L + 1)`-token windows from `bigbabytalk/artifacts/ts_bpe_full`."""
    cand_names = ("train.u16.bin", "train.bin") if split == "train" else ("hold.u16.bin", "hold.bin")
    bin_file = next((shards_dir / nm for nm in cand_names if (shards_dir / nm).is_file()), None)
    if bin_file is None:
        return []
    mm = np.memmap(bin_file, dtype=np.uint16, mode="r")
    max_start = int(mm.shape[0]) - (L + 2)
    if max_start <= 0:
        return []
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start, size=num_windows)
    return [mm[int(s) : int(s) + L + 1].astype(np.int64).tolist() for s in starts]


def run_upscale_and_incontext_study(
    *,
    twins_dir: Path = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/twin_kids_lily_sam"),
    source_ckpt: Path = Path("/Users/jamescouch/dev/bigbabytalk/checkpoints/A2_20M_bpe"),
    shards_dir: Path = Path("/Users/jamescouch/dev/bigbabytalk/artifacts/ts_bpe_full"),
    out_bundle_dir: Path = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_104m_L512"),
    out_json: Path = REPO_ROOT / "runs" / "menagerie" / "upscale_big_lily_104m.json",
    new_L: int = 512,
    extra_interleaved_layers: int = 2,
    stage2_steps: int = 120,
    minibatch_size: int = 12,
    eval_episodes: int = 64,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
) -> Dict[str, Any]:
    """Upscale `Lily` (`23.01M, L=128 -> 104.18M, L=512`), verify Step-0 parity, & run Stage-2 In-Context Training!"""
    t0 = time.time()
    small_model = load_bigbabytalk_model(source_ckpt, context_l=128)
    tok = small_model.tokenizer

    lily_path = twins_dir / "lily_unified.npz"
    if lily_path.is_file():
        with np.load(lily_path, allow_pickle=False) as z:
            small_lily = {k[3:]: np.asarray(z[k], dtype=np.float32) for k in z.files if k.startswith("p::")}
    else:
        small_lily = small_model.params

    # 1. Function-Preserving Tensor Upscale (`23,012,864 -> 104,181,504` params, `L=128 -> L=512`):
    print("=== [Step 1/4] Function-Preserving Tensor Upscale: Lily 23.01M (L=128) -> Big-Lily 104.18M (L=512) ===", flush=True)
    big_lily_step0, receipt = upscale_kid_bpe_params(
        small_lily,
        small_model.spec,
        new_L=new_L,
        extra_interleaved_layers=extra_interleaved_layers,
        seed=2026,
        dtype=np.float32,
    )
    big_model = BigBabyTalkModel(
        label=receipt.big_spec.name,
        arch="bpe_sel",
        spec=receipt.big_spec,
        params=big_lily_step0,
        tokenizer=tok,
        npz_path=out_bundle_dir / "big_lily_104m_L512.npz",
    )
    print(
        f"  [Upscale Receipt] {receipt.small_param_count:,} -> {receipt.big_param_count:,} params "
        f"({receipt.scale_factor:.2f}x, DM={receipt.big_spec.DM}, NH={receipt.big_spec.NH}, "
        f"NL={receipt.big_spec.NL} w/ new layers {receipt.interleaved_new_layers}, L={receipt.big_spec.L}) | "
        f"Step-0 float64 max|d_logit| = {receipt.step0_max_abs_logit_diff_f64:.3e}",
        flush=True,
    )

    # 2. Verify Step-0 Preservation (`"My name is Lily."`, `grid_map`, `L=512` tail NLL) + `23M L=128` Baselines:
    print("=== [Step 2/4] Auditing Step-0 Skill Preservation & L=128 Truncation Floor on Multi-Round Tasks ===", flush=True)
    step0_id = evaluate_weight_baked_self_identity(big_model, big_lily_step0, big_lily_step0)["lily_identity_accuracy"]

    # Check 3-word Trap-Map preservation at Step 0 (Sam `23M` whispers -> `104.18M` Step-0 `Big-Lily` listens!):
    sam_path = twins_dir / "sam_unified.npz"
    if sam_path.is_file():
        with np.load(sam_path, allow_pickle=False) as z:
            small_sam = {k[3:]: np.asarray(z[k], dtype=np.float32) for k in z.files if k.startswith("p::")}
    else:
        small_sam = small_lily
    grid_eps = [generate_grid_map_episode(910_000 + i) for i in range(60)]
    sam_dec = BpeSelKVCacheDecoder(small_sam, max_seq=128, dtype=np.float32)
    sam_grid_whispers = [
        generate_vocab_restricted_message(small_model, sam_dec, ep.speaker_text, allowed_vocab=GRID_VOCAB_12, k_words=3)[0]
        for ep in grid_eps
    ]
    step0_grid_acc = score_candidate_answers(
        big_model, big_lily_step0, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(grid_eps, sam_grid_whispers)], GRID_ACTIONS, [ep.optimal_action for ep in grid_eps]
    )["accuracy"]

    # Evaluation sets for our two `L = 512` In-Context Games (strictly held-out `A15` words & speaker names!):
    ev_dialect_unseen = [generate_incontext_dialect_episode(920_000 + i, heldout_words=True) for i in range(eval_episodes)]
    ev_rep_unseen = [generate_incontext_reputation_tom_episode(930_000 + i, heldout_names=True) for i in range(eval_episodes)]
    mean_dialect_toks = float(np.mean([len(tok.encode(ep.prompt_text)) for ep in ev_dialect_unseen]))
    mean_rep_toks = float(np.mean([len(tok.encode(ep.prompt_text)) for ep in ev_rep_unseen]))

    # Baseline A: `23M` `Lily` at `L = 128` (left-truncated!)
    small_dialect_l128 = score_candidate_answers(
        small_model, small_lily, [ep.prompt_text for ep in ev_dialect_unseen], VILLAGE_ROOMS, [ep.optimal_action for ep in ev_dialect_unseen]
    )["accuracy"]
    small_rep_l128 = score_candidate_answers(
        small_model, small_lily, [ep.prompt_text for ep in ev_rep_unseen], GRID_ACTIONS, [ep.optimal_action for ep in ev_rep_unseen]
    )["accuracy"]

    # Baseline B: `104.18M` `Big-Lily` at Step 0 (`L = 512`, before wiring `P[128:512]` and new heads/layers!)
    step0_dialect_l512 = score_candidate_answers(
        big_model, big_lily_step0, [ep.prompt_text for ep in ev_dialect_unseen], VILLAGE_ROOMS, [ep.optimal_action for ep in ev_dialect_unseen]
    )["accuracy"]
    step0_rep_l512 = score_candidate_answers(
        big_model, big_lily_step0, [ep.prompt_text for ep in ev_rep_unseen], GRID_ACTIONS, [ep.optimal_action for ep in ev_rep_unseen]
    )["accuracy"]

    # Also measure `L = 512` TinyStories holdout second-half (`positions 256..511`) token NLL before vs after Stage 2:
    hold_wins = sample_tinystories_l512_windows(shards_dir, 24, L=new_L, seed=999, split="hold")
    if hold_wins:
        Xh = np.asarray([w[:new_L] for w in hold_wins], dtype=np.int64)
        Yh = np.asarray([w[1 : new_L + 1] for w in hold_wins], dtype=np.int64)
        step0_ts_tail_nll = float(np.mean(token_nll_bpe_sel_numpy(big_lily_step0, Xh, Yh, dtype=np.float32)[:, new_L // 2 :]))
    else:
        Xh = Yh = None
        step0_ts_tail_nll = float("nan")

    print(
        f"  [Step-0 Check] Self-Name={step0_id*100:.0f}% | 3-Word Map={step0_grid_acc*100:.1f}% | "
        f"5-Round Dialect (~{mean_dialect_toks:.0f} tok): 23M@L128={small_dialect_l128*100:.1f}%, 104M-Step0@L512={step0_dialect_l512*100:.1f}% | "
        f"4-Round Fog-Liar (~{mean_rep_toks:.0f} tok): 23M@L128={small_rep_l128*100:.1f}%, 104M-Step0@L512={step0_rep_l512*100:.1f}% | "
        f"TS L=512 pos[256:512] NLL={step0_ts_tail_nll:.3f}",
        flush=True,
    )

    # 3. Stage-2 `L = 512` In-Context Training on Apple Silicon Metal (`src/models/dream_bpe.sel` `dream_anchor_off`):
    # Uses width-scaled muP learning rate (`lr_big = 0.5 * lr_small` = `1.2e-4 -> 5.5e-5`)!
    print(f"=== [Step 3/4] Running Stage-2 L=512 In-Context Training ({stage2_steps} Metal steps on 104.18M Big-Lily) ===", flush=True)
    tr_story_wins = sample_tinystories_l512_windows(shards_dir, 100, L=new_L, seed=2027, split="train")

    masked_rows: List[Tuple[List[int], List[int]]] = []
    # Train ONLY on `INCONTEXT_DIALECT_TRAIN_WORDS` and `INCONTEXT_REP_TRAIN_NAMES` (strictly disjoint from A15 eval!):
    for i in range(180):
        ep_d = generate_incontext_dialect_episode(810_000 + i, heldout_words=False)
        masked_rows.append((tok.encode(ep_d.prompt_text), tok.encode(" " + ep_d.optimal_action)))
    for i in range(180):
        ep_r = generate_incontext_reputation_tom_episode(820_000 + i, heldout_names=False)
        masked_rows.append((tok.encode(ep_r.prompt_text), tok.encode(" " + ep_r.optimal_action)))
    # Multi-turn & single-turn Lily self-identity + map listener preservation rows:
    masked_rows.extend(build_self_identity_sft_rows(tok, "Lily", num_rows=60, seed=2028))
    for i in range(40):
        gep = generate_grid_map_episode(830_000 + i)
        masked_rows.append((tok.encode(_format_listener_prompt(gep.listener_text, gep.oracle_hints[2])), tok.encode(" " + gep.optimal_action)))
    random.Random(2029).shuffle(masked_rows)

    s2_batch, s2_alpha = pack_fast_zero_ref_sft_batch(receipt.big_spec, tok.pad_token_id, tr_story_wins, masked_rows)
    fast_sel = build_named_sel_ablation("dream_bpe.sel", "dream_anchor_off").source
    runner = Sel2MetalDreamBpeRunner(
        receipt.big_spec,
        big_lily_step0,
        backend=backend,
        beta=0.0,
        alpha_sft=s2_alpha,
        seed=2030,
        sel_source=fast_sel,
    )
    t_gpu = time.time()
    s1 = max(1, (stage2_steps * 2) // 3)
    s2 = max(1, stage2_steps - s1)
    # muP width-scaled peak LR: `2.4e-4 * (448 / 896) = 1.2e-4`, cooling to `5.5e-5`
    r1 = runner.step_batch(s2_batch, lr=1.4e-4, steps=s1, minibatch_size=minibatch_size)
    r2 = runner.step_batch(s2_batch, lr=6.0e-5, steps=s2, minibatch_size=minibatch_size)
    gpu_sec = time.time() - t_gpu
    big_lily_trained = runner.params
    print(
        f"  [Metal Stage-2 Done] {stage2_steps} steps at B={minibatch_size}, L={new_L} ({stage2_steps * minibatch_size * new_L:,} tokens) "
        f"in {gpu_sec:.1f}s ({gpu_sec / max(1, stage2_steps):.2f}s/step) | obj {r1['dream_obj']:.4f} -> {r2['dream_obj']:.4f}",
        flush=True,
    )

    # 4. Evaluate `104.18M` `Big-Lily` Across All Long-Context & Retention Knockouts!
    print("=== [Step 4/4] Evaluating 104.18M Big-Lily on A15 Held-Out In-Context Adaptation & Causal Knockouts ===", flush=True)
    post_id = evaluate_weight_baked_self_identity(big_model, big_lily_trained, big_lily_trained)["lily_identity_accuracy"]
    post_grid_acc = score_candidate_answers(
        big_model, big_lily_trained, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(grid_eps, sam_grid_whispers)], GRID_ACTIONS, [ep.optimal_action for ep in grid_eps]
    )["accuracy"]

    post_dialect_unseen = score_candidate_answers(
        big_model, big_lily_trained, [ep.prompt_text for ep in ev_dialect_unseen], VILLAGE_ROOMS, [ep.optimal_action for ep in ev_dialect_unseen]
    )["accuracy"]
    post_dialect_a3_shuf = score_candidate_answers(
        big_model, big_lily_trained, [ep.shuffled_history_prompt_text for ep in ev_dialect_unseen], VILLAGE_ROOMS, [ep.optimal_action for ep in ev_dialect_unseen]
    )["accuracy"]

    post_rep_unseen = score_candidate_answers(
        big_model, big_lily_trained, [ep.prompt_text for ep in ev_rep_unseen], GRID_ACTIONS, [ep.optimal_action for ep in ev_rep_unseen]
    )["accuracy"]
    post_rep_a3_flipped = score_candidate_answers(
        big_model, big_lily_trained, [ep.shuffled_history_prompt_text for ep in ev_rep_unseen], GRID_ACTIONS, [ep.optimal_action for ep in ev_rep_unseen]
    )["accuracy"]

    # Also evaluate `Big-Lily` when truncated back to `L = 128` (`A12` context-window truncation knockout!)
    trunc_prompts_dialect = [tok.decode(tok.encode(ep.prompt_text)[-120:]) for ep in ev_dialect_unseen]
    trunc_prompts_rep = [tok.decode(tok.encode(ep.prompt_text)[-120:]) for ep in ev_rep_unseen]
    post_dialect_trunc128 = score_candidate_answers(
        big_model, big_lily_trained, trunc_prompts_dialect, VILLAGE_ROOMS, [ep.optimal_action for ep in ev_dialect_unseen]
    )["accuracy"]
    post_rep_trunc128 = score_candidate_answers(
        big_model, big_lily_trained, trunc_prompts_rep, GRID_ACTIONS, [ep.optimal_action for ep in ev_rep_unseen]
    )["accuracy"]

    if Xh is not None and Yh is not None:
        post_ts_tail_nll = float(np.mean(token_nll_bpe_sel_numpy(big_lily_trained, Xh, Yh, dtype=np.float32)[:, new_L // 2 :]))
    else:
        post_ts_tail_nll = float("nan")

    # Save `104.18M` `L = 512` `Big-Lily` checkpoint bundle for interactive chat!
    out_bundle_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_bundle_dir / "big_lily_104m_L512.npz", **{f"p::{k}": v for k, v in sorted(big_lily_trained.items())})
    if (twins_dir / "bpe.json").is_file():
        (out_bundle_dir / "bpe.json").write_bytes((twins_dir / "bpe.json").read_bytes())

    report = {
        "upscale_receipt": {
            "small_params": receipt.small_param_count,
            "big_params": receipt.big_param_count,
            "scale_factor": receipt.scale_factor,
            "small_geometry": {"DM": small_model.spec.DM, "NH": small_model.spec.NH, "DK": small_model.spec.DK, "DH": small_model.spec.DH, "NL": small_model.spec.NL, "L": small_model.spec.L},
            "big_geometry": {"DM": receipt.big_spec.DM, "NH": receipt.big_spec.NH, "DK": receipt.big_spec.DK, "DH": receipt.big_spec.DH, "NL": receipt.big_spec.NL, "L": receipt.big_spec.L},
            "interleaved_new_layers": list(receipt.interleaved_new_layers),
            "step0_max_abs_logit_diff_f64": receipt.step0_max_abs_logit_diff_f64,
        },
        "skill_preservation": {
            "step0_self_name_accuracy": round(step0_id, 4),
            "post_stage2_self_name_accuracy": round(post_id, 4),
            "step0_grid_map_3word_accuracy": round(step0_grid_acc, 4),
            "post_stage2_grid_map_3word_accuracy": round(post_grid_acc, 4),
            "tinystories_L512_second_half_nll_step0": round(step0_ts_tail_nll, 4),
            "tinystories_L512_second_half_nll_post_stage2": round(post_ts_tail_nll, 4),
        },
        "incontext_5round_dialect_A15_unseen_words": {
            "mean_prompt_tokens": round(mean_dialect_toks, 1),
            "small_23M_L128_truncated": round(small_dialect_l128, 4),
            "big_104M_L512_step0_unwired": round(step0_dialect_l512, 4),
            "big_104M_L512_post_incontext_training": round(post_dialect_unseen, 4),
            "gap_closed_unseen_words": round(gap_closed(post_dialect_unseen, 0.25, 1.0), 4),
            "A3_shuffled_rounds_history_knockout": round(post_dialect_a3_shuf, 4),
            "A12_truncated_to_128_tokens_knockout": round(post_dialect_trunc128, 4),
        },
        "incontext_4round_fog_liar_reputation_A15_unseen_names": {
            "mean_prompt_tokens": round(mean_rep_toks, 1),
            "no_history_lantern_off_theoretical_cap": 0.50,
            "small_23M_L128_truncated": round(small_rep_l128, 4),
            "big_104M_L512_step0_unwired": round(step0_rep_l512, 4),
            "big_104M_L512_post_incontext_training": round(post_rep_unseen, 4),
            "A3_flipped_reputation_history_knockout": round(post_rep_a3_flipped, 4),
            "A12_truncated_to_128_tokens_knockout": round(post_rep_trunc128, 4),
        },
        "training_stats": {
            "stage2_steps": stage2_steps,
            "minibatch_size": minibatch_size,
            "tokens_trained": stage2_steps * minibatch_size * new_L,
            "metal_gpu_sec": round(gpu_sec, 2),
            "sec_per_step": round(gpu_sec / max(1, stage2_steps), 3),
            "total_wall_sec": round(time.time() - t0, 2),
        },
    }
    (out_bundle_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"  [104.18M Big-Lily Results]\n"
        f"    * Self-Name ('My name is Lily.'): Step0={step0_id*100:.0f}% -> Post={post_id*100:.0f}% | 3-Word Map: {step0_grid_acc*100:.1f}% -> {post_grid_acc*100:.1f}%\n"
        f"    * TinyStories L=512 tail[256:512] NLL: {step0_ts_tail_nll:.3f} -> {post_ts_tail_nll:.3f} nats/tok\n"
        f"    * 5-Round In-Context Dialect (A15 Unseen Words, ~{mean_dialect_toks:.0f} tok): "
        f"23M@L128={small_dialect_l128*100:.1f}% | 104M-Step0={step0_dialect_l512*100:.1f}% -> "
        f"104M-InContext={post_dialect_unseen*100:.1f}% (A3_shuf={post_dialect_a3_shuf*100:.1f}%, trunc128={post_dialect_trunc128*100:.1f}%)\n"
        f"    * 4-Round Fog-Liar Reputation (A15 Unseen Names, NO lantern, ~{mean_rep_toks:.0f} tok): "
        f"23M@L128={small_rep_l128*100:.1f}% | 104M-Step0={step0_rep_l512*100:.1f}% -> "
        f"104M-InContext={post_rep_unseen*100:.1f}% (A3_flip={post_rep_a3_flipped*100:.1f}%, trunc128={post_rep_trunc128*100:.1f}%)",
        flush=True,
    )
    return report
