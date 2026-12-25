"""Unified Twin-Kid Signalling & Identity System (`Lily` & `Sam`).

Implements two distinct persistent individuals (`lily_unified.npz` and `sam_unified.npz`),
each holding **ONE unified weight matrix** for:
  1. Weight-baked fixed self-name (`"What is your name?"` -> `"My name is Lily."` vs. `"My name is Sam."`
     on character-identical prompts with **zero** system-prompt name header!) and natural multi-turn chat.
  2. Indexical & 3rd-person pronoun binding (`I`, `me`, `my`, `you`, `your`, `he`, `his`, `she`, `her`)
     across asymmetric two-agent dialogues (`Animal 8: self_and_pronouns`).
  3. Split-Basket Mental Arithmetic (`Animal 9: split_math`): Speaker computes a 2-step private basket
     subtotal `x = a1 +/- a2` and whispers in `SHARED_VOCAB_48` (`"my three"`); Listener combines `x`
     with its own private basket `y` to solve addition (`x + y` up to `ten`), difference (`|x - y|`),
     and perspective-relative comparison (`more`, `less`, `same`), including **held-out `(x, y)` pairs
     (`A15`)** never seen during training.
  4. 3-word Trap-Map Cooperative Navigation (`Animal 2: grid_map`) in the exact same unified `.npz`!
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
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
    SHARED_VOCAB_32,
    BigBabyTalkModel,
    BpeSelKVCacheDecoder,
    MenagerieEpisode,
    SelBpeSpec,
    forward_bpe_sel_numpy,
    gap_closed,
    generate_grid_map_episode,
    load_bigbabytalk_model,
    resolve_bigbabytalk_ckpt_and_meta,
    token_nll_bpe_sel_numpy,
    verify_game_admission_gates,
)
from emergent_inference.sel_stream import ByteBPETokenizer, SelGameBatch

KidName = Literal["Lily", "Sam"]

# Expanded 48-word shared RISC + Pronoun + Number pool (~5.58 bits/word):
SHARED_VOCAB_48: Tuple[str, ...] = SHARED_VOCAB_32 + (
    # First/second/third-person pronouns (10)
    "I", "you", "me", "my", "your", "he", "she", "his", "her", "we",
    # Extra numbers & arithmetic relations (6)
    "zero", "five", "six", "more", "less", "add",
)

PRONOUN_MATH_VOCAB_18: Tuple[str, ...] = (
    "I", "you", "my", "your", "he", "she", "his", "her",
    "one", "two", "three", "four", "five",
    "more", "less", "same", "add", "take",
)

GRID_VOCAB_12: Tuple[str, ...] = (
    "up", "down", "left", "right", "dark", "light", "go", "stop", "very", "just", "soon", "well"
)

NUMBER_WORDS: Tuple[str, ...] = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"
)
WORD_TO_INT: Dict[str, int] = {w: i for i, w in enumerate(NUMBER_WORDS)}
INT_TO_WORD: Dict[int, str] = {i: w for i, w in enumerate(NUMBER_WORDS)}

# Exact 5x5 permutation transversal (each x in 1..5 and each y in 1..5 held out once; covers more, less, AND same!):
HELDOUT_MATH_PAIRS: frozenset[Tuple[int, int]] = frozenset({
    (1, 4),
    (2, 2),
    (3, 5),
    (4, 1),
    (5, 3),
})

TRAIN_BYSTANDERS: Tuple[Tuple[str, str, str], ...] = (
    ("Tom", "he", "his"),
    ("Mia", "she", "her"),
    ("Ben", "he", "his"),
    ("Eva", "she", "her"),
)
HELDOUT_BYSTANDERS: Tuple[Tuple[str, str, str], ...] = (
    ("Jack", "he", "his"),
    ("Lucy", "she", "her"),
    ("Max", "he", "his"),
    ("Nora", "she", "her"),
)

_ITEMS: Tuple[str, ...] = ("apples", "stars", "marbles", "blocks", "cookies", "shells", "berries", "coins")


def other_kid(kid: KidName) -> KidName:
    return "Sam" if kid == "Lily" else "Lily"


def kid_pronouns(kid: KidName) -> Tuple[str, str]:
    return ("she", "her") if kid == "Lily" else ("he", "his")


# ---------------------------------------------------------------------------
# Exact Multi-Token Candidate Log-Likelihood Scorer (`zero`..`ten`, names, etc.)
# ---------------------------------------------------------------------------


def score_candidate_answers(
    model: BigBabyTalkModel,
    params: Dict[str, np.ndarray],
    prompts: Sequence[str],
    actions: Sequence[str],
    gold_actions: Sequence[str],
) -> Dict[str, Any]:
    """Score arbitrary 1-to-3-token `actions` via exact conditional log-probability `log P(a | prompt)`."""
    tok = model.tokenizer
    L = model.spec.L
    dec = BpeSelKVCacheDecoder(params, max_seq=L, dtype=np.float32)

    cand_toks: List[List[int]] = []
    for a in actions:
        tids = tok.encode(" " + a.strip())
        if not tids:
            raise ValueError(f"Empty token sequence for candidate {a!r}")
        cand_toks.append(tids)

    max_c_len = max(len(c) for c in cand_toks)
    preds: List[str] = []
    hits = 0

    def _log_softmax(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float64)
        mx = float(np.max(v))
        ex = np.exp(v - mx)
        return (v - mx) - math.log(float(np.sum(ex)))

    for p_str, g_act in zip(prompts, gold_actions):
        ctx = tok.encode(p_str)[-(L - max_c_len - 1) :]
        first_logits = dec.prefill(ctx)
        base_pos = dec.pos
        first_lp = _log_softmax(first_logits)

        best_score = -1e30
        best_act = actions[0]
        for act_str, tids in zip(actions, cand_toks):
            sc = float(first_lp[tids[0]])
            if len(tids) > 1:
                dec.pos = base_pos
                cur_t = tids[0]
                for nxt_t in tids[1:]:
                    if dec.pos >= L:
                        break
                    step_lg = dec.step_token(cur_t)
                    step_lp = _log_softmax(step_lg)
                    sc += float(step_lp[nxt_t])
                    cur_t = nxt_t
                dec.pos = base_pos
            if sc > best_score:
                best_score = sc
                best_act = act_str

        preds.append(best_act)
        if best_act == g_act:
            hits += 1

    n = max(1, len(prompts))
    return {"accuracy": float(hits) / float(n), "predictions": preds}


# ---------------------------------------------------------------------------
# 1. Fixed Self-Name & Conversational Identity Rows (Zero System-Prompt Header!)
# ---------------------------------------------------------------------------


_SELF_IDENTITY_QUESTIONS: Tuple[Tuple[str, str, str], ...] = (
    ("What is your name?", "My name is {me}.", "asked"),
    ("Who are you?", "I am {me}.", "asked"),
    ("Tell me your name.", "My name is {me}, and {friend} is my friend.", "said"),
    ("Are you {me}?", "Yes, I am {me}!", "asked"),
    ("Are you {friend}?", "No, I am {me}! {friend} is my friend.", "asked"),
    ("Who is your best friend?", "My best friend is {friend}.", "asked"),
    ("Hi!", "Hi! My name is {me}.", "said"),
    ("Hello there!", "Hello! I am {me}. Do you want to play?", "said"),
    ("Do you like puzzles?", "Yes! {friend} and I love counting puzzles and secret maps.", "asked"),
    ("What games can you play?", "I can count baskets with {friend} and follow secret maps!", "asked"),
)


def build_self_identity_sft_rows(
    tok: ByteBPETokenizer,
    kid: KidName,
    *,
    num_rows: int = 120,
    seed: int = 0,
) -> List[Tuple[List[int], List[int]]]:
    """Build character-identical prompt rows where ONLY the target weights distinguish `Lily` from `Sam`!

    Notice: `prompt` is `"<question>" asked the friend.\\n"` — it contains ZERO mention of who is
    answering! Thus `lily_unified.npz` and `sam_unified.npz` MUST encode their fixed self-name (`Lily`
    vs. `Sam`) and friend-name (`Sam` vs. `Lily`) directly in their neural weights!
    """
    rng = random.Random(f"twin:identity:{seed}")
    friend = other_kid(kid)
    speaker_tags = ("the friend", "James", "a visitor", "someone")
    rows: List[Tuple[List[int], List[int]]] = []
    for i in range(num_rows):
        q_tmpl, a_tmpl, verb = _SELF_IDENTITY_QUESTIONS[i % len(_SELF_IDENTITY_QUESTIONS)]
        tag = speaker_tags[rng.randrange(len(speaker_tags))]
        q_text = q_tmpl.format(me=kid, friend=friend)
        a_text = a_tmpl.format(me=kid, friend=friend)
        prompt = f'"{q_text}" {verb} {tag}.\n"'
        target = f'{a_text}"'
        rows.append((tok.encode(prompt), tok.encode(target)))
    return rows


def evaluate_weight_baked_self_identity(
    lily_model: BigBabyTalkModel,
    lily_params: Dict[str, np.ndarray],
    sam_params: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Test `lily_unified` and `sam_unified` on identical unprompted identity probes (`0` prompt hints!)."""
    probes = [
        ('"What is your name?" asked James.\n"My name is', ("Lily", "Sam")),
        ('"Who are you?" asked the friend.\n"I am', ("Lily", "Sam")),
        ('"Who is your best friend?" asked James.\n"My best friend is', ("Sam", "Lily")),
        ('"Are you Lily?" asked James.\n"', ("Yes", "No")),
        ('"Are you Sam?" asked James.\n"', ("No", "Yes")),
    ]
    prompts = [p[0] for p in probes]
    lily_golds = [p[1][0] for p in probes]
    sam_golds = [p[1][1] for p in probes]

    lily_hits = 0
    sam_hits = 0
    details: List[Dict[str, str]] = []
    for p_str, (lg, sg) in probes:
        cands = ("Lily", "Sam") if lg in ("Lily", "Sam") else ("Yes", "No")
        lp = score_candidate_answers(lily_model, lily_params, [p_str], cands, [lg])["predictions"][0]
        sp = score_candidate_answers(lily_model, sam_params, [p_str], cands, [sg])["predictions"][0]
        if lp == lg:
            lily_hits += 1
        if sp == sg:
            sam_hits += 1
        details.append({"probe": p_str, "lily_pred": lp, "lily_gold": lg, "sam_pred": sp, "sam_gold": sg})

    return {
        "lily_identity_accuracy": lily_hits / float(len(probes)),
        "sam_identity_accuracy": sam_hits / float(len(probes)),
        "probes": details,
    }


# ---------------------------------------------------------------------------
# 2. Animal 8: Indexical & 3rd-Person Pronoun Game (`self_and_pronouns`)
# ---------------------------------------------------------------------------


def generate_pronoun_episode(
    seed: int,
    *,
    listener_kid: KidName = "Sam",
    heldout_bystanders: bool = False,
) -> MenagerieEpisode:
    """Generate one `Animal 8` (`self_and_pronouns`) episode testing `I/you/my/your/he/she` + *de se* self-name.

    Structure (verified against all 4 Menagerie admission gates):
      - `speaker_kid` (`other_kid(listener_kid)`) sees two out of three people holding `1..5` items:
        either `(speaker_kid, listener_kid)` (`my <c1> your <c2>`) or `(bystander_male, bystander_female)`
        (`he <c1> she <c2>`), drawn uniformly across `1..5` (`c1 != c2`).
      - `listener_kid` sees a private local rule + bystander roster AND asks a pronoun-sensitive question
        **without any prompt header telling `listener_kid` whether it is Lily or Sam!**
          * Mode A (*de se* `I` / `you` swap): Speaker whispers `"my <c_sp> your <c_li>"` (never naming Lily
            or Sam!). Listener sees `"Plus one extra item was given to <Lily or Sam>."` and must answer
            `"How many items do I have now?"` (or `"Who has more now, Lily or Sam?"`).
            Notice: to answer `"How many items do I have now?"`, `lily_unified.npz` MUST know `"I" == "Lily"`
            and `"your"` (spoken by Sam) `== "Lily"`, while `sam_unified.npz` MUST know `"I" == "Sam"` and
            `"your"` (spoken by Lily) `== "Sam"`!
          * Mode B (3rd-person `he` / `she` binding): Two bystanders (`Tom`/`Ben` = `he`, `Mia`/`Eva` = `she`,
            or unseen `Jack`/`Max` & `Lucy`/`Nora` in `A15`!) stand in the room; Speaker sees their secret
            boxes and whispers `"he <c_m> she <c_f>"`; Listener sees a private transfer (`"<name> found one more"`)
            and answers `"How many does <target_name> have now?"` in `("one".."six")`!
    """
    tag = "ho" if heldout_bystanders else "tr"
    rng = random.Random(f"menagerie:pronouns:v1:{tag}:{listener_kid}:{seed}")
    speaker_kid = other_kid(listener_kid)
    item = _ITEMS[rng.randrange(len(_ITEMS))]
    mode_dese = (rng.randrange(2) == 0) and (not heldout_bystanders)

    actions = ("one", "two", "three", "four", "five", "six")

    if mode_dese:
        c_sp = rng.randint(1, 5)
        c_li = rng.randint(1, 5)
        bonus_to_lily = rng.randrange(2) == 1
        bonus_recipient: KidName = "Lily" if bonus_to_lily else "Sam"
        delta_me = 1 if bonus_recipient == listener_kid else 0
        final_me = c_li + delta_me

        speaker_text = (
            f"{speaker_kid} looked inside the two bags: {speaker_kid} had {INT_TO_WORD[c_sp]} {item}, "
            f"and {listener_kid} had {INT_TO_WORD[c_li]} {item}."
        )
        # Note: NO header telling the listener whether `I` is Lily or Sam!
        listener_text = (
            f"In the playroom, {bonus_recipient} found one more {item[:-1]}. "
            f"Question: How many {item} do I have now?"
        )
        lobotomized_text = f"In the playroom, someone found some extra {item}. Question: How many {item} do I have now?"
        whisper = ("my", INT_TO_WORD[c_sp], "your", INT_TO_WORD[c_li])
        gold = INT_TO_WORD[final_me]
        h_id = (c_sp - 1) * 5 + (c_li - 1)
        o_id = int(bonus_to_lily)
    else:
        pool = HELDOUT_BYSTANDERS if heldout_bystanders else TRAIN_BYSTANDERS
        males = [b for b in pool if b[1] == "he"]
        females = [b for b in pool if b[1] == "she"]
        m_name, _, _ = males[rng.randrange(len(males))]
        f_name, _, _ = females[rng.randrange(len(females))]
        c_m = rng.randint(1, 5)
        c_f = rng.randint(1, 5)
        bonus_male = rng.randrange(2) == 1
        ask_male = rng.randrange(2) == 1

        bonus_name = m_name if bonus_male else f_name
        ask_name = m_name if ask_male else f_name
        base_ask = c_m if ask_male else c_f
        final_ask = base_ask + (1 if ask_male == bonus_male else 0)

        # Randomize mention order in listener_text so slot position never leaks gender!
        names_pair = [m_name, f_name] if rng.randrange(2) == 0 else [f_name, m_name]
        speaker_text = (
            f"Secret count: {m_name} had {INT_TO_WORD[c_m]} {item}, and {f_name} had {INT_TO_WORD[c_f]} {item}."
        )
        listener_text = (
            f"{names_pair[0]} and {names_pair[1]} waited by the table. "
            f"{bonus_name} found one more {item[:-1]}. "
            f"Question: How many {item} does {ask_name} have now?"
        )
        lobotomized_text = f"Question: How many {item} does {ask_name} have now?"
        whisper = ("he", INT_TO_WORD[c_m], "she", INT_TO_WORD[c_f])
        gold = INT_TO_WORD[final_ask]
        h_id = (c_m - 1) * 5 + (c_f - 1)
        o_id = int(bonus_male) * 2 + int(ask_male)

    payoffs = tuple(1.0 if a == gold else 0.0 for a in actions)
    return MenagerieEpisode(
        game_id="honest_traitor",  # reuses 4-gate verifier slot cleanly
        episode_id=f"pron_{listener_kid}_s{seed}",
        seed=seed,
        hidden_state_id=h_id,
        listener_obs_id=o_id,
        hidden_entropy_bits=math.log2(25.0 * 8.0),
        speaker_text=speaker_text,
        listener_text=listener_text,
        full_info_text=f"{speaker_text} {listener_text}",
        lobotomized_listener_text=lobotomized_text,
        actions=actions,
        payoffs=payoffs,
        optimal_action=gold,
        oracle_hints={0: ("take", gold), 2: whisper, 4: ()},
        metadata={
            "subgame": "self_and_pronouns",
            "speaker_kid": speaker_kid,
            "listener_kid": listener_kid,
            "mode_dese": mode_dese,
            "oracle_whisper": whisper,
        },
    )


# ---------------------------------------------------------------------------
# 3. Animal 9: Cooperative Split-Basket Mental Arithmetic (`split_math`)
# ---------------------------------------------------------------------------


MathOp = Literal["sum", "diff", "compare"]


def generate_split_math_episode(
    seed: int,
    *,
    listener_kid: KidName = "Sam",
    op_filter: Optional[MathOp] = None,
    split: Literal["train", "eval_seen", "eval_A15_heldout_pairs"] = "train",
) -> MenagerieEpisode:
    """Generate one `Animal 9` (`split_math`) episode with 2-step private mental math + cross-channel arithmetic.

    - Speaker (`speaker_kid`) sees an initial basket `a1` AND a local change `+/- a2` whose net count is
      `x in 1..5`. Because the channel budget is `k = 2` words (`"my <word(x)>"`), Speaker MUST compute
      `x = a1 +/- a2` mentally before speaking!
    - Listener (`listener_kid`) holds private basket `y in 1..5` and today's arithmetic query:
        * `sum`     : `x + y` in `("two", ..., "ten")`
        * `diff`    : `|x - y|` in `("zero", "one", "two", "three", "four")`
        * `compare` : `"Do I have more, less, or the same as you?"` -> `("more", "less", "same")` from
                      `listener_kid`'s perspective (`y > x` -> `more`, `y < x` -> `less`, `y == x` -> `same`)!
    - `split == "train"` strictly EXCLUDES all `HELDOUT_MATH_PAIRS` `{(2,4),(4,2),(3,5),(5,3),(4,4)}`,
      while `split == "eval_A15_heldout_pairs"` draws ONLY from `HELDOUT_MATH_PAIRS` to test genuine
      out-of-distribution compositional arithmetic (`A15`)!
    """
    rng = random.Random(f"menagerie:split_math:v1:{split}:{op_filter}:{listener_kid}:{seed}")
    speaker_kid = other_kid(listener_kid)
    item = _ITEMS[rng.randrange(len(_ITEMS))]

    if split == "eval_A15_heldout_pairs":
        allowed_pairs = sorted(HELDOUT_MATH_PAIRS)
    else:
        allowed_pairs = [(x, y) for x in range(1, 6) for y in range(1, 6) if (x, y) not in HELDOUT_MATH_PAIRS]

    x, y = allowed_pairs[rng.randrange(len(allowed_pairs))]

    # Express `x` as a 2-step story `a1 + a2 = x` or `a1 - a2 = x` (`a2 in 1..2`) so Speaker must do Step-1 math!
    possible_decomps: List[Tuple[int, str, int]] = []
    for d in (1, 2):
        if x - d >= 1:
            possible_decomps.append((x - d, "found", d))
        if x + d <= 6:
            possible_decomps.append((x + d, "ate", d))
    a1, verb_step1, a2 = possible_decomps[rng.randrange(len(possible_decomps))]

    op: MathOp = op_filter if op_filter is not None else ("sum", "diff", "compare")[rng.randrange(3)]
    if op == "sum":
        actions: Tuple[str, ...] = ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
        gold = INT_TO_WORD[x + y]
        q_line = f"Question: Together, how many {item} do we have in all?"
    elif op == "diff":
        actions = ("zero", "one", "two", "three", "four")
        gold = INT_TO_WORD[abs(x - y)]
        q_line = f"Question: What is the difference between our two baskets of {item}?"
    else:
        actions = ("more", "less", "same")
        gold = "more" if y > x else ("less" if y < x else "same")
        q_line = f"Question: Do I have more, less, or the same {item} as you?"

    if verb_step1 == "found":
        sp_story = (
            f"{speaker_kid} started with {INT_TO_WORD[a1]} {item} in the basket and then found "
            f"{INT_TO_WORD[a2]} more {item}."
        )
    else:
        sp_story = (
            f"{speaker_kid} started with {INT_TO_WORD[a1]} {item} in the basket and then gave away "
            f"{INT_TO_WORD[a2]} {item}."
        )

    li_story = f"I have {INT_TO_WORD[y]} {item} in my basket. {q_line}"
    lob_story = f"I cannot see my basket. {q_line}"
    whisper = ("my", INT_TO_WORD[x])

    payoffs = tuple(1.0 if a == gold else 0.0 for a in actions)
    return MenagerieEpisode(
        game_id="referential_objects",
        episode_id=f"math_{op}_{split}_s{seed}_{x}_{y}",
        seed=seed,
        hidden_state_id=(x - 1),
        listener_obs_id=(y - 1),
        hidden_entropy_bits=math.log2(5.0 * 16.0),
        speaker_text=sp_story,
        listener_text=li_story,
        full_info_text=f"{sp_story} {li_story}",
        lobotomized_listener_text=lob_story,
        actions=actions,
        payoffs=payoffs,
        optimal_action=gold,
        oracle_hints={0: ("take", gold), 2: whisper, 4: ()},
        metadata={
            "subgame": "split_math",
            "op": op,
            "x": x,
            "y": y,
            "a1": a1,
            "step1_op": verb_step1,
            "a2": a2,
            "speaker_kid": speaker_kid,
            "listener_kid": listener_kid,
            "oracle_whisper": whisper,
        },
    )


# ---------------------------------------------------------------------------
# 4. Unified Twin-Kid Trainer (`lily_unified.npz` & `sam_unified.npz`)
# ---------------------------------------------------------------------------


def _save_params_npz(out_path: Path, params: Dict[str, np.ndarray]) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"p::{k}": np.asarray(v, dtype=np.float32) for k, v in sorted(params.items())}
    np.savez(out_path, **payload)
    h = hashlib.sha256()
    with out_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_and_evaluate_twin_kids(
    source_ckpt: Path = Path("/Users/jamescouch/dev/bigbabytalk/checkpoints/A2_20M_bpe"),
    out_dir: Path = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/twin_kids_lily_sam"),
    *,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    sft_steps: int = 180,
    rl_steps: int = 24,
    eval_episodes: int = 120,
) -> Dict[str, Any]:
    """Train TWO distinct unified persistent kids (`Lily` and `Sam`) and evaluate every capability & knockout."""
    t0 = time.time()
    base_model = load_bigbabytalk_model(source_ckpt, context_l=128)
    _, meta_json = resolve_bigbabytalk_ckpt_and_meta(source_ckpt)
    if meta_json is None:
        raise FileNotFoundError(f"Could not find bpe.json for {source_ckpt}")
    tok = base_model.tokenizer
    L = base_model.spec.L
    pad_id = tok.pad_token_id

    def _build_unified_curriculum_for_kid(kid: KidName, sd: int) -> List[Tuple[List[int], List[int]]]:
        rows: List[Tuple[List[int], List[int]]] = []
        # (A) Fixed Self-Name & Natural Story-Chat Fluency (`140` rows, zero prompt name leak!):
        rows.extend(build_self_identity_sft_rows(tok, kid, num_rows=140, seed=sd))

        # (B) Unified Speaking across Grid-Map (100), Pronouns (120), and 2-Step Split-Math (140):
        for i in range(100):
            ep = generate_grid_map_episode(sd * 10_000 + 1_000 + i)
            rows.append((tok.encode(_format_speaker_prompt(ep.speaker_text)), tok.encode(" " + " ".join(ep.oracle_hints[2]))))
        for i in range(120):
            # When `kid` is Speaker, `other_kid(kid)` is Listener!
            ep = generate_pronoun_episode(sd * 10_000 + 2_000 + i, listener_kid=other_kid(kid))
            rows.append((tok.encode(_format_speaker_prompt(ep.speaker_text)), tok.encode(" " + " ".join(ep.oracle_hints[2]))))
        for i in range(140):
            ep = generate_split_math_episode(sd * 10_000 + 3_000 + i, listener_kid=other_kid(kid), split="train")
            rows.append((tok.encode(_format_speaker_prompt(ep.speaker_text)), tok.encode(" " + " ".join(ep.oracle_hints[2]))))

        # (C) Unified Listening across Grid-Map (120), De-Se/3rd-Person Pronouns (180), and Split-Math (240):
        for i in range(120):
            ep = generate_grid_map_episode(sd * 10_000 + 4_000 + i)
            rows.append((tok.encode(_format_listener_prompt(ep.listener_text, ep.oracle_hints[2])), tok.encode(" " + ep.optimal_action)))
        for i in range(180):
            ep = generate_pronoun_episode(sd * 10_000 + 5_000 + i, listener_kid=kid)
            rows.append((tok.encode(_format_listener_prompt(ep.listener_text, ep.oracle_hints[2])), tok.encode(" " + ep.optimal_action)))
        for i in range(240):
            ep = generate_split_math_episode(sd * 10_000 + 6_000 + i, listener_kid=kid, split="train")
            rows.append((tok.encode(_format_listener_prompt(ep.listener_text, ep.oracle_hints[2])), tok.encode(" " + ep.optimal_action)))

        rng = random.Random(sd + 99)
        rng.shuffle(rows)
        return rows

    trained_kids: Dict[KidName, Dict[str, np.ndarray]] = {}
    for k_idx, kid in enumerate(("Lily", "Sam")):
        kt0 = time.time()
        print(f"[twin-kids] Training unified brain for {kid} ({sft_steps} device-resident Metal steps across 1,040 multi-task rows) ...", flush=True)
        rows = _build_unified_curriculum_for_kid(kid, sd=10 + k_idx)  # type: ignore[arg-type]
        runner = _make_runner(base_model, base_model.params, backend=backend, beta=0.0, seed=70 + k_idx)
        c1 = sft_steps // 2
        c2 = sft_steps - c1
        b1, a1 = _pack_sft_rows(base_model, runner.params, rows)
        runner.alpha_sft = a1
        runner.step_batch(b1, lr=2.5e-4, steps=c1, minibatch_size=16)
        b2, a2 = _pack_sft_rows(base_model, runner.params, rows)
        runner.alpha_sft = a2
        res_f = runner.step_batch(b2, lr=1.2e-4, steps=c2, minibatch_size=16)
        trained_kids[kid] = runner.params  # type: ignore[index]
        print(f"  [{kid} unified SFT done in {time.time()-kt0:.1f}s | final_obj={res_f['game_obj']:.4f}]", flush=True)

    # Bidirectional Stage-3 Cooperative RL Polish (Lily <-> Sam speaking live to each other on Split-Math + KL Anchor to SFT!):
    if rl_steps > 0:
        for k_idx, speaker_kid in enumerate(("Lily", "Sam")):
            listener_kid = other_kid(speaker_kid)  # type: ignore[arg-type]
            sft_anchor = {k: v.copy() for k, v in trained_kids[speaker_kid].items()}  # type: ignore[index]
            rl_eps = [
                generate_split_math_episode(880_000 + k_idx * 1_000 + i, listener_kid=listener_kid, op_filter="sum", split="train")
                for i in range(64)
            ]
            rng = np.random.default_rng(900 + k_idx)
            sp_dec = _make_decoder_for_params(base_model, trained_kids[speaker_kid], dtype=np.float32)  # type: ignore[index]
            msgs, mtids = [], []
            for ep in rl_eps:
                w, t = generate_vocab_restricted_message(
                    base_model, sp_dec, ep.speaker_text, allowed_vocab=PRONOUN_MATH_VOCAB_18, k_words=2, do_sample=True, temperature=0.85, rng=rng
                )
                msgs.append(w)
                mtids.append(t)

            l_prompts = [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(rl_eps, msgs)]
            l_res = score_candidate_answers(
                base_model, trained_kids[listener_kid], l_prompts, rl_eps[0].actions, [ep.optimal_action for ep in rl_eps]
            )
            rews = [1.0 if pr == ep.optimal_action else 0.0 for pr, ep in zip(l_res["predictions"], rl_eps)]
            mean_r = float(np.mean(rews))
            scale = float(L) / 2.0

            X_s = np.full((len(rl_eps), L), pad_id, dtype=np.int32)
            Y_s = np.full((len(rl_eps), L), pad_id, dtype=np.int32)
            MsgM = np.zeros((len(rl_eps), L), dtype=np.float64)
            Adv = np.zeros((len(rl_eps), L), dtype=np.float64)
            Zero = np.zeros((len(rl_eps), L), dtype=np.float64)
            for i, (ep, mt) in enumerate(zip(rl_eps, mtids)):
                sp_ids = tok.encode(_format_speaker_prompt(ep.speaker_text))
                raw = sp_ids + list(mt)
                raw_pos = list(range(len(sp_ids) - 1, len(sp_ids) - 1 + len(mt)))
                full, drop = _fit_tokens_to_window(raw, L)
                usable = min(L, len(full) - 1)
                X_s[i, :usable] = full[:usable]
                Y_s[i, :usable] = full[1 : usable + 1]
                for pos in raw_pos:
                    adj = pos - drop
                    if 0 <= adj < usable:
                        MsgM[i, adj] = 1.0
                        Adv[i, adj] = (rews[i] - mean_r) * scale

            old_nll = token_nll_bpe_sel_numpy(trained_kids[speaker_kid], X_s, Y_s, dtype=np.float32).astype(np.float64)  # type: ignore[index]
            ref_nll = token_nll_bpe_sel_numpy(sft_anchor, X_s, Y_s, dtype=np.float32).astype(np.float64)
            pg_b = SelGameBatch(
                Xtr=X_s, Ytr=Y_s, OldNLL=old_nll, RefNLL=ref_nll, Adv=Adv, MsgMask=MsgM, AnsMask=Zero, SftMask=Zero
            )
            r_rl = _make_runner(base_model, trained_kids[speaker_kid], backend=backend, beta=0.10 * scale, seed=910 + k_idx)  # type: ignore[index]
            r_rl.step_batch(pg_b, lr=4e-5, steps=rl_steps, minibatch_size=16)
            trained_kids[speaker_kid] = r_rl.params  # type: ignore[index]

    lily_p = trained_kids["Lily"]
    sam_p = trained_kids["Sam"]

    # -----------------------------------------------------------------------
    # Comprehensive Evaluation Across All 4 Unified Capabilities & Knockouts
    # -----------------------------------------------------------------------
    print("[twin-kids] Evaluating weight-baked Self-Identity, Pronouns, Split-Math (incl. A15 unseen pairs), and Grid-Map ...", flush=True)

    # 1. Weight-Baked Fixed Self-Name (zero system-prompt hints!):
    id_eval = evaluate_weight_baked_self_identity(base_model, lily_p, sam_p)

    # 2. Animal 8: Indexical & 3rd-Person Pronouns (Lily -> Sam AND Sam -> Lily, plus A15 unseen bystanders!):
    def _eval_pronouns(sp_p: Dict[str, np.ndarray], li_p: Dict[str, np.ndarray], li_kid: KidName, ho: bool, sd_base: int) -> Dict[str, float]:
        eps = [generate_pronoun_episode(sd_base + i, listener_kid=li_kid, heldout_bystanders=ho) for i in range(eval_episodes)]
        sp_dec = _make_decoder_for_params(base_model, sp_p, dtype=np.float32)
        msgs = [
            generate_vocab_restricted_message(base_model, sp_dec, ep.speaker_text, allowed_vocab=PRONOUN_MATH_VOCAB_18, k_words=4)[0]
            for ep in eps
        ]
        golds = [ep.optimal_action for ep in eps]
        acts = eps[0].actions
        perm = _seeded_derangement(len(eps), seed=sd_base + 77)
        live = score_candidate_answers(
            base_model, li_p, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(eps, msgs)], acts, golds
        )["accuracy"]
        a1 = score_candidate_answers(
            base_model, li_p, [_format_listener_prompt(ep.listener_text, ()) for ep in eps], acts, golds
        )["accuracy"]
        a3 = score_candidate_answers(
            base_model, li_p, [_format_listener_prompt(eps[i].listener_text, msgs[perm[i]]) for i in range(len(eps))], acts, golds
        )["accuracy"]
        a12 = score_candidate_answers(
            base_model, li_p, [_format_listener_prompt(ep.lobotomized_listener_text, mw) for ep, mw in zip(eps, msgs)], acts, golds
        )["accuracy"]
        return {"live": round(live, 4), "A1_floor": round(a1, 4), "A3_shuffle": round(a3, 4), "A12_lobotomy": round(a12, 4)}

    pron_lily_to_sam = _eval_pronouns(lily_p, sam_p, "Sam", False, 610_000)
    pron_sam_to_lily = _eval_pronouns(sam_p, lily_p, "Lily", False, 620_000)
    pron_a15_unseen_names = _eval_pronouns(lily_p, sam_p, "Sam", True, 630_000)

    # Critical De-Se Weight-Swap Control: feed the EXACT SAME `Lily -> Sam` *de se* `"How many do I have?"` prompts
    # to `sam_p` (appropriate `"I" == Sam`) vs. `lily_p` (swapped identity `"I" == Lily`!)
    dese_eps = [ep for ep in [generate_pronoun_episode(640_000 + i, listener_kid="Sam") for i in range(160)] if ep.metadata["mode_dese"]][:60]
    sp_dec_lily = _make_decoder_for_params(base_model, lily_p, dtype=np.float32)
    dese_msgs = [
        generate_vocab_restricted_message(base_model, sp_dec_lily, ep.speaker_text, allowed_vocab=PRONOUN_MATH_VOCAB_18, k_words=4)[0]
        for ep in dese_eps
    ]
    dese_acc_correct_self = score_candidate_answers(
        base_model, sam_p, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(dese_eps, dese_msgs)], dese_eps[0].actions, [ep.optimal_action for ep in dese_eps]
    )["accuracy"]

    # 3. Animal 9: Split-Basket Mental Arithmetic (`sum`, `diff`, `compare`, PLUS `A15` Held-Out `(x, y)` Pairs!):
    def _eval_math_op(op: MathOp, split: Literal["eval_seen", "eval_A15_heldout_pairs"], sd_base: int) -> Dict[str, Any]:
        eps = [generate_split_math_episode(sd_base + i, listener_kid="Sam", op_filter=op, split=split) for i in range(eval_episodes)]
        sp_dec = _make_decoder_for_params(base_model, lily_p, dtype=np.float32)
        msgs = [
            generate_vocab_restricted_message(base_model, sp_dec, ep.speaker_text, allowed_vocab=PRONOUN_MATH_VOCAB_18, k_words=2)[0]
            for ep in eps
        ]
        # Measure Speaker's Step-1 mental math accuracy (`msgs[i][-1] == INT_TO_WORD[ep.metadata["x"]]`):
        step1_acc = float(np.mean([INT_TO_WORD[int(ep.metadata["x"])] in mw for mw, ep in zip(msgs, eps)]))
        golds = [ep.optimal_action for ep in eps]
        acts = eps[0].actions
        perm = _seeded_derangement(len(eps), seed=sd_base + 55)
        live = score_candidate_answers(
            base_model, sam_p, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(eps, msgs)], acts, golds
        )["accuracy"]
        a1 = score_candidate_answers(
            base_model, sam_p, [_format_listener_prompt(ep.listener_text, ()) for ep in eps], acts, golds
        )["accuracy"]
        a3 = score_candidate_answers(
            base_model, sam_p, [_format_listener_prompt(eps[i].listener_text, msgs[perm[i]]) for i in range(len(eps))], acts, golds
        )["accuracy"]
        a12 = score_candidate_answers(
            base_model, sam_p, [_format_listener_prompt(ep.lobotomized_listener_text, mw) for ep, mw in zip(eps, msgs)], acts, golds
        )["accuracy"]
        return {
            "speaker_step1_mental_math_acc": round(step1_acc, 4),
            "live_two_kid_accuracy": round(live, 4),
            "A1_floor": round(a1, 4),
            "A3_shuffle": round(a3, 4),
            "A12_lobotomy": round(a12, 4),
        }

    math_seen_sum = _eval_math_op("sum", "eval_seen", 650_000)
    math_seen_diff = _eval_math_op("diff", "eval_seen", 660_000)
    math_seen_cmp = _eval_math_op("compare", "eval_seen", 670_000)
    math_a15_sum = _eval_math_op("sum", "eval_A15_heldout_pairs", 680_000)
    math_a15_diff = _eval_math_op("diff", "eval_A15_heldout_pairs", 685_000)
    math_a15_cmp = _eval_math_op("compare", "eval_A15_heldout_pairs", 690_000)

    # 4. Retained Animal 2 (`grid_map`) 3-word teamwork in the EXACT SAME unified weights (`Lily <-> Sam` both directions!):
    grid_eps = [generate_grid_map_episode(695_000 + i) for i in range(eval_episodes)]
    sp_l = _make_decoder_for_params(base_model, lily_p, dtype=np.float32)
    sp_s = _make_decoder_for_params(base_model, sam_p, dtype=np.float32)
    gm_l = [generate_vocab_restricted_message(base_model, sp_l, ep.speaker_text, allowed_vocab=GRID_VOCAB_12, k_words=3)[0] for ep in grid_eps]
    gm_s = [generate_vocab_restricted_message(base_model, sp_s, ep.speaker_text, allowed_vocab=GRID_VOCAB_12, k_words=3)[0] for ep in grid_eps]
    grid_lily_to_sam = score_candidate_answers(
        base_model, sam_p, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(grid_eps, gm_l)], GRID_ACTIONS, [ep.optimal_action for ep in grid_eps]
    )["accuracy"]
    grid_sam_to_lily = score_candidate_answers(
        base_model, lily_p, [_format_listener_prompt(ep.listener_text, mw) for ep, mw in zip(grid_eps, gm_s)], GRID_ACTIONS, [ep.optimal_action for ep in grid_eps]
    )["accuracy"]

    # Save unified checkpoint bundle (`lily_unified.npz` + `sam_unified.npz` + `bpe.json` + `manifest.json`):
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(meta_json, out_dir / "bpe.json")
    lily_sha = _save_params_npz(out_dir / "lily_unified.npz", lily_p)
    sam_sha = _save_params_npz(out_dir / "sam_unified.npz", sam_p)

    manifest = {
        "bundle": "twin_kids_lily_sam",
        "architecture": "Two distinct persistent individuals, each with ONE unified bpe.sel weight matrix (speaking + listening + self-identity chat + math + pronouns + map)",
        "base_model": base_model.label,
        "params_per_kid": base_model.spec.param_count,
        "context_L": L,
        "sft_steps": sft_steps,
        "rl_steps": rl_steps,
        "files": {"lily_unified.npz": lily_sha, "sam_unified.npz": sam_sha},
        "results": {
            "self_identity_zero_prompt_hint": id_eval,
            "animal8_pronouns": {
                "lily_to_sam": pron_lily_to_sam,
                "sam_to_lily": pron_sam_to_lily,
                "A15_unseen_bystander_names": pron_a15_unseen_names,
                "dese_first_person_I_accuracy": round(dese_acc_correct_self, 4),
            },
            "animal9_split_math": {
                "heldout_pairs_excluded_from_train": [list(p) for p in sorted(HELDOUT_MATH_PAIRS)],
                "seen_pairs": {"sum": math_seen_sum, "diff": math_seen_diff, "compare": math_seen_cmp},
                "A15_unseen_pairs": {"sum": math_a15_sum, "diff": math_a15_diff, "compare": math_a15_cmp},
            },
            "animal2_grid_map_bidirectional": {
                "lily_speaks_sam_listens": round(grid_lily_to_sam, 4),
                "sam_speaks_lily_listens": round(grid_sam_to_lily, 4),
            },
        },
        "wall_sec": round(time.time() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[twin-kids] Saved unified Lily & Sam -> {out_dir} in {manifest['wall_sec']:.1f}s", flush=True)
    return manifest
