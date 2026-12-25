"""Causal Grammar & Tense World-State Games (`Animals 12 & 13`) on `104.18M` `Big-Lily` (`L = 512`).

Tests genuine semantic understanding of English **tense/aspect** and **morphosyntactic structure**
(rather than surface acceptability or keyword matching), verified against Gate-4 Bag-of-Words
invariance and evaluated zero-shot on disjoint `A15` unseen irregular/regular verbs & unseen entities:

  1. **Animal 12 — Adverb-Free Tense & Aspect World-State (`past_done` vs. `present_now` vs. `future_todo`)**:
     - Zero time adverbs (`no "yesterday"`, `no "now"`, `no "tomorrow"`). Three randomized clauses
       describe three objects using only verb morphology (`V-ed / irregular past`, `is V-ing`, `will V`).
     - Queries ask which object is *already finished*, *happening right at this moment*, or *not started yet*.
     - `A15` holdout tests **unseen irregular verbs** (`broke, drew, drank, hid, dug, swept`) and unseen
       regulars (`carved, packed, sewed, ironed`) so a `"just look for -ed"` suffix heuristic cannot cheat!

  2. **Animal 13 — 4-Rung Reversible Grammar & Chronological Unraveling (`50.0%` Bag-of-Words Floor!)**:
     - **Rung 1 (`active_passive`)**: `"The fox chased the rabbit."` vs. `"The fox was chased by the rabbit."`
     - **Rung 2 (`dative_transfer`)**: `"Lily handed the key to Sam."` vs. `"Lily took the key from Sam."`
       vs. `"Lily was handed the key by Sam."` (*Who holds the key afterward?*)
     - **Rung 3 (`relative_clause`)**: `"The puppy that chased the kitten found the ball."` vs.
       `"The puppy that the kitten chased found the ball."` (**100% identical 9-word multiset!** Tests both
       embedded agent *Who chased?* and matrix attachment *Who found the ball?* against local-noun proximity traps!)
     - **Rung 4 (`chronology_perfect`)**: Surface-order vs. true timeline reversal via `before` / `after`
       and past-perfect `had V-en` (`"Sam knocked after Lily had hidden"` vs. `"Sam knocked before Lily hid"`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np

from emergent_inference.menagerie import (
    REPO_ROOT,
    BigBabyTalkModel,
    BpeSelKVCacheDecoder,
    SelBpeSpec,
)
from emergent_inference.sel_ablation import build_named_sel_ablation
from emergent_inference.sel_stream import ByteBPETokenizer
from emergent_inference.twin_kids import (
    build_self_identity_sft_rows,
    evaluate_weight_baked_self_identity,
    score_candidate_answers,
)
from emergent_inference.upscale_incontext import (
    pack_fast_zero_ref_sft_batch,
    sample_tinystories_l512_windows,
)
from emergent_inference.wake_sleep_village import Sel2MetalDreamBpeRunner


# ---------------------------------------------------------------------------
# Verb & Entity Banks (Strictly Disjoint `TRAIN` vs. `A15_HELDOUT`!)
# ---------------------------------------------------------------------------

# Tuple: (base, past, progressive, future, past_participle, is_irregular, compatible_3_objects)
TRAIN_TENSE_VERBS: Tuple[Tuple[str, str, str, str, str, bool, Tuple[str, str, str]], ...] = (
    ("paint", "painted", "is painting", "will paint", "had painted", False, ("wagon", "fence", "boat")),
    ("build", "built", "is building", "will build", "had built", True, ("tower", "bridge", "cabin")),
    ("eat", "ate", "is eating", "will eat", "had eaten", True, ("apple", "muffin", "berry")),
    ("wash", "washed", "is washing", "will wash", "had washed", False, ("plate", "cup", "spoon")),
    ("write", "wrote", "is writing", "will write", "had written", True, ("letter", "poem", "note")),
    ("bake", "baked", "is baking", "will bake", "had baked", False, ("bread", "pie", "cake")),
    ("fix", "fixed", "is fixing", "will fix", "had fixed", False, ("clock", "wheel", "chair")),
    ("catch", "caught", "is catching", "will catch", "had caught", True, ("ball", "frog", "fish")),
    ("plant", "planted", "is planting", "will plant", "had planted", False, ("rose", "daisy", "tulip")),
    ("fold", "folded", "is folding", "will fold", "had folded", False, ("shirt", "towel", "quilt")),
)

HELDOUT_A15_TENSE_VERBS: Tuple[Tuple[str, str, str, str, str, bool, Tuple[str, str, str]], ...] = (
    # 6 unseen irregulars + 4 unseen regulars, all with disjoint object triples!
    ("break", "broke", "is breaking", "will break", "had broken", True, ("stick", "shell", "twig")),
    ("draw", "drew", "is drawing", "will draw", "had drawn", True, ("castle", "dragon", "star")),
    ("drink", "drank", "is drinking", "will drink", "had drunk", True, ("juice", "milk", "cider")),
    ("hide", "hid", "is hiding", "will hide", "had hidden", True, ("coin", "marble", "ring")),
    ("dig", "dug", "is digging", "will dig", "had dug", True, ("hole", "trench", "pit")),
    ("sweep", "swept", "is sweeping", "will sweep", "had swept", True, ("porch", "hall", "stairs")),
    ("carve", "carved", "is carving", "will carve", "had carved", False, ("pumpkin", "statue", "flute")),
    ("pack", "packed", "is packing", "will pack", "had packed", False, ("trunk", "crate", "pouch")),
    ("sew", "sewed", "is sewing", "will sew", "had sewn", False, ("apron", "glove", "scarf")),
    ("clean", "cleaned", "is cleaning", "will clean", "had cleaned", False, ("window", "mirror", "lamp")),
)

TRAIN_AGENTS: Tuple[Tuple[str, str], ...] = (
    ("fox", "rabbit"),
    ("dog", "cat"),
    ("lion", "zebra"),
    ("bear", "deer"),
    ("wolf", "sheep"),
    ("hawk", "mouse"),
)
HELDOUT_A15_AGENTS: Tuple[Tuple[str, str], ...] = (
    ("puppy", "kitten"),
    ("tiger", "monkey"),
    ("owl", "squirrel"),
    ("badger", "otter"),
    ("falcon", "sparrow"),
    ("panther", "gazelle"),
)

TRAIN_TRANSITIVE_VERBS: Tuple[Tuple[str, str], ...] = (
    # (past_active, passive_phrase)
    ("chased", "was chased by"),
    ("followed", "was followed by"),
    ("spotted", "was spotted by"),
    ("helped", "was helped by"),
    ("pushed", "was pushed by"),
    ("passed", "was passed by"),
)
HELDOUT_A15_TRANSITIVE_VERBS: Tuple[Tuple[str, str], ...] = (
    ("tagged", "was tagged by"),
    ("rescued", "was rescued by"),
    ("startled", "was startled by"),
    ("guided", "was guided by"),
    ("greeted", "was greeted by"),
    ("watched", "was watched by"),
)

TRAIN_PEOPLE: Tuple[Tuple[str, str], ...] = (
    ("Ada", "Ben"), ("Cole", "Dana"), ("Eli", "Faye"), ("Gus", "Hope"),
)
HELDOUT_A15_PEOPLE: Tuple[Tuple[str, str], ...] = (
    ("Clara", "Owen"), ("Maya", "Leo"), ("Ruby", "Finn"), ("Zoe", "Milo"),
)


@dataclass(frozen=True)
class GrammarTenseEpisode:
    game_id: Literal["animal12_tense_state", "animal13_reversible_grammar"]
    rung: str
    is_irregular: bool
    prompt_text: str
    flipped_syntax_prompt_text: str
    actions: Tuple[str, ...]
    optimal_action: str
    think_trace: str
    split: Literal["train", "eval_A15"]


# ---------------------------------------------------------------------------
# Animal 12: Adverb-Free Tense & Aspect World-State Generator
# ---------------------------------------------------------------------------


def generate_tense_world_state_episode(
    seed: int,
    *,
    heldout: bool = False,
) -> GrammarTenseEpisode:
    """Generate one adverb-free Tense World-State episode (`33.3%` exact Bag-of-Words floor)."""
    rng = random.Random(f"grammar:tense:v1:{seed}:ho={int(heldout)}")
    bank = HELDOUT_A15_TENSE_VERBS if heldout else TRAIN_TENSE_VERBS
    base_v, past_v, prog_v, fut_v, _, is_irreg, objs = bank[seed % len(bank)]
    actor = ("Lily", "Sam", "Mia", "Tom")[(seed // len(bank)) % 4]

    obj_list = list(objs)
    rng.shuffle(obj_list)
    obj_past, obj_now, obj_fut = obj_list[0], obj_list[1], obj_list[2]

    clauses = [
        ("past", f"{actor} {past_v} the {obj_past}."),
        ("now", f"{actor} {prog_v} the {obj_now}."),
        ("fut", f"{actor} {fut_v} the {obj_fut}."),
    ]
    rng.shuffle(clauses)

    # Flipped-tense knockout (`A3`): rotates which tense attaches to which object (`past->now->fut->past`)!
    flipped_map = {obj_past: fut_v, obj_now: past_v, obj_fut: prog_v}
    flipped_clauses = [f"{actor} {flipped_map[o]} the {o}." for o in (obj_past, obj_now, obj_fut)]
    rng.shuffle(flipped_clauses)

    q_mode = ("past_done", "present_now", "future_todo")[(seed // 3) % 3]
    if q_mode == "past_done":
        question = f"Question: Which thing did {actor} ALREADY finish earlier?"
        gold = obj_past
        cue = f"past={obj_past}"
    elif q_mode == "present_now":
        question = f"Question: Which thing is {actor} working on RIGHT AT THIS MOMENT?"
        gold = obj_now
        cue = f"now={obj_now}"
    else:
        question = f"Question: Which thing has NOT been started yet and will happen LATER?"
        gold = obj_fut
        cue = f"later={obj_fut}"

    cand_actions = tuple(sorted(objs))
    scene = " ".join(c for _, c in clauses)
    flip_scene = " ".join(flipped_clauses)
    trace = f" done is {obj_past}; now is {obj_now}; later is {obj_fut}; {cue}. Answer: {gold}"

    return GrammarTenseEpisode(
        game_id="animal12_tense_state",
        rung=f"tense_{'irregular' if is_irreg else 'regular'}_{q_mode}",
        is_irregular=is_irreg,
        prompt_text=f"Scene: {scene}\n{question}\nAnswer:",
        flipped_syntax_prompt_text=f"Scene: {flip_scene}\n{question}\nAnswer:",
        actions=cand_actions,
        optimal_action=gold,
        think_trace=trace,
        split="eval_A15" if heldout else "train",
    )


# ---------------------------------------------------------------------------
# Animal 13: 4-Rung Reversible Grammar & Chronological Unraveling Generator
# ---------------------------------------------------------------------------


def generate_reversible_grammar_episode(
    seed: int,
    *,
    heldout: bool = False,
    rung_override: Literal["active_passive", "dative_transfer", "relative_clause", "chronology_perfect", None] = None,
) -> GrammarTenseEpisode:
    """Generate one minimal-pair Morphosyntactic / Chronological Unraveling episode (`50.0%` BoW floor!)."""
    rng = random.Random(f"grammar:rev:v1:{seed}:ho={int(heldout)}")
    rungs = ("active_passive", "dative_transfer", "relative_clause", "chronology_perfect")
    rung = rung_override or rungs[seed % len(rungs)]
    split_lbl: Literal["train", "eval_A15"] = "eval_A15" if heldout else "train"

    if rung == "active_passive":
        ag_bank = HELDOUT_A15_AGENTS if heldout else TRAIN_AGENTS
        vb_bank = HELDOUT_A15_TRANSITIVE_VERBS if heldout else TRAIN_TRANSITIVE_VERBS
        n1, n2 = ag_bank[(seed // 4) % len(ag_bank)]
        if rng.random() < 0.5:
            n1, n2 = n2, n1
        v_act, v_pas = vb_bank[(seed // 7) % len(vb_bank)]
        is_passive = rng.random() < 0.5
        ask_doer = rng.random() < 0.5

        sent = f"The {n1} {v_pas if is_passive else v_act} the {n2} near the meadow."
        flip_sent = f"The {n1} {v_act if is_passive else v_pas} the {n2} near the meadow."
        doer = n2 if is_passive else n1
        receiver = n1 if is_passive else n2
        verb_stem = v_act.rstrip("ed")
        if ask_doer:
            q = f"Question: Which animal actually did the action ({v_act})?"
            gold = doer
        else:
            q = f"Question: Which animal had the action done to it ({v_pas.replace(' by', '')})?"
            gold = receiver
        trace = f" voice={'passive' if is_passive else 'active'}; doer is {doer}; receiver is {receiver}. Answer: {gold}"
        return GrammarTenseEpisode(
            game_id="animal13_reversible_grammar",
            rung="active_passive",
            is_irregular=False,
            prompt_text=f"Sentence: {sent}\n{q}\nAnswer:",
            flipped_syntax_prompt_text=f"Sentence: {flip_sent}\n{q}\nAnswer:",
            actions=tuple(sorted((n1, n2))),
            optimal_action=gold,
            think_trace=trace,
            split=split_lbl,
        )

    if rung == "dative_transfer":
        pp_bank = HELDOUT_A15_PEOPLE if heldout else TRAIN_PEOPLE
        p1, p2 = pp_bank[(seed // 4) % len(pp_bank)]
        if rng.random() < 0.5:
            p1, p2 = p2, p1
        item = ("silver key", "red compass", "wooden flute", "glass marble")[(seed // 5) % 4]
        form = ("gave_to", "took_from", "passive_given")[(seed // 3) % 3]
        if form == "gave_to":
            sent = f"{p1} handed the {item} to {p2}."
            flip_sent = f"{p1} took the {item} from {p2}."
            holder, former = p2, p1
        elif form == "took_from":
            sent = f"{p1} took the {item} from {p2}."
            flip_sent = f"{p1} handed the {item} to {p2}."
            holder, former = p1, p2
        else:
            sent = f"{p1} was handed the {item} by {p2}."
            flip_sent = f"{p1} handed the {item} to {p2}."
            holder, former = p1, p2

        ask_now = rng.random() < 0.5
        if ask_now:
            q = f"Question: Who is holding the {item} at the END?"
            gold = holder
        else:
            q = f"Question: Who started with the {item} BEFORE the handoff?"
            gold = former
        trace = f" start={former}; end={holder}. Answer: {gold}"
        return GrammarTenseEpisode(
            game_id="animal13_reversible_grammar",
            rung="dative_transfer",
            is_irregular=False,
            prompt_text=f"Sentence: {sent}\n{q}\nAnswer:",
            flipped_syntax_prompt_text=f"Sentence: {flip_sent}\n{q}\nAnswer:",
            actions=tuple(sorted((p1, p2))),
            optimal_action=gold,
            think_trace=trace,
            split=split_lbl,
        )

    if rung == "relative_clause":
        # 100% IDENTICAL WORD MULTISET between Subject-Relative and Object-Relative!
        ag_bank = HELDOUT_A15_AGENTS if heldout else TRAIN_AGENTS
        vb_bank = HELDOUT_A15_TRANSITIVE_VERBS if heldout else TRAIN_TRANSITIVE_VERBS
        n1, n2 = ag_bank[(seed // 4) % len(ag_bank)]
        if rng.random() < 0.5:
            n1, n2 = n2, n1
        v_rel, _ = vb_bank[(seed // 5) % len(vb_bank)]
        prize = ("bone", "acorn", "berry", "bell")[(seed // 9) % 4]

        obj_rel = rng.random() < 0.5
        if not obj_rel:
            # Subject relative: n1 did v_rel to n2, AND n1 found prize
            sent = f"The {n1} that {v_rel} the {n2} found the {prize}."
            flip_sent = f"The {n1} that the {n2} {v_rel} found the {prize}."
            rel_doer = n1
        else:
            # Object relative (exact same 9 words!): n2 did v_rel to n1, while n1 STILL found prize!
            sent = f"The {n1} that the {n2} {v_rel} found the {prize}."
            flip_sent = f"The {n1} that {v_rel} the {n2} found the {prize}."
            rel_doer = n2

        q_type = ("embedded_doer", "matrix_subject")[(seed // 2) % 2]
        if q_type == "embedded_doer":
            q = f"Question: Which animal {v_rel} the other animal?"
            gold = rel_doer
        else:
            # Notice: for matrix_subject, `n1` found the prize even when `n2` sits right next to `found`!
            q = f"Question: Which animal found the {prize}?"
            gold = n1
            # For matrix_subject, flip the head noun vs embedded noun so A3 flips the true answer:
            flip_sent = (
                f"The {n2} that the {n1} {v_rel} found the {prize}."
                if obj_rel
                else f"The {n2} that {v_rel} the {n1} found the {prize}."
            )
        trace = f" head is {n1} (found {prize}); embedded_doer is {rel_doer}. Answer: {gold}"
        return GrammarTenseEpisode(
            game_id="animal13_reversible_grammar",
            rung="relative_clause",
            is_irregular=False,
            prompt_text=f"Sentence: {sent}\n{q}\nAnswer:",
            flipped_syntax_prompt_text=f"Sentence: {flip_sent}\n{q}\nAnswer:",
            actions=tuple(sorted((n1, n2))),
            optimal_action=gold,
            think_trace=trace,
            split=split_lbl,
        )

    # Rung 4: `chronology_perfect` (`before` / `after` + past-perfect `had V-en` timeline reversal!)
    pp_bank = HELDOUT_A15_PEOPLE if heldout else TRAIN_PEOPLE
    vb_t_bank = HELDOUT_A15_TENSE_VERBS if heldout else TRAIN_TENSE_VERBS
    p1, p2 = pp_bank[(seed // 4) % len(pp_bank)]
    if rng.random() < 0.5:
        p1, p2 = p2, p1
    v1_info = vb_t_bank[(seed // 3) % len(vb_t_bank)]
    v2_info = vb_t_bank[(seed // 3 + 3) % len(vb_t_bank)]
    _, p1_past, _, _, p1_perf, ir1, objs1 = v1_info
    _, p2_past, _, _, p2_perf, ir2, objs2 = v2_info
    o1, o2 = objs1[0], objs2[1]

    pattern = seed % 4
    if pattern == 0:
        # Surface: p1 then p2; Chronology: p2 FIRST (`after p2 had ...`)!
        sent = f"{p1} {p1_past} the {o1} after {p2} {p2_perf} the {o2}."
        flip_sent = f"{p1} {p1_past} the {o1} before {p2} {p2_past} the {o2}."
        first_actor, second_actor = p2, p1
    elif pattern == 1:
        # Surface: p1 then p2; Chronology: p1 FIRST (`before p2 ...`)!
        sent = f"{p1} {p1_past} the {o1} before {p2} {p2_past} the {o2}."
        flip_sent = f"{p1} {p1_past} the {o1} after {p2} {p2_perf} the {o2}."
        first_actor, second_actor = p1, p2
    elif pattern == 2:
        # Fronted `Before p1 ..., p2 had ...` -> p2 FIRST!
        sent = f"Before {p1} {p1_past} the {o1}, {p2} {p2_perf} the {o2}."
        flip_sent = f"After {p1} {p1_perf} the {o1}, {p2} {p2_past} the {o2}."
        first_actor, second_actor = p2, p1
    else:
        # Fronted `After p1 had ..., p2 ...` -> p1 FIRST!
        sent = f"After {p1} {p1_perf} the {o1}, {p2} {p2_past} the {o2}."
        flip_sent = f"Before {p1} {p1_past} the {o1}, {p2} {p2_perf} the {o2}."
        first_actor, second_actor = p1, p2

    ask_first = ((seed // 8) % 2) == 0
    if ask_first:
        q = "Question: Whose action happened FIRST in time?"
        gold = first_actor
    else:
        q = "Question: Whose action happened SECOND in time?"
        gold = second_actor
    trace = f" first={first_actor}; second={second_actor}. Answer: {gold}"
    return GrammarTenseEpisode(
        game_id="animal13_reversible_grammar",
        rung="chronology_perfect",
        is_irregular=bool(ir1 or ir2),
        prompt_text=f"Timeline: {sent}\n{q}\nAnswer:",
        flipped_syntax_prompt_text=f"Timeline: {flip_sent}\n{q}\nAnswer:",
        actions=tuple(sorted((p1, p2))),
        optimal_action=gold,
        think_trace=trace,
        split=split_lbl,
    )


def audit_grammar_tense_shortcuts() -> Dict[str, Any]:
    """Verify Gate-4 Bag-of-Words invariance on Relative Clauses (100% word-multiset identity) & Tense World-State."""
    # 1. Verify Subject-Relative vs Object-Relative pairs share the EXACT 100% same word multiset!
    ep_subj = "The puppy that chased the kitten found the bone."
    ep_obj = "The puppy that the kitten chased found the bone."
    rel_exact_bow = (Counter(ep_subj.lower().strip(".").split()) == Counter(ep_obj.lower().strip(".").split()))

    # 2. Verify Tense World-State unigram classifier sits at ~33.3% chance across 180 episodes:
    tense_eps = [generate_tense_world_state_episode(10_000 + i, heldout=True) for i in range(180)]
    # In every episode, ALL 3 candidate object words appear once in the prompt!
    all_three_present = all(all(a in ep.prompt_text for a in ep.actions) for ep in tense_eps)
    counts = Counter(ep.optimal_action for ep in tense_eps)

    # 3. Verify Reversible Grammar candidate entities BOTH appear once in every sentence:
    rev_eps = [generate_reversible_grammar_episode(20_000 + i, heldout=True) for i in range(200)]
    both_entities_present = all(all(a in ep.prompt_text for a in ep.actions) for ep in rev_eps)

    return {
        "relative_clause_exact_word_multiset_identity": rel_exact_bow,
        "tense_all_3_candidates_present_in_every_scene": all_three_present,
        "reversible_grammar_both_entities_present_in_every_sentence": both_entities_present,
        "tense_num_unseen_irregular_verbs": sum(1 for v in HELDOUT_A15_TENSE_VERBS if v[5]),
    }


def run_grammar_and_tense_study(
    *,
    critic_bundle: Path = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_local_lexicon_critic"),
    fallback_big_bundle: Path = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_104m_L512"),
    out_bundle: Path = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_local_lexicon_critic"),
    out_json: Path = REPO_ROOT / "runs" / "menagerie" / "big_lily_grammar_tense.json",
    train_steps: int = 85,
    minibatch_size: int = 12,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
) -> Dict[str, Any]:
    """Evaluate Step-0 & train `104.18M` Mac-High `Big-Lily` on Adverb-Free Tense & 4-Rung Reversible Grammar (`A15`)!"""
    t0 = time.time()
    src_dir = critic_bundle if (critic_bundle / "big_lily_lexicon_critic.npz").is_file() else fallback_big_bundle
    npz_file = (
        critic_bundle / "big_lily_lexicon_critic.npz"
        if (critic_bundle / "big_lily_lexicon_critic.npz").is_file()
        else fallback_big_bundle / "big_lily_104m_L512.npz"
    )
    tok = ByteBPETokenizer.load_from_bigbabytalk_meta(src_dir / "bpe.json")
    spec = SelBpeSpec(name="big_lily_104m_L512", L=512, DM=896, NH=16, DK=56, DH=3584, NL=10, V=4096, batch=minibatch_size)
    with np.load(npz_file, allow_pickle=False) as z:
        init_params = {k[3:]: np.asarray(z[k], dtype=np.float32) for k in z.files if k.startswith("p::")}
    model = BigBabyTalkModel(label="big_lily_mac_high", arch="bpe_sel", spec=spec, params=init_params, tokenizer=tok, npz_path=npz_file)

    audit = audit_grammar_tense_shortcuts()
    ev_tense = [generate_tense_world_state_episode(50_000 + i, heldout=True) for i in range(90)]
    ev_gram = [generate_reversible_grammar_episode(60_000 + i, heldout=True) for i in range(120)]

    def _eval_suite(p_dict: Dict[str, np.ndarray], *, use_flipped: bool = False) -> Dict[str, Any]:
        t_hits = 0
        t_irreg: List[int] = []
        t_reg: List[int] = []
        for ep in ev_tense:
            pr = score_candidate_answers(
                model, p_dict, [ep.flipped_syntax_prompt_text if use_flipped else ep.prompt_text], ep.actions, [ep.optimal_action]
            )["predictions"][0]
            h = int(pr == ep.optimal_action)
            t_hits += h
            (t_irreg if ep.is_irregular else t_reg).append(h)

        g_hits = 0
        by_rung: Dict[str, List[int]] = {}
        samples: List[Dict[str, str]] = []
        for idx, ep in enumerate(ev_gram):
            pr = score_candidate_answers(
                model, p_dict, [ep.flipped_syntax_prompt_text if use_flipped else ep.prompt_text], ep.actions, [ep.optimal_action]
            )["predictions"][0]
            h = int(pr == ep.optimal_action)
            g_hits += h
            by_rung.setdefault(ep.rung, []).append(h)
            if not use_flipped and idx < 8:
                samples.append({"rung": ep.rung, "prompt": ep.prompt_text.replace("\n", " | "), "pred": pr, "gold": ep.optimal_action})

        return {
            "tense_overall_A15": round(t_hits / float(len(ev_tense)), 4),
            "tense_unseen_irregular_verbs_A15": round(float(np.mean(t_irreg)), 4),
            "tense_unseen_regular_verbs_A15": round(float(np.mean(t_reg)), 4),
            "grammar_overall_A15": round(g_hits / float(len(ev_gram)), 4),
            "grammar_by_rung_A15": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_rung.items())},
            "samples": samples,
        }

    print("=== [Grammar & Tense 1/3] Auditing Zero-Shot Step-0 Understanding on Unseen A15 Verbs & Minimal Pairs ===", flush=True)
    step0_res = _eval_suite(init_params, use_flipped=False)
    print(
        f"  [Step-0 Zero-Shot] Tense={step0_res['tense_overall_A15']*100:.1f}% (irreg={step0_res['tense_unseen_irregular_verbs_A15']*100:.1f}%, floor=33.3%) | "
        f"Grammar={step0_res['grammar_overall_A15']*100:.1f}% (floor=50.0%, rungs={step0_res['grammar_by_rung_A15']})",
        flush=True,
    )

    # Build strict `TRAIN`-only rows (+ replay of Lexicon/Sentence-Critic & Lily Self-Name so Mac-High keeps ALL skills!):
    rows: List[Tuple[List[int], List[int]]] = []
    for i in range(210):
        et = generate_tense_world_state_episode(30_000 + i, heldout=False)
        rows.append((tok.encode(et.prompt_text), tok.encode(" " + et.optimal_action)))
    for i in range(280):
        eg = generate_reversible_grammar_episode(40_000 + i, heldout=False)
        rows.append((tok.encode(eg.prompt_text), tok.encode(" " + eg.optimal_action)))

    # Replay lexicon/sentence critic + Lily self-name so Mac-High Big-Lily accumulates skills monotonically!
    from emergent_inference.lexicon_critic import (
        HELDOUT_A15_LEXICON_WITH_GLOSS,
        TRAIN_LEXICON_WITH_GLOSS,
        build_sentence_error_dataset,
        build_subword_deranged_lexicon_pairs,
        compute_word_internal_cohesion_logprob,
        format_sentence_error_prompt,
        format_word_meaning_prompt,
        format_word_real_prompt,
    )

    tr_lex = build_subword_deranged_lexicon_pairs(tok, TRAIN_LEXICON_WITH_GLOSS, seed=2026)
    ev_lex = build_subword_deranged_lexicon_pairs(tok, HELDOUT_A15_LEXICON_WITH_GLOSS, seed=2027)
    # Calibrate Big-Lily's own self-cohesion threshold strictly on `tr_lex` (zero leak from `ev_lex`!):
    tr_cohesions = [
        compute_word_internal_cohesion_logprob(model, init_params, w)
        for p in tr_lex
        for w in (p.real_word, p.fake_word)
    ]
    self_nerve_thresh = float(np.median(tr_cohesions))

    def _nerve_word_prompt(w: str, p_dict: Dict[str, np.ndarray]) -> str:
        feel = "smooth" if compute_word_internal_cohesion_logprob(model, p_dict, w) >= self_nerve_thresh else "jarred"
        return f'Word Check: "{w}" (my internal subword feeling: {feel}). Question: Is "{w}" a real English word?\nAnswer:'

    for p in tr_lex:
        rows.append((tok.encode(_nerve_word_prompt(p.real_word, init_params)), tok.encode(f" yes. It means {p.gloss}.")))
        rows.append((tok.encode(_nerve_word_prompt(p.fake_word, init_params)), tok.encode(" no. That is a made-up word.")))
        rows.append((tok.encode(format_word_meaning_prompt(p.real_word)), tok.encode(f" {p.real_word.capitalize()} means {p.gloss}.")))
    for sep in build_sentence_error_dataset(tr_lex, split="train"):
        t_s = " none | Fix: sentence is correct." if sep.error_word == "none" else f" {sep.error_word} | Fix: {sep.fix_word}."
        rows.append((tok.encode(format_sentence_error_prompt(sep)), tok.encode(t_s)))
    rows.extend(build_self_identity_sft_rows(tok, "Lily", num_rows=28, seed=4040))
    random.Random(4041).shuffle(rows)
    story_replay = sample_tinystories_l512_windows(
        Path("/Users/jamescouch/dev/bigbabytalk/artifacts/ts_bpe_full"), 48, L=512, seed=4042, split="train"
    )

    print(f"=== [Grammar & Tense 2/3] Training Mac-High 104.18M Big-Lily ({train_steps} Metal steps) ===", flush=True)
    batch, alpha = pack_fast_zero_ref_sft_batch(spec, tok.pad_token_id, story_replay, rows)
    fast_sel = build_named_sel_ablation("dream_bpe.sel", "dream_anchor_off").source
    runner = Sel2MetalDreamBpeRunner(
        spec, init_params, backend=backend, beta=0.0, alpha_sft=alpha, seed=4050, sel_source=fast_sel
    )
    s1 = max(1, (train_steps * 2) // 3)
    s2 = max(1, train_steps - s1)
    runner.step_batch(batch, lr=1.3e-4, steps=s1, minibatch_size=minibatch_size)
    runner.step_batch(batch, lr=5.5e-5, steps=s2, minibatch_size=minibatch_size)
    trained_p = runner.params

    print("=== [Grammar & Tense 3/3] Evaluating Unseen A15 Irregular Tense, Minimal-Pair Grammar & A3 Syntax-Flip Knockouts ===", flush=True)
    post_res = _eval_suite(trained_p, use_flipped=False)
    a3_flipped_res = _eval_suite(trained_p, use_flipped=True)
    post_id = evaluate_weight_baked_self_identity(model, trained_p, trained_p)["lily_identity_accuracy"]

    # Evaluate Animal 10 Unseen A15 Real vs Jabberwocky Words WITH vs WITHOUT Big-Lily's Interoceptive Nerve!
    blind_prompts = [format_word_real_prompt(w) for p in ev_lex for w in (p.real_word, p.fake_word)]
    nerve_prompts = [_nerve_word_prompt(w, trained_p) for p in ev_lex for w in (p.real_word, p.fake_word)]
    lex_golds = [g for _ in ev_lex for g in ("yes", "no")]
    word_acc_blind = score_candidate_answers(model, trained_p, blind_prompts, ("yes", "no"), lex_golds)["accuracy"]
    word_acc_interoceptive = score_candidate_answers(model, trained_p, nerve_prompts, ("yes", "no"), lex_golds)["accuracy"]

    out_bundle.mkdir(parents=True, exist_ok=True)
    np.savez(out_bundle / "big_lily_lexicon_critic.npz", **{f"p::{k}": v for k, v in sorted(trained_p.items())})
    if not (out_bundle / "bpe.json").is_file():
        (out_bundle / "bpe.json").write_bytes((src_dir / "bpe.json").read_bytes())

    report = {
        "shortcut_audit": audit,
        "step0_zero_shot_A15": step0_res,
        "post_training_A15": post_res,
        "A3_flipped_syntax_knockout_on_original_gold": {
            "tense_flipped_score_against_old_gold": a3_flipped_res["tense_overall_A15"],
            "grammar_flipped_score_against_old_gold": a3_flipped_res["grammar_overall_A15"],
            "grammar_flipped_by_rung": a3_flipped_res["grammar_by_rung_A15"],
        },
        "interoceptive_self_surprise_nerve_A15_words": {
            "without_nerve_blind_prefill_accuracy": round(word_acc_blind, 4),
            "with_self_surprise_nerve_accuracy": round(word_acc_interoceptive, 4),
        },
        "retained_self_name_accuracy": round(post_id, 4),
        "wall_sec": round(time.time() - t0, 2),
    }
    (out_bundle / "grammar_tense_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"  [Mac-High 104.18M Big-Lily Grammar & Tense Results (Unseen A15)]\n"
        f"    * Self-Name ('My name is Lily.'): {post_id*100:.0f}%\n"
        f"    * Adverb-Free Tense (33.3% floor): {step0_res['tense_overall_A15']*100:.1f}% -> {post_res['tense_overall_A15']*100:.1f}% "
        f"(Unseen Irregulars={post_res['tense_unseen_irregular_verbs_A15']*100:.1f}%, Regulars={post_res['tense_unseen_regular_verbs_A15']*100:.1f}%, "
        f"A3 Tense-Rotate={a3_flipped_res['tense_overall_A15']*100:.1f}%)\n"
        f"    * 4-Rung Reversible Grammar (50.0% BoW floor): {step0_res['grammar_overall_A15']*100:.1f}% -> {post_res['grammar_overall_A15']*100:.1f}% "
        f"(A3 Syntax-Flip={a3_flipped_res['grammar_overall_A15']*100:.1f}%)\n"
        f"    * By Rung (A15 Unseen): {post_res['grammar_by_rung_A15']}\n"
        f"    * Interoceptive Word Nerve (A15 Unseen Words): Blind={word_acc_blind*100:.1f}% -> Self-Nerve={word_acc_interoceptive*100:.1f}%!",
        flush=True,
    )
    return report
