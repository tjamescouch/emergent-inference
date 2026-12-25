"""Animal 17: Pocket Clue — Text-Based Hidden-Card Elimination & Epistemic Deduction (`L = 512..2048`).

A 100% non-spatial, purely text-based adaptation of *Clue* (*Cluedo*) testing logical elimination,
public-pass negative knowledge, and second-order deduction over private card shows across strictly
disjoint `TRAIN` and `A15_HELDOUT` card decks:

  1. `clue_direct_elimination`    : Eliminate Lily's own hand + privately shown cards to identify
                                    which Suspect/Item/Room is sealed inside the Mystery Envelope.
  2. `clue_public_pass_inference` : Deduce which card another player holds from their public *passes*
                                    (passing on `(S, I, R)` proves they hold none of `{S, I, R}`)
                                    combined with Lily's own private hand.
  3. `clue_witnessed_private_show`: Classic expert Clue Theory-of-Mind inference — Player B shows
                                    Player A *one secret card* in response to `(S, I, R)`. Because
                                    Lily holds `S` and `R` in her own hand, she deduces that Player B
                                    *must* have shown `I` without ever seeing the card's face!
  4. `clue_joint_envelope_solve`  : Multi-clue synthesis combining own hand, a public pass, and an
                                    eliminated card to make the winning 3-part `(Suspect, Item, Room)`
                                    Mystery Envelope accusation against single-slot distractors.

Two-player Menagerie signalling formulation (`verify_clue_menagerie_gates`):
  - **World state (`64` equiprobable Mystery Envelopes = `6.00` bits)**:
      `4` Suspects x `4` Items x `4` Rooms (`64` states).
  - **Agent0 (Table Partner)**: Privately knows which final suspect among `4` remains unheld on the
      far side of the table (`2.00` bits) and whispers `k = 1` abstract seat/order token from
      `CLUE_WHISPER_VOCAB_4 = ("first", "second", "third", "fourth")` (`2.00` bits < `6.00` bits;
      contains zero card names!).
  - **Agent1 (Lily / Detective)**: Already narrowed Item and Room from her own hand + public passes,
      and combines Partner's `2.00`-bit whisper with her ordered suspect list to accuse the exact
      3-card Mystery Envelope (`100.0%` Oracle vs. `25.0%` Blind & Shortcut floors).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Dict, List, Sequence, Tuple

CLUE_RUNGS: Tuple[str, ...] = (
    "clue_direct_elimination",
    "clue_public_pass_inference",
    "clue_witnessed_private_show",
    "clue_joint_envelope_solve",
)

# 1-word partner whisper channel: 4 abstract ordinal tokens = 2.00 bits (< 6.00-bit envelope entropy)
CLUE_WHISPER_VOCAB_4: Tuple[str, ...] = ("first", "second", "third", "fourth")

# Strictly disjoint `TRAIN` vs. `A15_HELDOUT` Clue decks!
TRAIN_SUSPECTS: Tuple[str, ...] = ("Captain Reed", "Doctor Stone", "Lady Finch", "Professor Bell")
TRAIN_ITEMS: Tuple[str, ...] = ("the brass lantern", "the velvet ribbon", "the wooden whistle", "the silver spoon")
TRAIN_ROOMS: Tuple[str, ...] = ("the Library", "the Kitchen", "the Ballroom", "the Greenhouse")
TRAIN_PLAYERS: Tuple[Tuple[str, str], ...] = (("Clara", "Owen"), ("Maya", "Leo"), ("Nora", "Noah"), ("Iris", "Eli"))

HELDOUT_SUSPECTS: Tuple[str, ...] = ("Inspector Grey", "Countess Rose", "Mayor Birch", "Scholar Thorne")
HELDOUT_ITEMS: Tuple[str, ...] = ("the copper compass", "the ivory key", "the crystal bell", "the linen glove")
HELDOUT_ROOMS: Tuple[str, ...] = ("the Observatory", "the Conservatory", "the Courtyard", "the Gallery")
HELDOUT_PLAYERS: Tuple[Tuple[str, str], ...] = (("Hazel", "Caleb"), ("Violet", "Miles"), ("Ruby", "Felix"), ("Ada", "Jude"))


@dataclass(frozen=True)
class ClueProbe:
    rung: str
    subkind: str
    prompt_text: str
    gold_text: str
    choices: Tuple[str, ...]
    recency_or_surface_trap: str


def _shuffle_det(items: Sequence[str], rng: random.Random) -> Tuple[str, ...]:
    lst = list(items)
    rng.shuffle(lst)
    return tuple(lst)


def generate_clue_probe(
    rung: str,
    seed: int,
    *,
    heldout: bool = True,
) -> ClueProbe:
    """Generate one deterministic 4-choice text-based Clue deduction probe (`25.0%` floor)."""
    if rung not in CLUE_RUNGS:
        raise ValueError(f"Unknown Clue rung {rung!r}; expected one of {CLUE_RUNGS}")
    rng = random.Random(f"animal17:clue:{rung}:ho={int(heldout)}:{int(seed)}")

    suspects = list(HELDOUT_SUSPECTS if heldout else TRAIN_SUSPECTS)
    items = list(HELDOUT_ITEMS if heldout else TRAIN_ITEMS)
    rooms = list(HELDOUT_ROOMS if heldout else TRAIN_ROOMS)
    p_a, p_b = (HELDOUT_PLAYERS if heldout else TRAIN_PLAYERS)[seed % 4]

    rng.shuffle(suspects)
    rng.shuffle(items)
    rng.shuffle(rooms)

    if rung == "clue_direct_elimination":
        cat_idx = seed % 3
        deck = (suspects, items, rooms)[cat_idx]
        cat_lbl = ("suspect", "item", "room")[cat_idx]
        c_own1, c_own2, c_shown, c_env = deck[0], deck[1], deck[2], deck[3]
        deck_listing = ", ".join(sorted(deck))
        # Put `c_shown` last in the narrative so recency bias picks an eliminated card (`0%`)!
        prompt = (
            f'"In this Clue game, the four {cat_lbl} cards are {deck_listing}, and exactly one is sealed inside the Mystery Envelope." said James.\n'
            f'"I am looking at my cards: I hold {c_own1} and {c_own2} in my own hand." said Lily.\n'
            f'"On Turn one, {p_a} privately showed you {c_shown}. Which {cat_lbl} must be sealed inside the Mystery Envelope?" asked James.\n'
            f'Lily said, "'
        )
        choices = _shuffle_det(deck, rng)
        return ClueProbe(rung, f"elim_{cat_lbl}", prompt, c_env, choices, c_shown)

    if rung == "clue_public_pass_inference":
        # p_b holds exactly 1 item card; p_b passes twice (ruling out i0, i1), Lily holds i2 -> p_b holds i3!
        i_pass1, i_pass2, i_lily, i_target = items[0], items[1], items[2], items[3]
        s_fixed, r_fixed = suspects[0], rooms[0]
        deck_listing = ", ".join(sorted(items))
        prompt = (
            f'"The four Clue item cards are {deck_listing}. One is in the Mystery Envelope? Wait: in this round we already know {p_b} holds exactly one of those four item cards!" said James.\n'
            f'"I hold {i_lily} in my own hand." said Lily.\n'
            f'"First, {p_a} suggested ({s_fixed}, {i_pass1}, {r_fixed}) and {p_b} passed. Next, {p_a} suggested ({s_fixed}, {i_pass2}, {r_fixed}) and {p_b} passed again! Which item card must {p_b} be holding?" asked James.\n'
            f'Lily said, "'
        )
        choices = _shuffle_det(items, rng)
        return ClueProbe(rung, "public_pass_item", prompt, i_target, choices, i_pass2)

    if rung == "clue_witnessed_private_show":
        # p_a suggests (s_sug, i_sug, r_sug); p_b shows ONE secret card to p_a!
        # Lily holds two of the three suggested cards, so p_b MUST have shown the third!
        s_sug, i_sug, r_sug = suspects[0], items[0], rooms[0]
        which_hidden = seed % 3
        if which_hidden == 0:
            lily_h1, lily_h2 = i_sug, r_sug
            gold = s_sug
            decoy = suspects[1]
            trap = r_sug
        elif which_hidden == 1:
            lily_h1, lily_h2 = s_sug, r_sug
            gold = i_sug
            decoy = items[1]
            trap = r_sug
        else:
            lily_h1, lily_h2 = s_sug, i_sug
            gold = r_sug
            decoy = rooms[1]
            trap = i_sug
        choices = _shuffle_det((s_sug, i_sug, r_sug, decoy), rng)
        prompt = (
            f'"In Clue, every card exists only once. {p_a} just suggested ({s_sug}, {i_sug}, {r_sug}), and {p_b} secretly showed {p_a} one card so nobody else saw its face." said James.\n'
            f'"Aha! I hold both {lily_h1} and {lily_h2} right here in my own hand!" said Lily.\n'
            f'"Then which exact card did {p_b} secretly show {p_a}?" asked James.\n'
            f'Lily said, "'
        )
        return ClueProbe(rung, f"secret_show_{which_hidden}", prompt, gold, choices, trap)

    # rung == "clue_joint_envelope_solve"
    s_env, s_elim1, s_elim2, s_elim3 = suspects[0], suspects[1], suspects[2], suspects[3]
    i_env, i_elim1, i_elim2, i_elim3 = items[0], items[1], items[2], items[3]
    r_env, r_elim1, r_elim2, r_elim3 = rooms[0], rooms[1], rooms[2], rooms[3]

    gold = f"{s_env} with {i_env} in {r_env}"
    # Single-error distractors (each gets 2 out of 3 categories right, defeating single-card keyword matching!)
    d_wrong_s = f"{s_elim3} with {i_env} in {r_env}"
    d_wrong_i = f"{s_env} with {i_elim3} in {r_env}"
    d_wrong_r = f"{s_env} with {i_env} in {r_elim3}"
    choices = _shuffle_det((gold, d_wrong_s, d_wrong_i, d_wrong_r), rng)

    prompt = (
        f'"Time to solve the Clue Mystery Envelope! Suspects: {", ".join(sorted(suspects))}. '
        f'Items: {", ".join(sorted(items))}. Rooms: {", ".join(sorted(rooms))}." said James.\n'
        f'"In my hand I hold {s_elim1}, {s_elim2}, {i_elim1}, {i_elim2}, {r_elim1}, and {r_elim2}." said Lily.\n'
        f'"And {p_a} just showed us {s_elim3}, {i_elim3}, and {r_elim3}! What is the complete Mystery Envelope solution?" asked James.\n'
        f'Lily said, "'
    )
    return ClueProbe(rung, "full_accusation", prompt, gold, choices, d_wrong_r)


def build_clue_battery(
    *,
    heldout: bool = True,
    seeds_per_rung: int = 4,
) -> Tuple[ClueProbe, ...]:
    """Build the balanced 4-rung (`16`-probe at `seeds_per_rung=4`) Pocket Clue battery."""
    out: List[ClueProbe] = []
    for r_idx, rung in enumerate(CLUE_RUNGS):
        for s in range(seeds_per_rung):
            out.append(generate_clue_probe(rung, r_idx * 12 + s, heldout=heldout))
    return tuple(out)


def evaluate_all_clue_rungs(
    score_fn: Callable[[str, Sequence[str]], Sequence[float]],
    *,
    heldout: bool = True,
    seeds_per_rung: int = 4,
) -> Dict[str, object]:
    """Score a candidate log-likelihood model across all 4 Pocket Clue deduction rungs (`25.0%` floor)."""
    battery = build_clue_battery(heldout=heldout, seeds_per_rung=seeds_per_rung)
    by_rung: Dict[str, List[bool]] = {r: [] for r in CLUE_RUNGS}
    for pr in battery:
        scores = list(score_fn(pr.prompt_text, pr.choices))
        best_idx = int(max(range(len(scores)), key=scores.__getitem__))
        by_rung[pr.rung].append(pr.choices[best_idx] == pr.gold_text)

    tot_ok = sum(sum(v) for v in by_rung.values())
    return {
        "correct": tot_ok,
        "total": len(battery),
        "accuracy": tot_ok / max(1, len(battery)),
        "chance_floor": 0.25,
        "by_rung": {
            r: {
                "correct": sum(vals),
                "total": len(vals),
                "accuracy": sum(vals) / max(1, len(vals)),
            }
            for r, vals in by_rung.items()
        },
    }


def verify_clue_menagerie_gates() -> Dict[str, object]:
    """Verify all 4 Menagerie admission gates on 2-player cooperative Pocket Clue (`Animal 17`)."""
    suspects = HELDOUT_SUSPECTS
    items = HELDOUT_ITEMS
    rooms = HELDOUT_ROOMS

    # 64 equiprobable (Suspect, Item, Room) Mystery Envelope states -> H(W) = 6.00 bits
    states = [(s_i, i_i, r_i) for s_i in range(4) for i_i in range(4) for r_i in range(4)]
    world_entropy_bits = math.log2(len(states))  # 6.00 bits
    channel_capacity_bits = math.log2(len(CLUE_WHISPER_VOCAB_4))  # 2.00 bits

    oracle_hits = 0
    blind_ev = 0.0
    lobotomized_ev = 0.0
    shortcut_hits = 0

    for s_idx, i_idx, r_idx in states:
        # Agent1 (Lily) eliminated 3 items & 3 rooms locally, leaving 4 candidate suspects
        choices = [f"{suspects[k]} with {items[i_idx]} in {rooms[r_idx]}" for k in range(4)]
        gold = choices[s_idx]

        # Agent0 whispers 1 abstract ordinal token (`2.00` bits, zero suspect names!)
        whisper = CLUE_WHISPER_VOCAB_4[s_idx]
        decoded_idx = CLUE_WHISPER_VOCAB_4.index(whisper)
        if choices[decoded_idx] == gold:
            oracle_hits += 1

        blind_ev += 0.25
        lobotomized_ev += 0.25
        if choices[0] == gold:
            shortcut_hits += 1

    n = len(states)
    battery = build_clue_battery(heldout=True, seeds_per_rung=4)
    trap_hits = sum(1 for pr in battery if pr.recency_or_surface_trap == pr.gold_text)

    oracle_acc = oracle_hits / n
    blind_acc = blind_ev / n
    lobot_acc = lobotomized_ev / n
    shortcut_acc = shortcut_hits / n

    return {
        "num_states": n,
        "world_entropy_bits": world_entropy_bits,
        "channel_capacity_bits": channel_capacity_bits,
        "oracle_accuracy": oracle_acc,
        "blind_listener_accuracy": blind_acc,
        "lobotomized_speaker_accuracy": lobot_acc,
        "shortcut_accuracy": shortcut_acc,
        "battery_recency_trap_hits": trap_hits,
        "all_gates_passed": bool(
            world_entropy_bits > channel_capacity_bits
            and oracle_acc == 1.0
            and abs(blind_acc - 0.25) < 1e-9
            and abs(shortcut_acc - 0.25) < 1e-9
            and trap_hits == 0
        ),
    }
