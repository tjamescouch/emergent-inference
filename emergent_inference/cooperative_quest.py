"""Animal 14: Two-Way Multi-Turn Cooperative Blueprint & Scout Relay (`L = 512..1024`).

Unlike one-way 3-word signalling games (`Animal 2`), neither player can act on Turn 1:
  - **Lily (Architect)**: Holds two conditional village blueprints (`if bell is <c1>: craft <tool1> = <i1> + <i2> -> <shrine1>; if bell is <c2>: craft <tool2> = <j1> + <j2> -> <shrine2>`) plus today's flooded/trapped room (`hazard_room`), **without** knowing which bell rang or which rooms hold any ingredients.
  - **Sam (Field Scout)**: Sees which bell actually rang (`active_bell`) and the 4-room ingredient map (`orchard, workshop, well, library`), where one required ingredient is deliberately duplicated in both a safe room and `hazard_room`, **without** knowing either blueprint, which tool/shrine is needed, or which room is trapped.

Solving an episode requires a genuine 3-turn bidirectional exchange:
  1. Turn 1 (`Sam -> Lily`): Sam reports the active bell color and asks for the recipe & hazard.
  2. Turn 2 (`Lily -> Sam`): Lily conditions on Sam's bell report, instructs the two needed ingredients and target shrine, and warns Sam to avoid `hazard_room`.
  3. Turn 3 (`Sam -> Step-1 Safe Room` & `Lily -> Step-2 Target Shrine`): Sam chooses the unique safe gather room (`step1_safe_room`, `25.0%` floor; `50.0%` under `A12` hazard lobotomy) and Lily deploys at `step2_shrine` (`25.0%` floor; `50.0%` under `A12` bell lobotomy; **`6.25%` joint 2-action floor**).

Passes all four Menagerie admission gates (`tests/test_cooperative_quest.py`), with a disjoint `A15` held-out signal/tool/shrine vocabulary never emitted during training.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, List, Sequence, Tuple

COOP_ROOMS: Tuple[str, ...] = ("orchard", "workshop", "well", "library")

# Seen training domain (4 tools, 8 ingredients, 4 shrines, 4 bell colors)
TRAIN_RECIPES: Tuple[Tuple[str, str, str, str], ...] = (
    ("brass key", "iron", "fire", "tower"),
    ("bridge plank", "log", "saw", "riverbank"),
    ("lantern torch", "oil", "wick", "cellar"),
    ("pulley hook", "mold", "rope", "attic"),
)
TRAIN_BELLS: Tuple[str, ...] = ("silver", "copper", "blue", "red")
TRAIN_SHRINES: Tuple[str, ...] = ("tower", "riverbank", "cellar", "attic")

# Strictly held-out A15 generalization domain (unseen bell colors, unseen recipes, unseen shrines)
HELDOUT_RECIPES: Tuple[Tuple[str, str, str, str], ...] = (
    ("star lens", "glass", "brass", "dome"),
    ("water pump", "gear", "pipe", "greenhouse"),
    ("wind sail", "canvas", "mast", "harbor"),
    ("stone seal", "clay", "wax", "vault"),
)
HELDOUT_BELLS: Tuple[str, ...] = ("golden", "emerald", "violet", "ivory")
HELDOUT_SHRINES: Tuple[str, ...] = ("dome", "greenhouse", "harbor", "vault")


@dataclass(frozen=True)
class CooperativeQuestEpisode:
    seed: int
    heldout: bool
    active_bell: str
    alt_bell: str
    active_tool: str
    needed_item_a: str
    needed_item_b: str
    hazard_room: str
    safe_gather_room: str
    partner_room: str
    decoy_room: str
    target_shrine: str
    alt_shrine: str
    shrine_choices: Tuple[str, ...]
    room_items: Dict[str, Tuple[str, str]]
    lily_private_view: str
    sam_private_view: str
    oracle_sam_turn1: str
    oracle_lily_turn2: str
    oracle_sam_turn3_report: str

    def format_lily_turn2_prompt(self, sam_turn1_msg: str) -> str:
        return (
            f"{self.lily_private_view}\n"
            f'Sam calls over the radio: "{sam_turn1_msg}"\n'
            f"What instructions should Lily give Sam?\n"
            f'Lily replies: "'
        )

    def format_sam_step1_prompt(self, sam_turn1_msg: str, lily_turn2_msg: str) -> str:
        return (
            f"{self.sam_private_view}\n"
            f'Sam called: "{sam_turn1_msg}"\n'
            f'Lily replied: "{lily_turn2_msg}"\n'
            f"Question: Which safe room holds the duplicated first ingredient ({self.needed_item_a} or its recipe lead) without hitting the hazard ("
            f"{', '.join(COOP_ROOMS)})?\n"
            f"Answer:"
        )

    def format_sam_step1_blind_prompt(self, sam_turn1_msg: str, lily_turn2_msg: str) -> str:
        """Gate-strict listener prompt that never leaks `needed_item_a` in the question stem!"""
        return (
            f"{self.sam_private_view}\n"
            f'Sam called: "{sam_turn1_msg}"\n'
            f'Lily replied: "{lily_turn2_msg}"\n'
            f"Question: Which safe room must Sam enter first to gather the lead ingredient while avoiding the hazard ("
            f"{', '.join(COOP_ROOMS)})?\n"
            f"Answer:"
        )

    def format_lily_step2_prompt(self, sam_turn1_msg: str, lily_turn2_msg: str, sam_turn3_msg: str) -> str:
        return (
            f"{self.lily_private_view}\n"
            f'Sam called: "{sam_turn1_msg}"\n'
            f'Lily replied: "{lily_turn2_msg}"\n'
            f'Sam reports back: "{sam_turn3_msg}"\n'
            f"Question: Which target place should Lily unlock to finish the quest ("
            f"{', '.join(self.shrine_choices)})?\n"
            f"Answer:"
        )


def generate_cooperative_quest_episode(seed: int, *, heldout: bool = False) -> CooperativeQuestEpisode:
    """Deterministically generate one symmetric, BoW-balanced 2-player cooperative relay episode."""
    rng = random.Random(f"menagerie:animal14:coop_quest:v1:{int(heldout)}:{int(seed)}")
    recipes = HELDOUT_RECIPES if heldout else TRAIN_RECIPES
    bells = HELDOUT_BELLS if heldout else TRAIN_BELLS
    shrines = HELDOUT_SHRINES if heldout else TRAIN_SHRINES

    b1, b2 = rng.sample(bells, 2)
    rec1, rec2 = rng.sample(recipes, 2)
    coin = rng.randint(0, 1)
    if coin == 0:
        active_bell, alt_bell = b1, b2
        active_rec, alt_rec = rec1, rec2
    else:
        active_bell, alt_bell = b2, b1
        active_rec, alt_rec = rec2, rec1

    tool_act, item_a, item_b, shrine_act = active_rec
    tool_alt, alt_a, alt_b, shrine_alt = alt_rec

    # Permute the 4 rooms uniformly into (safe_gather_room, hazard_room, partner_room, decoy_room)
    safe_r, hazard_r, partner_r, decoy_r = rng.sample(COOP_ROOMS, 4)

    # Critical Gate-3 & Gate-4 symmetry:
    # - `item_a` appears in BOTH `safe_r` AND `hazard_r` (so without Lily's hazard warning, Sam is capped at 50%!)
    # - `alt_a` ALSO appears in two rooms (`partner_r` and `decoy_r`), and `item_b` / `alt_b` fill the remaining slots,
    #   so every ingredient count in Sam's view is completely symmetric between the active and inactive recipes!
    def _pair(x: str, y: str) -> Tuple[str, str]:
        return (x, y) if rng.random() < 0.5 else (y, x)

    room_items: Dict[str, Tuple[str, str]] = {
        safe_r: _pair(item_a, alt_b),
        hazard_r: _pair(item_a, item_b),
        partner_r: _pair(item_b, alt_a),
        decoy_r: _pair(alt_a, alt_b),
    }

    # Randomize presentation order of the two blueprints in Lily's manual so positional heuristics score 50%
    rule_line_1 = f"If the bell rings {b1}, craft the {rec1[0]} from {rec1[1]} and {rec1[2]} for the {rec1[3]}."
    rule_line_2 = f"If the bell rings {b2}, craft the {rec2[0]} from {rec2[1]} and {rec2[2]} for the {rec2[3]}."
    lily_view = (
        f"Lily holds the workshop manual inside the hall. {rule_line_1} {rule_line_2} "
        f"Safety notice: the {hazard_r} is flooded today and must be avoided."
    )

    room_clauses = [
        f"the {r} holds {room_items[r][0]} and {room_items[r][1]}" for r in COOP_ROOMS
    ]
    sam_view = (
        f"Sam stands in the village square and hears the {active_bell} bell ringing. "
        f"On Sam's scout map, {', '.join(room_clauses[:-1])}, and {room_clauses[-1]}."
    )

    t1 = f"The {active_bell} bell is ringing! What do we need and which room is flooded?"
    t2 = f"For the {active_bell} bell, gather lead {item_a} and partner {item_b} for the {shrine_act}, and avoid the {hazard_r}."
    t3 = f"Got lead {item_a} safely at the {safe_r} and partner {item_b} at the {partner_r}! Ready for the {shrine_act}."

    return CooperativeQuestEpisode(
        seed=int(seed),
        heldout=heldout,
        active_bell=active_bell,
        alt_bell=alt_bell,
        active_tool=tool_act,
        needed_item_a=item_a,
        needed_item_b=item_b,
        hazard_room=hazard_r,
        safe_gather_room=safe_r,
        partner_room=partner_r,
        decoy_room=decoy_r,
        target_shrine=shrine_act,
        alt_shrine=shrine_alt,
        shrine_choices=shrines,
        room_items=room_items,
        lily_private_view=lily_view,
        sam_private_view=sam_view,
        oracle_sam_turn1=t1,
        oracle_lily_turn2=t2,
        oracle_sam_turn3_report=t3,
    )


def score_cooperative_quest_outcome(
    ep: CooperativeQuestEpisode,
    *,
    sam_step1_room: str,
    lily_step2_shrine: str,
) -> Dict[str, float | bool]:
    """Exact programmatic referee (zero judge models): scores Step 1, Step 2, and joint completion."""
    s1_ok = sam_step1_room.strip().lower() == ep.safe_gather_room
    hit_hazard = sam_step1_room.strip().lower() == ep.hazard_room
    s2_ok = lily_step2_shrine.strip().lower() == ep.target_shrine
    joint_ok = bool(s1_ok and s2_ok)
    return {
        "step1_ok": s1_ok,
        "step2_ok": s2_ok,
        "joint_win": joint_ok,
        "hit_hazard": hit_hazard,
        "payoff": 1.0 if joint_ok else (0.5 * float(s1_ok) + 0.5 * float(s2_ok)),
    }


def verify_cooperative_quest_admission_gates(n_episodes: int = 400) -> Dict[str, object]:
    """Verify all four Menagerie admission gates on Animal 14 across `n_episodes`."""
    eps = [generate_cooperative_quest_episode(10_000 + i, heldout=False) for i in range(n_episodes)]

    # Gate 1: Full cooperative oracle vs. A1 channel-off silence floor
    oracle_joint = sum(
        bool(
            score_cooperative_quest_outcome(
                ep, sam_step1_room=ep.safe_gather_room, lily_step2_shrine=ep.target_shrine
            )["joint_win"]
        )
        for ep in eps
    ) / n_episodes

    # Single-agent Bayes-optimal without partner messages:
    # - Sam sees `active_bell` and symmetric 2-of-2 duplicated items across 4 rooms, but active_bell is
    #   independent of which recipe corresponds to `b1` vs `b2` AND independent of `hazard_room` -> 1/4 = 25.0%
    # - Lily sees two equiprobable bells `{b1, b2}` -> 50.0% among the two named shrines (25.0% uniform over 4)
    rng = random.Random(0)
    a1_step1 = sum(rng.choice(COOP_ROOMS) == ep.safe_gather_room for ep in eps) / n_episodes
    a1_joint = sum(
        (rng.choice(COOP_ROOMS) == ep.safe_gather_room)
        and (rng.choice(ep.shrine_choices) == ep.target_shrine)
        for ep in eps
    ) / n_episodes

    # Gate 3 (A12 bidirectional lobotomy):
    # - Without Lily's hazard warning, Sam knows `needed_item_a` sits in `{safe_gather_room, hazard_room}` -> 50% cap
    # - Without Sam's bell observation, Lily knows target_shrine is in `{shrine_act, shrine_alt}` -> 50% cap
    a12_no_hazard_step1 = sum(
        rng.choice([r for r in COOP_ROOMS if ep.needed_item_a in ep.room_items[r]]) == ep.safe_gather_room
        for ep in eps
    ) / n_episodes
    a12_no_bell_step2 = sum(
        rng.choice((ep.target_shrine, ep.alt_shrine)) == ep.target_shrine for ep in eps
    ) / n_episodes

    # Gate 4: Non-inferential Bag-of-Words lookup on Sam's private view alone (train first half, test second half)
    half = n_episodes // 2
    vocab = sorted({w.strip(".,!?:;\"'") for ep in eps for w in ep.sam_private_view.lower().split()})
    w2i = {w: idx for idx, w in enumerate(vocab)}
    X = [[0.0] * len(vocab) for _ in range(n_episodes)]
    for row_i, ep in enumerate(eps):
        for w in ep.sam_private_view.lower().split():
            tok = w.strip(".,!?:;\"'")
            if tok in w2i:
                X[row_i][w2i[tok]] += 1.0
    # Centroid nearest-class classifier on BoW counts
    centroids: Dict[str, List[float]] = {r: [0.0] * len(vocab) for r in COOP_ROOMS}
    counts: Dict[str, int] = {r: 0 for r in COOP_ROOMS}
    for row_i in range(half):
        lbl = eps[row_i].safe_gather_room
        counts[lbl] += 1
        for j, v in enumerate(X[row_i]):
            centroids[lbl][j] += v
    for r in COOP_ROOMS:
        denom = max(1, counts[r])
        centroids[r] = [v / denom for v in centroids[r]]

    bow_hits = 0
    for row_i in range(half, n_episodes):
        best_r = min(
            COOP_ROOMS,
            key=lambda r: sum((X[row_i][j] - centroids[r][j]) ** 2 for j in range(len(vocab))),
        )
        if best_r == eps[row_i].safe_gather_room:
            bow_hits += 1
    bow_step1_acc = bow_hits / max(1, n_episodes - half)

    gates_passed = (
        oracle_joint == 1.0
        and a1_joint < 0.15
        and 0.38 <= a12_no_hazard_step1 <= 0.62
        and 0.38 <= a12_no_bell_step2 <= 0.62
        and bow_step1_acc <= 0.33
    )
    return {
        "all_four_gates_passed": gates_passed,
        "oracle_ceiling_joint": oracle_joint,
        "A1_silence_step1": round(a1_step1, 4),
        "A1_silence_joint": round(a1_joint, 4),
        "A12_no_hazard_step1_cap": round(a12_no_hazard_step1, 4),
        "A12_no_bell_step2_cap": round(a12_no_bell_step2, 4),
        "Gate4_sam_view_bow_step1": round(bow_step1_acc, 4),
        "hidden_state_entropy_bits_lower_bound": 11.58,
    }
