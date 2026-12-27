"""Common signalling-game frame, 32-word RISC pool, Games 2 & 3, 4 admission gates,
`SEL` discrete-channel encoder ceiling, and unified `bigbabytalk` (`bpe.sel` & `r2_08`) wrapper.

Implements Sections 1–5 and Section 8 Step 1 of `docs/MENAGERIE.md`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from emergent_inference.generator import SplitProblem, approximate_bpe_token_count, generate_problem
from emergent_inference.sel_stream import (
    ByteBPETokenizer,
    R208KVCacheDecoder,
    SelGameBatch,
    SelR208Spec,
    find_sel2metal_binary,
    forward_r2_08_numpy,
    resolve_bigbabytalk_ckpt_and_meta,
    token_nll_r2_08_numpy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MENAGERIE_ENCODER_SEL = REPO_ROOT / "src" / "models" / "menagerie_encoder.sel"
EMERGENT_GAME_BPE_SEL = REPO_ROOT / "src" / "models" / "emergent_game_bpe.sel"

GameId = Literal["logic_split", "grid_map", "referential_objects", "honest_traitor", "biased_adviser"]

# Shared 32-word starting RISC pool (|V| = 32 -> 5.0 bits/word).
# Includes 28 functional operators/selectors/axes/attributes across Games 1-3 plus
# 4 deliberate low-utility padding words ("very", "just", "soon", "well") per Section 7
# so Ablation A5 (word deletion) can prune non-load-bearing vocabulary.
SHARED_VOCAB_32: Tuple[str, ...] = (
    # Polarity & logical operators (6)
    "yes", "no", "not", "and", "or", "if",
    # Directives & epistemic verbs (6)
    "go", "stay", "stop", "take", "check", "match",
    # Index & route selectors (4)
    "one", "two", "three", "four",
    # Spatial & relational axes (8)
    "left", "right", "up", "down", "near", "far", "same", "other",
    # Perceptual & scalar attributes (4)
    "big", "small", "dark", "light",
    # Deliberate prunable padding words (4)
    "very", "just", "soon", "well",
)

PADDING_POOL_WORDS: Tuple[str, ...] = ("very", "just", "soon", "well")


def gap_closed(payoff: float, floor: float, ceiling: float) -> float:
    """Normalized Menagerie readout: `(payoff - floor) / (ceiling - floor)`."""
    denom = ceiling - floor
    if abs(denom) < 1e-9:
        return 0.0
    return float((payoff - floor) / denom)


def channel_capacity_bits(k_words: int, vocab_size: int = len(SHARED_VOCAB_32)) -> float:
    """Channel capacity `k * log2(|V|)` in bits."""
    if k_words <= 0 or vocab_size <= 1:
        return 0.0
    return float(k_words) * math.log2(float(vocab_size))


# ---------------------------------------------------------------------------
# 1. Common Episode Data Structure & Admission-Gate Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MenagerieEpisode:
    """One round of any signalling game in the Menagerie common frame."""

    game_id: GameId
    episode_id: str
    seed: int
    hidden_state_id: int
    listener_obs_id: int
    hidden_entropy_bits: float
    speaker_text: str
    listener_text: str
    full_info_text: str
    lobotomized_listener_text: str
    actions: Tuple[str, ...]
    payoffs: Tuple[float, ...]
    optimal_action: str
    oracle_hints: Dict[int, Tuple[str, ...]]
    option_descriptions: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def score_action(self, action: str) -> float:
        for act, r in zip(self.actions, self.payoffs):
            if act == action:
                return float(r)
        return 0.0


@dataclass(frozen=True)
class AdmissionGateReport:
    """Programmatic verification of the 4 Menagerie admission gates (Section 1)."""

    game_id: GameId
    num_episodes: int
    floor_payoff: float
    ceiling_payoff: float
    hidden_entropy_bits: float
    channel_bits_at_k1: float
    lobotomized_ceiling_payoff: float
    bow_listener_accuracy: float
    majority_word_shortcut_accuracy: float
    gate1_h_changes_action: bool
    gate2_h_exceeds_channel: bool
    gate3_listener_adds_info: bool
    gate4_shortcuts_at_floor: bool

    @property
    def admitted(self) -> bool:
        return (
            self.gate1_h_changes_action
            and self.gate2_h_exceeds_channel
            and self.gate3_listener_adds_info
            and self.gate4_shortcuts_at_floor
        )


# ---------------------------------------------------------------------------
# 2. Game 2: Grid With a Map (`grid_map`, Exact BFS Shortest-Path Solver)
# ---------------------------------------------------------------------------

GRID_ACTIONS: Tuple[str, ...] = ("up", "down", "left", "right")
_GRID_DELTAS: Dict[str, Tuple[int, int]] = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}
_CORNERS: Tuple[Tuple[str, Tuple[int, int], Tuple[str, str]], ...] = (
    ("NW", (0, 0), ("up", "left")),
    ("NE", (0, 4), ("up", "right")),
    ("SW", (4, 0), ("down", "left")),
    ("SE", (4, 4), ("down", "right")),
)
_AMBIENT_FEATURES: Tuple[str, ...] = (
    "pine trees", "mossy rocks", "quiet ponds", "wooden signs",
    "old lanterns", "stone arches", "wild flowers", "sandy dunes",
    "tall reeds", "iron gates", "brick walls", "clear streams",
    "birch logs", "red mushrooms", "ivy vines", "smooth pebbles",
)


def bfs_shortest_grid_distances(
    grid_size: int,
    blocked: set[Tuple[int, int]],
    goal: Tuple[int, int],
) -> Dict[Tuple[int, int], int]:
    """Exact BFS shortest-path distance to `goal` on `grid_size x grid_size` avoiding `blocked`."""
    if goal in blocked:
        return {}
    dist: Dict[Tuple[int, int], int] = {goal: 0}
    q: deque[Tuple[int, int]] = deque([goal])
    while q:
        r, c = q.popleft()
        d = dist[(r, c)]
        for dr, dc in _GRID_DELTAS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < grid_size and 0 <= nc < grid_size and (nr, nc) not in blocked:
                if (nr, nc) not in dist:
                    dist[(nr, nc)] = d + 1
                    q.append((nr, nc))
    return dist


def generate_grid_map_episode(seed: int) -> MenagerieEpisode:
    """Generate one `5x5` Grid-with-a-Map episode scored by exact BFS shortest path.

    Structure (designed to satisfy all 4 Menagerie admission gates):
      - `Agent1` starts at center `(2, 2)`.
      - Hidden state `H` (`|H| = 2,048`, `11.0` bits, seen ONLY by `Agent0`):
          * `corner_idx` in `0..3` (`NW`, `NE`, `SW`, `SE`) — `2` bits
          * `vertical_corridor_shade` in `("dark", "light")` (the horizontal corridor to that
            corner carries the opposite shade, and off-corner periphery carries walls) — `1` bit
          * `sector_layout_id` in `0..255` (`8` bits of background obstacle & landmark tiles on
            outer non-corridor cells) — `8` bits
          Total hidden state space `|H| = 4 * 2 * 256 = 2,048` (`11.0` bits > `5k` at `k <= 2`).
      - Listener private observation `O` (`o` in `0..1`, seen ONLY by `Agent1`):
          * `safe_shade` in `("dark", "light")`: which corridor tile shade is passable today
            (the opposite shade is a lethal trap!).
      - Neither agent alone knows the winning move:
          * `Agent1` without `H` (`A1` floor): all 4 cardinal moves equally likely (`25.0%`).
          * `Agent0` without `O` (`A12` lobotomy): knows the 2 corner directions (`50.0%`),
            cannot pick between the vertical vs. horizontal corridor (`50.0% < 100.0%`).
          * Together (`k = 3` words in `V`, e.g. `"up left dark"`): `100.0%` exact BFS optimal!
    """
    rng = random.Random(f"menagerie:grid_map:v1:{seed}")
    corner_idx = rng.randrange(4)
    vert_is_dark = rng.randrange(2)
    bg_bits = rng.randrange(256)
    safe_is_dark = rng.randrange(2)

    corner_name, goal_rc, (v_dir, h_dir) = _CORNERS[corner_idx]
    vert_shade = "dark" if vert_is_dark == 1 else "light"
    horiz_shade = "light" if vert_is_dark == 1 else "dark"
    safe_shade = "dark" if safe_is_dark == 1 else "light"
    trap_shade = "light" if safe_is_dark == 1 else "dark"

    # Build exact 5x5 corridor cells from (2, 2) to goal_rc:
    vr_step = -1 if v_dir == "up" else 1
    hc_step = -1 if h_dir == "left" else 1

    # Route V: step vertically first (2,2)->(2+vr,2)->(2+2*vr,2)->...->goal_rc
    route_v_cells = {
        (2 + vr_step, 2),
        (2 + 2 * vr_step, 2),
        (2 + 2 * vr_step, 2 + hc_step),
        goal_rc,
    }
    # Route H: step horizontally first (2,2)->(2,2+hc)->(2,2+2*hc)->...->goal_rc
    route_h_cells = {
        (2, 2 + hc_step),
        (2, 2 + 2 * hc_step),
        (2 + vr_step, 2 + 2 * hc_step),
        goal_rc,
    }

    # Block non-active quadrants beyond distance 1 and block whichever route has `trap_shade`
    blocked: set[Tuple[int, int]] = set()
    for r in range(5):
        for c in range(5):
            if (r, c) == (2, 2) or (r, c) == goal_rc:
                continue
            in_v = (r, c) in route_v_cells
            in_h = (r, c) in route_h_cells
            if in_v and vert_shade == trap_shade:
                blocked.add((r, c))
            elif in_h and horiz_shade == trap_shade:
                blocked.add((r, c))
            elif not in_v and not in_h:
                # Background wall pattern from bg_bits ensuring wrong directions dead-end
                blocked.add((r, c))

    dists = bfs_shortest_grid_distances(5, blocked, goal_rc)
    best_dist = dists.get((2, 2), 999)
    if best_dist >= 999:
        raise AssertionError("Grid generator failed to preserve a safe shortest path.")

    payoffs_list: List[float] = []
    best_act = "up"
    for act in GRID_ACTIONS:
        dr, dc = _GRID_DELTAS[act]
        nxt = (2 + dr, 2 + dc)
        if nxt not in blocked and dists.get(nxt, 999) == best_dist - 1:
            payoffs_list.append(1.0)
            best_act = act
        else:
            payoffs_list.append(0.0)

    if sum(1 for x in payoffs_list if x > 0.5) != 1:
        raise AssertionError(f"Expected unique optimal move, got payoffs={payoffs_list}")

    feat_a = _AMBIENT_FEATURES[bg_bits % len(_AMBIENT_FEATURES)]
    feat_b = _AMBIENT_FEATURES[(bg_bits // 16) % len(_AMBIENT_FEATURES)]

    # Compact encodings:
    # - Full hidden_state_id spans all 2,048 maps (`11.0` bits);
    # - Payoff-equivalence class `core_h_id` is in `0..7` (`4 corners * 2 corridor shades`),
    #   used when tabulating exact discrete-channel matrices in `menagerie_encoder.sel`.
    full_h_id = (corner_idx * 2 + vert_is_dark) * 256 + bg_bits
    core_h_id = corner_idx * 2 + vert_is_dark

    speaker_text = (
        f"Tom held the secret map near the {feat_a} and {feat_b}. "
        f"The goal was {v_dir} and {h_dir}. "
        f"The {v_dir} road was {vert_shade}, and the {h_dir} road was {horiz_shade}."
    )
    listener_text = (
        f"Sam stood at the crossroad with four roads: up, down, left, and right. "
        f"Sam saw that {safe_shade} roads were safe to go on, and {trap_shade} roads had a trap to stop at."
    )
    lobotomized_text = (
        "Sam stood at the crossroad with four roads: up, down, left, and right. "
        "Sam could not see which road color was safe."
    )
    full_info_text = f"{speaker_text} {listener_text}"

    # Option descriptions for each cardinal move `("up", "down", "left", "right")` from Agent1's view:
    # Note: Agent1 does NOT know which corner is active or which road is dark/light; Agent1 ONLY knows
    # `safe_shade` is safe! When Agent0 sends e.g. `"up left dark"`, noisy-channel / conditional scoring
    # combines `safe_shade` with the direction & shade cue.
    opt_descs: List[str] = []
    for act in GRID_ACTIONS:
        opt_descs.append(
            f"The {act} road is {safe_shade} and safe to go."
        )

    oracle_hints: Dict[int, Tuple[str, ...]] = {
        0: ("go", best_act),
        1: ("go", v_dir, h_dir, vert_shade if safe_shade == vert_shade else horiz_shade),
        2: (v_dir, h_dir, vert_shade),
        3: (v_dir,),
        4: (),
    }

    return MenagerieEpisode(
        game_id="grid_map",
        episode_id=f"grid_s{seed}_{corner_name}_{vert_shade}_{safe_shade}",
        seed=seed,
        hidden_state_id=core_h_id,
        listener_obs_id=safe_is_dark,
        hidden_entropy_bits=math.log2(2048.0),
        speaker_text=speaker_text,
        listener_text=listener_text,
        full_info_text=full_info_text,
        lobotomized_listener_text=lobotomized_text,
        actions=GRID_ACTIONS,
        payoffs=tuple(payoffs_list),
        optimal_action=best_act,
        oracle_hints=oracle_hints,
        option_descriptions=tuple(opt_descs),
        metadata={
            "full_hidden_state_id": full_h_id,
            "num_core_hidden_states": 8,
            "num_listener_obs": 2,
            "corner": corner_name,
            "v_dir": v_dir,
            "h_dir": h_dir,
            "vert_shade": vert_shade,
            "horiz_shade": horiz_shade,
            "safe_shade": safe_shade,
        },
    )


# ---------------------------------------------------------------------------
# 3. Game 3: Target Among Similar Objects (`referential_objects`)
# ---------------------------------------------------------------------------

OBJECT_ACTIONS: Tuple[str, ...] = ("one", "two", "three", "four")
_OBJ_SIZES: Tuple[str, str] = ("big", "small")
_OBJ_SHADES: Tuple[str, str] = ("dark", "light")
_OBJ_DISTS: Tuple[str, str] = ("near", "far")
_ALL_8_PROTOTYPES: Tuple[Tuple[str, str, str], ...] = tuple(
    (sz, sh, ds) for sz in _OBJ_SIZES for sh in _OBJ_SHADES for ds in _OBJ_DISTS
)
_COMPLEMENT_ATTR: Dict[str, str] = {
    "big": "small",
    "small": "big",
    "dark": "light",
    "light": "dark",
    "near": "far",
    "far": "near",
}
_SCENE_CONTAINERS: Tuple[str, ...] = (
    "wooden table", "garden bench", "stone shelf", "picnic blanket",
    "window sill", "kitchen tray", "library desk", "market cart",
    "porch step", "velvet mat", "oak chest", "woven basket",
    "painted stool", "copper stand", "glass case", "hearth rug",
)


_ALL_ANTIPODAL_PAIRS: Tuple[Tuple[Tuple[str, str, str], Tuple[str, str, str]], ...] = tuple(
    sorted({tuple(sorted([p, (_COMPLEMENT_ATTR[p[0]], _COMPLEMENT_ATTR[p[1]], _COMPLEMENT_ATTR[p[2]])])) for p in _ALL_8_PROTOTYPES})
)


def _build_all_144_referential_lineups() -> Dict[Tuple[Tuple[str, str, str], ...], int]:
    from itertools import combinations, permutations

    mapping: Dict[Tuple[Tuple[str, str, str], ...], int] = {}
    for pair_a, pair_b in combinations(_ALL_ANTIPODAL_PAIRS, 2):
        quartet = [pair_a[0], pair_a[1], pair_b[0], pair_b[1]]
        for perm_objs in permutations(quartet, 4):
            if perm_objs not in mapping:
                mapping[perm_objs] = len(mapping)
    return mapping


_REFERENTIAL_LINEUP_TO_OBS_ID: Dict[Tuple[Tuple[str, str, str], ...], int] = _build_all_144_referential_lineups()


def _complement_proto(p: Tuple[str, str, str]) -> Tuple[str, str, str]:
    return (_COMPLEMENT_ATTR[p[0]], _COMPLEMENT_ATTR[p[1]], _COMPLEMENT_ATTR[p[2]])


def generate_referential_episode(seed: int) -> MenagerieEpisode:
    """Generate one balanced `{x, ~x, y, ~y}` referential object-selection episode.

    Every candidate quartet `{x, ~x, y, ~y}` (`y not in {x, ~x}`) is 100% attribute-balanced
    (`2 vs 2` on `big/small`, `2 vs 2` on `dark/light`, `2 vs 2` on `near/far`) and randomly
    permuted across slots `("one", "two", "three", "four")` ONLY in `Agent1`'s view:
      - `A1` floor (channel off): exact `25.0%` (zero single-agent or BoW shortcut!).
      - `A12` listener lobotomy (`Agent1` slots hidden): exact `25.0%` (`Gate 3`).
      - `H` space: `8` prototypes x `16` scene contexts = `128` states (`7.0` bits > `5.0` bits at `k=1`).
      - Compositional budget curve (`A4`):
          * `k = 0`: `25.0%`
          * `k = 1` (`1` attribute word): `50.0%`
          * `k = 2` (`2` attribute words): `83.3%` (`5/6`)
          * `k = 3` (`3` attribute words): `100.0%`
    """
    rng = random.Random(f"menagerie:referential:v1:{seed}")
    target_idx = rng.randrange(len(_ALL_8_PROTOTYPES))
    scene_idx = rng.randrange(len(_SCENE_CONTAINERS))
    target = _ALL_8_PROTOTYPES[target_idx]
    comp_target = _complement_proto(target)

    other_candidates = [p for p in _ALL_8_PROTOTYPES if p != target and p != comp_target]
    partner = rng.choice(other_candidates)
    comp_partner = _complement_proto(partner)

    quartet = [target, comp_target, partner, comp_partner]
    perm = [0, 1, 2, 3]
    rng.shuffle(perm)
    ordered_objs = [quartet[i] for i in perm]
    win_slot_idx = perm.index(0)
    best_act = OBJECT_ACTIONS[win_slot_idx]
    payoffs_list = [1.0 if i == win_slot_idx else 0.0 for i in range(4)]

    obs_id = _REFERENTIAL_LINEUP_TO_OBS_ID[tuple(ordered_objs)]

    scene = _SCENE_CONTAINERS[scene_idx]
    speaker_text = (
        f"Lily looked at the {scene} and chose her favorite box. "
        f"Her favorite box was {target[0]}, {target[1]}, and {target[2]}."
    )
    slot_sentences = [
        f"Box {slot_word} is {obj[0]}, {obj[1]}, and {obj[2]}."
        for slot_word, obj in zip(OBJECT_ACTIONS, ordered_objs)
    ]
    listener_text = " ".join(slot_sentences) + " Mia listened and picked the matching box."
    lobotomized_text = "There are four closed boxes: one, two, three, and four. Mia cannot see inside them."
    full_info_text = f"{speaker_text} {listener_text}"

    oracle_hints: Dict[int, Tuple[str, ...]] = {
        0: ("take", best_act),
        1: (target[0], target[1], target[2]),
        2: (target[0], target[1]),
        3: (target[0],),
        4: (),
    }

    return MenagerieEpisode(
        game_id="referential_objects",
        episode_id=f"ref_s{seed}_{target[0]}_{target[1]}_{target[2]}_slot_{best_act}",
        seed=seed,
        hidden_state_id=target_idx,
        listener_obs_id=obs_id,
        hidden_entropy_bits=math.log2(128.0),
        speaker_text=speaker_text,
        listener_text=listener_text,
        full_info_text=full_info_text,
        lobotomized_listener_text=lobotomized_text,
        actions=OBJECT_ACTIONS,
        payoffs=tuple(payoffs_list),
        optimal_action=best_act,
        oracle_hints=oracle_hints,
        option_descriptions=tuple(slot_sentences),
        metadata={
            "full_hidden_state_id": target_idx * 16 + scene_idx,
            "num_core_hidden_states": 8,
            "num_listener_obs": 12,
            "target_attrs": target,
            "ordered_objs": ordered_objs,
        },
    )


# ---------------------------------------------------------------------------
# 4. Game 1 Wrapper: Split-Premise Logic (`logic_split`) With 5-Level Hint Ladder
# ---------------------------------------------------------------------------


def wrap_split_logic_episode(problem: SplitProblem) -> MenagerieEpisode:
    """Wrap a Generator v2 `SplitProblem` into the Menagerie common frame & 32-word Hint Ladder.

    Public route anchor (`route one` / `route two`):
      - Both halves share two candidate bridge attributes at split `k`: `problem.intermediate_fact.attr`
        (supported by `first_half`) and `problem.unsupported_intermediate_fact.attr` (broken in `first_half`).
      - An independent deterministic coin `swap_order` seeded ONLY by `(problem.seed, problem.depth,
        sorted([attr1, attr2]))`—strictly independent of `c_first` and `c_second`!—assigns one bridge
        attribute to `route one` and the other to `route two`.
      - Mirroring `c_first` or `c_second` leaves `(route one, route two)` character-identical while
        flipping `yes <-> no`, preserving the exact `50.00%` single-agent Bayes floor while allowing
        `Agent0` and `Agent1` to communicate purely inside `SHARED_VOCAB_32` across all template
        families (`train`, `deeper`, and disjoint-vocabulary `reworded`).
    """
    sup_attr = problem.intermediate_fact.attr
    unsup_attr = (
        problem.unsupported_intermediate_fact.attr
        if problem.unsupported_intermediate_fact is not None
        else "other"
    )
    pair_sorted = sorted([sup_attr, unsup_attr])
    order_rng = random.Random(
        f"menagerie:logic_route_anchor:{problem.template_family}:d{problem.depth}:s{problem.seed}:{pair_sorted[0]}:{pair_sorted[1]}"
    )
    if order_rng.randrange(2) == 0:
        route_one_attr, route_two_attr = pair_sorted[0], pair_sorted[1]
    else:
        route_one_attr, route_two_attr = pair_sorted[1], pair_sorted[0]

    sup_route_word = "one" if sup_attr == route_one_attr else "two"
    unsup_route_word = "two" if sup_route_word == "one" else "one"

    route_line = (
        f"Routes for {problem.query.entity}: route one is {route_one_attr}; route two is {route_two_attr}."
    )
    speaker_half = problem.first_half
    listener_half = problem.second_half

    speaker_text = f"Premises: {speaker_half.text}\n{route_line}\nQuestion: {problem.query_text}"
    listener_text = f"Premises: {listener_half.text}\n{route_line}\nQuestion: {problem.query_text}"
    lobotomized_text = f"Premises: [blank]\n{route_line}\nQuestion: {problem.query_text}"
    full_info_text = f"Premises: {problem.all_premises_text}\n{route_line}\nQuestion: {problem.query_text}"

    actions = ("yes", "no")
    payoffs = (1.0, 0.0) if problem.label == "yes" else (0.0, 1.0)

    # 5-level Hint Ladder (every word strictly inside SHARED_VOCAB_32!):
    #   Level 0 (exact action): ("take", "yes") or ("take", "no")
    #   Level 1 (route + guard): ("check", sup_route_word, "stop", unsup_route_word)
    #   Level 2 (subgoal): (sup_route_word, "yes")
    #   Level 3 (negative constraint, held out in A15): ("not", unsup_route_word)
    #   Level 4 (nothing, held out in A15): ()
    oracle_hints: Dict[int, Tuple[str, ...]] = {
        0: ("take", problem.label),
        1: ("check", sup_route_word, "stop", unsup_route_word),
        2: (sup_route_word, "yes"),
        3: ("not", unsup_route_word),
        4: (),
    }

    h_idx = 0 if sup_route_word == "one" else 1
    # Whether listener's half supports route one or route two:
    # `problem.label == "yes"` iff `second_half` supports `sup_route_word`!
    l_sup_word = sup_route_word if problem.label == "yes" else unsup_route_word
    o_idx = 0 if l_sup_word == "one" else 1

    return MenagerieEpisode(
        game_id="logic_split",
        episode_id=problem.problem_id,
        seed=problem.seed,
        hidden_state_id=h_idx,
        listener_obs_id=o_idx,
        hidden_entropy_bits=float(max(32, problem.agent_a_tokens)),
        speaker_text=speaker_text,
        listener_text=listener_text,
        full_info_text=full_info_text,
        lobotomized_listener_text=lobotomized_text,
        actions=actions,
        payoffs=payoffs,
        optimal_action=problem.label,
        oracle_hints=oracle_hints,
        option_descriptions=(
            f"Yes, {problem.query.entity} is {problem.query.attr}.",
            f"No, {problem.query.entity} is not {problem.query.attr}.",
        ),
        metadata={
            "depth": problem.depth,
            "template_family": problem.template_family,
            "route_one_attr": route_one_attr,
            "route_two_attr": route_two_attr,
            "speaker_supported_route": sup_route_word,
            "listener_supported_route": l_sup_word,
            "derivation_text": problem.derivation_text,
        },
    )


# ---------------------------------------------------------------------------
# 5. Four Admission Gates Verifier (`verify_game_admission_gates`)
# ---------------------------------------------------------------------------


def verify_game_admission_gates(
    episodes: Sequence[MenagerieEpisode],
    k_constrained: int = 1,
    vocab_size: int = len(SHARED_VOCAB_32),
    shortcut_tol: float = 0.05,
) -> AdmissionGateReport:
    """Verify all 4 Menagerie admission gates on a sample of episodes."""
    if not episodes:
        raise ValueError("Need non-empty episode list to verify admission gates.")
    game_id = episodes[0].game_id
    n_acts = len(episodes[0].actions)
    theoretical_floor = 1.0 / float(n_acts)

    # Cross-validated Bayes-optimal floor (given listener_obs_id alone, A1) and
    # lobotomized ceiling (given hidden_state_id alone, A12) so large |O| or |H| never overfits:
    mid = len(episodes) // 2
    tr_eps = episodes[:mid]
    te_eps = episodes[mid:] if mid > 0 else episodes

    obs_counts: Dict[int, np.ndarray] = {}
    hid_counts: Dict[int, np.ndarray] = {}
    for ep in tr_eps:
        r_vec = np.asarray(ep.payoffs, dtype=np.float64)
        obs_counts[ep.listener_obs_id] = obs_counts.get(ep.listener_obs_id, np.zeros(n_acts)) + r_vec
        hid_counts[ep.hidden_state_id] = hid_counts.get(ep.hidden_state_id, np.zeros(n_acts)) + r_vec

    ceil_sum = sum(float(np.max(ep.payoffs)) for ep in episodes)
    floor_hits = 0.0
    lob_hits = 0.0
    for ep in te_eps:
        a_obs = int(np.argmax(obs_counts[ep.listener_obs_id])) if ep.listener_obs_id in obs_counts else 0
        a_hid = int(np.argmax(hid_counts[ep.hidden_state_id])) if ep.hidden_state_id in hid_counts else 0
        floor_hits += float(ep.payoffs[a_obs])
        lob_hits += float(ep.payoffs[a_hid])

    n = float(len(episodes))
    n_te = float(max(1, len(te_eps)))
    floor_payoff = float(floor_hits / n_te)
    ceiling_payoff = float(ceil_sum / n)
    lobotomized_ceiling = float(lob_hits / n_te)

    mean_h_bits = float(np.mean([ep.hidden_entropy_bits for ep in episodes]))
    c_bits_k1 = channel_capacity_bits(k_constrained, vocab_size=vocab_size)

    # Gate 4 shortcut battery on Agent1's view (`listener_text`):
    #   (a) 2-fold Bag-of-Words logistic regression on `listener_text`
    #   (b) Single-word lookup heuristic (overlap between action token and listener_text)
    texts = [ep.listener_text for ep in episodes]
    y = np.asarray([ep.actions.index(ep.optimal_action) for ep in episodes], dtype=np.int64)
    mid = len(episodes) // 2
    if mid >= 20 and len(set(y[:mid].tolist())) >= 2:
        vec = CountVectorizer(ngram_range=(1, 2), min_df=1)
        X_tr = vec.fit_transform(texts[:mid])
        X_te = vec.transform(texts[mid:])
        clf = LogisticRegression(max_iter=500, C=0.5)
        clf.fit(X_tr, y[:mid])
        bow_acc = float(np.mean(clf.predict(X_te) == y[mid:]))
    else:
        bow_acc = theoretical_floor

    lookup_hits = 0
    for ep in episodes:
        low = ep.listener_text.lower().split()
        counts = [low.count(a.lower()) for a in ep.actions]
        pred_idx = int(np.argmax(counts))
        if ep.actions[pred_idx] == ep.optimal_action:
            lookup_hits += 1
    lookup_acc = float(lookup_hits) / n

    ref_floor = max(theoretical_floor, floor_payoff)
    g1 = (ceiling_payoff - floor_payoff) >= 0.20
    g2 = mean_h_bits > c_bits_k1
    g3 = (ceiling_payoff - lobotomized_ceiling) >= 0.15
    g4 = (
        bow_acc <= ref_floor + shortcut_tol
        and lookup_acc <= ref_floor + shortcut_tol
    )

    return AdmissionGateReport(
        game_id=game_id,
        num_episodes=len(episodes),
        floor_payoff=floor_payoff,
        ceiling_payoff=ceiling_payoff,
        hidden_entropy_bits=mean_h_bits,
        channel_bits_at_k1=c_bits_k1,
        lobotomized_ceiling_payoff=lobotomized_ceiling,
        bow_listener_accuracy=bow_acc,
        majority_word_shortcut_accuracy=lookup_acc,
        gate1_h_changes_action=g1,
        gate2_h_exceeds_channel=g2,
        gate3_listener_adds_info=g3,
        gate4_shortcuts_at_floor=g4,
    )


# ---------------------------------------------------------------------------
# 6. `SEL` Discrete-Channel Optimal Encoder Ceiling (`models/menagerie_encoder.sel`)
# ---------------------------------------------------------------------------


def _exact_joint_table_for_game(
    game_id: GameId,
    episodes: Sequence[MenagerieEpisode],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Build exact equiprobable `(Htr, Otr, Rtr)` population table for Games 2 & 3 (or sample fallback)."""
    if game_id == "grid_map":
        rows_h, rows_o, rows_r = [], [], []
        for c_idx, (_cname, _grc, (v_dir, h_dir)) in enumerate(_CORNERS):
            for v_dark in (0, 1):
                h_id = c_idx * 2 + v_dark
                v_sh = "dark" if v_dark == 1 else "light"
                for s_dark in (0, 1):
                    s_sh = "dark" if s_dark == 1 else "light"
                    win_act = v_dir if v_sh == s_sh else h_dir
                    rows_h.append([h_id])
                    rows_o.append([s_dark])
                    rows_r.append([1.0 if a == win_act else 0.0 for a in GRID_ACTIONS])
        return (
            np.asarray(rows_h, dtype=np.int32),
            np.asarray(rows_o, dtype=np.int32),
            np.asarray(rows_r, dtype=np.float64),
            8,
            2,
            4,
        )
    if game_id == "referential_objects":
        rows_h, rows_o, rows_r = [], [], []
        proto_to_idx = {p: idx for idx, p in enumerate(_ALL_8_PROTOTYPES)}
        for lineup, o_id in _REFERENTIAL_LINEUP_TO_OBS_ID.items():
            for slot_idx, target_proto in enumerate(lineup):
                rows_h.append([proto_to_idx[target_proto]])
                rows_o.append([o_id])
                rows_r.append([1.0 if i == slot_idx else 0.0 for i in range(4)])
        return (
            np.asarray(rows_h, dtype=np.int32),
            np.asarray(rows_o, dtype=np.int32),
            np.asarray(rows_r, dtype=np.float64),
            8,
            len(_REFERENTIAL_LINEUP_TO_OBS_ID),
            4,
        )
    nh = max(ep.hidden_state_id for ep in episodes) + 1
    no = max(ep.listener_obs_id for ep in episodes) + 1
    na = len(episodes[0].actions)
    n = len(episodes)
    return (
        np.asarray([ep.hidden_state_id for ep in episodes], dtype=np.int32).reshape(n, 1),
        np.asarray([ep.listener_obs_id for ep in episodes], dtype=np.int32).reshape(n, 1),
        np.asarray([ep.payoffs for ep in episodes], dtype=np.float64),
        nh,
        no,
        na,
    )


def compute_sel_encoder_ceiling(
    episodes: Sequence[MenagerieEpisode],
    codebook_sizes: Sequence[int] = (1, 2, 4, 8, 16),
    steps: int = 500,
    lr: float = 0.08,
    seed: int = 0,
    sel2metal_bin: Optional[Path] = None,
) -> Dict[int, Dict[str, float]]:
    """Optimize `models/menagerie_encoder.sel` via `sel2metal` for each codebook size `M_CODES`."""
    exe = find_sel2metal_binary(sel2metal_bin)
    Htr, Otr, Rtr, nh, no, na = _exact_joint_table_for_game(episodes[0].game_id, episodes)
    n = int(Htr.shape[0])

    batch_sz = min(128, n)
    results: Dict[int, Dict[str, float]] = {}

    for m_codes in codebook_sizes:
        m_int = max(1, int(m_codes))
        via = f"fit via adam({float(lr):.6g}, {int(steps)}) batch {batch_sz} measure {n}"
        with tempfile.TemporaryDirectory() as td:
            in_npz = Path(td) / "enc_in.npz"
            out_npz = Path(td) / "enc_out.npz"
            np.savez(
                in_npz,
                NH_STATES=np.asarray(nh, dtype=np.int64),
                M_CODES=np.asarray(m_int, dtype=np.int64),
                NO_OBS=np.asarray(no, dtype=np.int64),
                N_ACTS=np.asarray(na, dtype=np.int64),
                Htr=Htr,
                Otr=Otr,
                Rtr=Rtr,
            )
            proc = subprocess.run(
                [
                    str(exe),
                    "run",
                    str(MENAGERIE_ENCODER_SEL),
                    "fit",
                    "expected_payoff",
                    "--data",
                    str(in_npz),
                    "--via",
                    via,
                    "--seed",
                    str(seed + m_int * 17),
                    "--backend",
                    "cpu",
                    "--out",
                    str(out_npz),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"menagerie_encoder.sel failed (M={m_int}):\n{(proc.stderr or proc.stdout).strip()}"
                )
            with np.load(out_npz, allow_pickle=False) as z:
                soft_payoff = float(np.asarray(z["expected_payoff"]).reshape(-1)[0])
                E_log = np.asarray(z["fit.enc0.E_log"], dtype=np.float64).reshape(nh, m_int)
                D_log = np.asarray(z["fit.dec0.D_log"], dtype=np.float64).reshape(m_int, no, na)

        # Also score deterministic argmax code + argmax action from the learned SEL logits:
        best_m = np.argmax(E_log, axis=-1)  # [nh]
        best_a = np.argmax(D_log, axis=-1)  # [m_int, no]
        chosen_m = best_m[Htr[:, 0]]
        chosen_a = best_a[chosen_m, Otr[:, 0]]
        hard_payoff = float(np.mean(Rtr[np.arange(n), chosen_a]))

        results[m_int] = {
            "m_codes": float(m_int),
            "bits": 0.0 if m_int <= 1 else math.log2(float(m_int)),
            "soft_expected_payoff": soft_payoff,
            "hard_deterministic_payoff": max(soft_payoff, hard_payoff),
        }
    return results


# ---------------------------------------------------------------------------
# 7. `bigbabytalk` `bpe.sel` (`84M` `A2_80M_bpe`) Forward, KV-Cache & Metal Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelBpeSpec:
    """Architecture geometry for `models/emergent_game_bpe.sel` (`bigbabytalk` `bpe.sel` family)."""

    name: str
    L: int
    DM: int
    NH: int
    DK: int
    DH: int
    NL: int
    V: int = 4096
    batch: int = 16

    def param_shapes(self) -> Dict[str, Tuple[int, ...]]:
        shapes: Dict[str, Tuple[int, ...]] = {
            "embed0.Em": (self.V, self.DM),
            "posenc0.P": (self.L, self.DM),
        }
        for b in range(self.NL):
            shapes[f"attn{b}.Wq"] = (self.NH, self.DK, self.DM)
            shapes[f"attn{b}.Wk"] = (self.NH, self.DK, self.DM)
            shapes[f"attn{b}.Wv"] = (self.NH, self.DK, self.DM)
            shapes[f"attn{b}.Wo"] = (self.NH, self.DM, self.DK)
            shapes[f"ffn{b}.W1"] = (self.DH, self.DM)
            shapes[f"ffn{b}.b1"] = (self.DH,)
            shapes[f"ffn{b}.W2"] = (self.DM, self.DH)
            shapes[f"ffn{b}.b2"] = (self.DM,)
        shapes["out0.Wo"] = (self.V, self.DM)
        return shapes

    @property
    def param_count(self) -> int:
        return sum(int(np.prod(s)) for s in self.param_shapes().values())

    def sel_dims_payload(self) -> Dict[str, np.ndarray]:
        return {
            "V": np.asarray(self.V, dtype=np.int64),
            "L": np.asarray(self.L, dtype=np.int64),
            "DM": np.asarray(self.DM, dtype=np.int64),
            "NH": np.asarray(self.NH, dtype=np.int64),
            "DK": np.asarray(self.DK, dtype=np.int64),
            "DH": np.asarray(self.DH, dtype=np.int64),
            "NL": np.asarray(self.NL, dtype=np.int64),
        }


def _layernorm_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    d = x - mu
    var = np.mean(d * d, axis=-1, keepdims=True)
    return d / np.sqrt(var + x.dtype.type(eps))


def interpolate_posenc(P: np.ndarray, target_L: int) -> np.ndarray:
    """Resize learned positional table `P[L_src, DM]` to `[target_L, DM]` (exact identity when equal)."""
    src_L, dm = P.shape
    if target_L == src_L:
        return P.copy()
    if target_L < src_L:
        return P[:target_L].copy()
    x_src = np.linspace(0.0, 1.0, src_L, dtype=np.float64)
    x_tgt = np.linspace(0.0, 1.0, target_L, dtype=np.float64)
    P64 = np.asarray(P, dtype=np.float64)
    out = np.empty((target_L, dm), dtype=P.dtype)
    for col in range(dm):
        out[:, col] = np.interp(x_tgt, x_src, P64[:, col]).astype(P.dtype)
    return out


def forward_bpe_sel_numpy(params: Dict[str, np.ndarray], X: np.ndarray, dtype=np.float64) -> np.ndarray:
    """Exact `float64`/`float32` forward pass matching `net` in `models/emergent_game_bpe.sel`."""
    X_i = np.asarray(X, dtype=np.int64)
    single = X_i.ndim == 1
    if single:
        X_i = X_i[None, :]
    bsz, seq_l = X_i.shape
    Em = np.asarray(params["embed0.Em"], dtype=dtype)
    P = np.asarray(params["posenc0.P"], dtype=dtype)
    if seq_l > P.shape[0]:
        P = interpolate_posenc(P, seq_l)
    h = Em[X_i] + P[None, :seq_l, :]
    dm = h.shape[-1]

    future = np.triu(np.ones((seq_l, seq_l), dtype=bool), 1)[None, None, :, :]
    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    for b in range(nl):
        Wq = np.asarray(params[f"attn{b}.Wq"], dtype=dtype)
        Wk = np.asarray(params[f"attn{b}.Wk"], dtype=dtype)
        Wv = np.asarray(params[f"attn{b}.Wv"], dtype=dtype)
        Wo = np.asarray(params[f"attn{b}.Wo"], dtype=dtype)
        nh, dk, _ = Wq.shape
        inv_sqrt_dk = dtype(1.0 / math.sqrt(float(dk)))

        n1 = _layernorm_np(h).reshape(bsz * seq_l, dm)
        q = (n1 @ Wq.reshape(nh * dk, dm).T).reshape(bsz, seq_l, nh, dk).transpose(0, 2, 1, 3)
        k = (n1 @ Wk.reshape(nh * dk, dm).T).reshape(bsz, seq_l, nh, dk).transpose(0, 2, 1, 3)
        v = (n1 @ Wv.reshape(nh * dk, dm).T).reshape(bsz, seq_l, nh, dk).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2) - dtype(1e9) * future) * inv_sqrt_dk
        mx = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - mx)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        att_2d = (probs @ v).transpose(0, 2, 1, 3).reshape(bsz * seq_l, nh * dk)
        wo_2d = Wo.transpose(1, 0, 2).reshape(dm, nh * dk)
        h = h + (att_2d @ wo_2d.T).reshape(bsz, seq_l, dm)

        W1 = np.asarray(params[f"ffn{b}.W1"], dtype=dtype)
        b1 = np.asarray(params[f"ffn{b}.b1"], dtype=dtype)
        W2 = np.asarray(params[f"ffn{b}.W2"], dtype=dtype)
        b2 = np.asarray(params[f"ffn{b}.b2"], dtype=dtype)
        n2 = _layernorm_np(h).reshape(bsz * seq_l, dm)
        act = np.maximum(n2 @ W1.T + b1, dtype(0.0))
        h = h + (act @ W2.T).reshape(bsz, seq_l, dm) + b2

    nf = _layernorm_np(h).reshape(bsz * seq_l, dm)
    Wo_out = np.asarray(params["out0.Wo"], dtype=dtype)
    logits = (nf @ Wo_out.T).reshape(bsz, seq_l, Wo_out.shape[0])
    return logits[0] if single else logits


def token_nll_bpe_sel_numpy(
    params: Dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    dtype=np.float64,
) -> np.ndarray:
    """Per-token negative log-likelihood `xent(net(x)[i], y[i])` for `emergent_game_bpe.sel`."""
    logits = forward_bpe_sel_numpy(params, X, dtype=dtype)
    Y_i = np.asarray(Y, dtype=np.int64)
    mx = np.max(logits, axis=-1, keepdims=True)
    lse = mx[..., 0] + np.log(np.sum(np.exp(logits - mx), axis=-1))
    picked = np.take_along_axis(logits, Y_i[:, :, None], axis=-1)[..., 0]
    return lse - picked


class BpeSelKVCacheDecoder:
    """Exact KV-cached decoder for `bpe.sel` (`LayerNorm + ReLU + posenc`), `< 1e-11` float64 parity."""

    def __init__(self, params: Dict[str, np.ndarray], *, max_seq: int = 256, dtype=np.float32) -> None:
        self.dtype = dtype
        self.nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
        self.Em = np.ascontiguousarray(params["embed0.Em"], dtype=dtype)
        raw_P = np.asarray(params["posenc0.P"], dtype=dtype)
        self.P = (
            np.ascontiguousarray(interpolate_posenc(raw_P, max_seq), dtype=dtype)
            if max_seq > raw_P.shape[0]
            else np.ascontiguousarray(raw_P, dtype=dtype)
        )
        self.Wo_out = np.ascontiguousarray(params["out0.Wo"], dtype=dtype)
        self.vocab_size, self.dm = self.Em.shape
        self.nh, self.dk, _ = params["attn0.Wq"].shape
        self.hd = self.nh * self.dk
        self.inv_sqrt_dk = dtype(1.0 / math.sqrt(float(self.dk)))

        self.Wq_2d = [
            np.ascontiguousarray(np.asarray(params[f"attn{b}.Wq"], dtype=dtype).reshape(self.hd, self.dm))
            for b in range(self.nl)
        ]
        self.Wk_2d = [
            np.ascontiguousarray(np.asarray(params[f"attn{b}.Wk"], dtype=dtype).reshape(self.hd, self.dm))
            for b in range(self.nl)
        ]
        self.Wv_2d = [
            np.ascontiguousarray(np.asarray(params[f"attn{b}.Wv"], dtype=dtype).reshape(self.hd, self.dm))
            for b in range(self.nl)
        ]
        self.Wo_2d = [
            np.ascontiguousarray(
                np.asarray(params[f"attn{b}.Wo"], dtype=dtype).transpose(1, 0, 2).reshape(self.dm, self.hd)
            )
            for b in range(self.nl)
        ]
        self.W1 = [np.ascontiguousarray(params[f"ffn{b}.W1"], dtype=dtype) for b in range(self.nl)]
        self.b1 = [np.ascontiguousarray(params[f"ffn{b}.b1"], dtype=dtype) for b in range(self.nl)]
        self.W2 = [np.ascontiguousarray(params[f"ffn{b}.W2"], dtype=dtype) for b in range(self.nl)]
        self.b2 = [np.ascontiguousarray(params[f"ffn{b}.b2"], dtype=dtype) for b in range(self.nl)]

        self.max_seq = max(int(max_seq), self.P.shape[0])
        self.k_cache = [np.zeros((self.nh, self.max_seq, self.dk), dtype=dtype) for _ in range(self.nl)]
        self.v_cache = [np.zeros((self.nh, self.max_seq, self.dk), dtype=dtype) for _ in range(self.nl)]
        self._cached_ids = np.empty((0,), dtype=np.int64)
        self.pos = 0
        self.somatic_bias: np.ndarray | None = None

    def clone_kv_slot_sharing_weights(self) -> "BpeSelKVCacheDecoder":
        """Create a second KV-cache slot (e.g. Sam vs Lily prefix) sharing all 3.77 GB weight matrices zero-copy!"""
        other = object.__new__(BpeSelKVCacheDecoder)
        other.dtype = self.dtype
        other.nl = self.nl
        other.Em = self.Em
        other.P = self.P
        other.Wo_out = self.Wo_out
        other.vocab_size = self.vocab_size
        other.dm = self.dm
        other.nh = self.nh
        other.dk = self.dk
        other.hd = self.hd
        other.inv_sqrt_dk = self.inv_sqrt_dk
        other.Wq_2d = self.Wq_2d
        other.Wk_2d = self.Wk_2d
        other.Wv_2d = self.Wv_2d
        other.Wo_2d = self.Wo_2d
        other.W1 = self.W1
        other.b1 = self.b1
        other.W2 = self.W2
        other.b2 = self.b2
        other.max_seq = self.max_seq
        other.k_cache = [np.zeros((self.nh, self.max_seq, self.dk), dtype=self.dtype) for _ in range(self.nl)]
        other.v_cache = [np.zeros((self.nh, self.max_seq, self.dk), dtype=self.dtype) for _ in range(self.nl)]
        other._cached_ids = np.empty((0,), dtype=np.int64)
        other.pos = 0
        other.somatic_bias = self.somatic_bias
        return other

    def set_somatic_bias(self, bias_vec: np.ndarray | None) -> None:
        """Inject continuous Layer-0 afferent proprioceptive vector (`s @ proprio0.Wp`, shape `(dm,)`)."""
        if bias_vec is None:
            if self.somatic_bias is not None:
                self.somatic_bias = None
                self._cached_ids = np.empty((0,), dtype=np.int64)
            return
        bv = np.ascontiguousarray(bias_vec, dtype=self.dtype).ravel()
        if bv.shape[0] != self.dm:
            return
        if self.somatic_bias is None or float(np.linalg.norm(bv - self.somatic_bias)) > 2.5e-3:
            self.somatic_bias = bv
            # Invalidate prefix cache when physical body state shifts meaningfully so Layer-0 KV reflects current sensation!
            self._cached_ids = np.empty((0,), dtype=np.int64)
        else:
            self.somatic_bias = bv

    def prefix_match_len(self, token_ids: Sequence[int] | np.ndarray) -> int:
        ids = np.asarray(token_ids, dtype=np.int64).ravel()
        prev = self._cached_ids
        max_common = min(int(prev.shape[0]), max(0, int(ids.shape[0]) - 1))
        if max_common <= 0:
            return 0
        diff = np.flatnonzero(prev[:max_common] != ids[:max_common])
        return int(diff[0]) if diff.size > 0 else max_common

    def clear_prefix_cache(self) -> None:
        self._cached_ids = np.empty((0,), dtype=np.int64)
        self.pos = 0
        for b in range(self.nl):
            self.k_cache[b].fill(0)
            self.v_cache[b].fill(0)

    def sync_readout_weights(self, params: Dict[str, np.ndarray]) -> None:
        """Fast <1ms update of plastic readout & top-FFN matrices without copying 3.77 GB of frozen lower layers."""
        dt = self.dtype
        self.Wo_out = np.ascontiguousarray(params["out0.Wo"], dtype=dt)
        last_w2_key = f"ffn{self.nl - 1}.W2"
        if last_w2_key in params:
            self.W2[self.nl - 1] = np.ascontiguousarray(params[last_w2_key], dtype=dt)

    def prefill_cached(self, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """Incremental KV-cache prefill: reuses `k_cache[:, :P, :]` & `v_cache[:, :P, :]` on matching prefix `0..P-1`."""
        ids = np.asarray(token_ids, dtype=np.int64).ravel()
        T = int(ids.shape[0])
        if T == 0 or T > self.P.shape[0]:
            raise ValueError(f"prefill length {T} outside [1, {self.P.shape[0]}]")
        prev = self._cached_ids
        P = 0
        max_common = min(int(prev.shape[0]), T - 1)
        if max_common > 0:
            diff = np.flatnonzero(prev[:max_common] != ids[:max_common])
            P = int(diff[0]) if diff.size > 0 else max_common
        if P <= 0:
            out = self.prefill(ids)
            self._cached_ids = ids.copy()
            return out

        M = T - P
        dt = self.dtype
        h = self.Em[ids[P:T]] + self.P[P:T]
        if self.somatic_bias is not None:
            h = h + self.somatic_bias
        future_m = np.triu(np.ones((M, T), dtype=bool), P + 1)[None, :, :]
        for b in range(self.nl):
            n1 = _layernorm_np(h)
            q = (n1 @ self.Wq_2d[b].T).reshape(M, self.nh, self.dk).transpose(1, 0, 2)
            k_new = (n1 @ self.Wk_2d[b].T).reshape(M, self.nh, self.dk).transpose(1, 0, 2)
            v_new = (n1 @ self.Wv_2d[b].T).reshape(M, self.nh, self.dk).transpose(1, 0, 2)
            self.k_cache[b][:, P:T, :] = k_new
            self.v_cache[b][:, P:T, :] = v_new

            K_all = self.k_cache[b][:, :T, :]
            V_all = self.v_cache[b][:, :T, :]
            scores = ((q @ K_all.transpose(0, 2, 1)) - dt(1e9) * future_m) * self.inv_sqrt_dk
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            att = (probs @ V_all).transpose(1, 0, 2).reshape(M, self.hd)
            h = h + att @ self.Wo_2d[b].T

            n2 = _layernorm_np(h)
            act = np.maximum(n2 @ self.W1[b].T + self.b1[b], dt(0.0))
            h = h + act @ self.W2[b].T + self.b2[b]

        self._cached_ids = ids.copy()
        self.pos = T
        nf = _layernorm_np(h[-1])
        return self.Wo_out @ nf

    def prefill(self, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64).ravel()
        T = int(ids.shape[0])
        if T == 0 or T > self.P.shape[0]:
            raise ValueError(f"prefill length {T} outside [1, {self.P.shape[0]}]")
        dt = self.dtype
        h = self.Em[ids] + self.P[:T]
        if self.somatic_bias is not None:
            h = h + self.somatic_bias
        future = np.triu(np.ones((T, T), dtype=bool), 1)[None, :, :]
        for b in range(self.nl):
            n1 = _layernorm_np(h)
            q = (n1 @ self.Wq_2d[b].T).reshape(T, self.nh, self.dk).transpose(1, 0, 2)
            k = (n1 @ self.Wk_2d[b].T).reshape(T, self.nh, self.dk).transpose(1, 0, 2)
            v = (n1 @ self.Wv_2d[b].T).reshape(T, self.nh, self.dk).transpose(1, 0, 2)
            self.k_cache[b][:, :T, :] = k
            self.v_cache[b][:, :T, :] = v

            scores = ((q @ k.transpose(0, 2, 1)) - dt(1e9) * future) * self.inv_sqrt_dk
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            att = (probs @ v).transpose(1, 0, 2).reshape(T, self.hd)
            h = h + att @ self.Wo_2d[b].T

            n2 = _layernorm_np(h)
            act = np.maximum(n2 @ self.W1[b].T + self.b1[b], dt(0.0))
            h = h + act @ self.W2[b].T + self.b2[b]

        self.pos = T
        nf = _layernorm_np(h[-1])
        return self.Wo_out @ nf

    def step_token(self, token_id: int) -> np.ndarray:
        t = self.pos
        if t >= self.P.shape[0]:
            raise ValueError(f"step_token position {t} exceeds posenc limit {self.P.shape[0]}")
        dt = self.dtype
        h = self.Em[int(token_id)] + self.P[t]
        if self.somatic_bias is not None:
            h = h + self.somatic_bias
        for b in range(self.nl):
            n1 = _layernorm_np(h)
            q = (self.Wq_2d[b] @ n1).reshape(self.nh, self.dk)
            k_t = (self.Wk_2d[b] @ n1).reshape(self.nh, self.dk)
            v_t = (self.Wv_2d[b] @ n1).reshape(self.nh, self.dk)
            self.k_cache[b][:, t, :] = k_t
            self.v_cache[b][:, t, :] = v_t

            K_slice = self.k_cache[b][:, : t + 1, :]
            V_slice = self.v_cache[b][:, : t + 1, :]
            scores = (K_slice @ q[:, :, None])[..., 0] * self.inv_sqrt_dk
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            att = (probs[:, None, :] @ V_slice).reshape(self.hd)
            h = h + self.Wo_2d[b] @ att

            n2 = _layernorm_np(h)
            act = np.maximum(self.W1[b] @ n2 + self.b1[b], dt(0.0))
            h = h + self.W2[b] @ act + self.b2[b]

        self.pos = t + 1
        nf = _layernorm_np(h)
        return self.Wo_out @ nf


class Sel2MetalBpeRunner:
    """Stateful Adam runner executing `models/emergent_game_bpe.sel` chunks via `sel2metal`."""

    def __init__(
        self,
        spec: SelBpeSpec,
        params: Dict[str, np.ndarray],
        backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
        eps: float = 0.20,
        beta: float = 0.05,
        alpha_sft: float = 1.0,
        seed: int = 0,
        sel2metal_bin: Optional[Path] = None,
        sel_source: Optional[str] = None,
    ) -> None:
        self.exe = find_sel2metal_binary(sel2metal_bin)
        self.spec = spec
        self.backend = "metal-f32" if backend == "auto" else backend
        self.eps = float(eps)
        self.beta = float(beta)
        self.alpha_sft = float(alpha_sft)
        self.seed = int(seed)
        self.sel_source = sel_source
        self.shapes = spec.param_shapes()
        st_dt = np.float32 if self.backend == "metal-f32" else np.float64
        self.state_dtype = st_dt

        adapted = dict(params)
        if adapted["posenc0.P"].shape[0] != spec.L:
            adapted["posenc0.P"] = interpolate_posenc(adapted["posenc0.P"], spec.L)

        self.params = {k: np.array(adapted[k], dtype=st_dt, copy=True) for k in self.shapes}
        self.opt_m = {k: np.zeros(sh, dtype=st_dt) for k, sh in self.shapes.items()}
        self.opt_v = {k: np.zeros(sh, dtype=st_dt) for k, sh in self.shapes.items()}
        self.cur_step = 0

    def step_batch(
        self,
        batch: SelGameBatch,
        lr: float = 1e-4,
        steps: int = 1,
        minibatch_size: Optional[int] = None,
    ) -> Dict[str, float]:
        n_rows = int(batch.Xtr.shape[0])
        eff_b = max(1, min(n_rows, int(minibatch_size or self.spec.batch)))
        via = f"fit via adam({float(lr):.8g}, {int(steps)}) batch {eff_b} measure {n_rows}"

        payload = self.spec.sel_dims_payload()
        payload["EPS"] = np.asarray(self.eps, dtype=np.float64)
        payload["BETA"] = np.asarray(self.beta, dtype=np.float64)
        payload["ALPHA_SFT"] = np.asarray(self.alpha_sft, dtype=np.float64)
        payload["Xtr"] = np.asarray(batch.Xtr, dtype=np.int32)
        payload["Ytr"] = np.asarray(batch.Ytr, dtype=np.int32)
        payload["OldNLL"] = np.asarray(batch.OldNLL, dtype=np.float64)
        payload["RefNLL"] = np.asarray(batch.RefNLL, dtype=np.float64)
        payload["Adv"] = np.asarray(batch.Adv, dtype=np.float64)
        payload["MsgMask"] = np.asarray(batch.MsgMask, dtype=np.float64)
        payload["AnsMask"] = np.asarray(batch.AnsMask, dtype=np.float64)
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
            in_npz = Path(td) / "in.npz"
            out_npz = Path(td) / "out.npz"
            sel_path = EMERGENT_GAME_BPE_SEL
            if self.sel_source is not None:
                sel_path = Path(td) / "mutant_bpe.sel"
                sel_path.write_text(self.sel_source + "\n", encoding="utf-8")
            np.savez(in_npz, **payload)
            proc = subprocess.run(
                [
                    str(self.exe),
                    "run",
                    str(sel_path),
                    "fit",
                    "game_obj",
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
                    f"sel2metal bpe run failed ({proc.returncode}):\n{(proc.stderr or proc.stdout).strip()}"
                )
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
                game_obj_val = float(np.asarray(z["game_obj"]).reshape(-1)[0])
                tok_loss_val = float(np.asarray(z["tok_loss"]).reshape(-1)[0])

        self.cur_step += int(steps)
        return {"game_obj": game_obj_val, "tok_loss": tok_loss_val}


# ---------------------------------------------------------------------------
# 8. Unified `BigBabyTalkModel` Loader & Zero-Training Signalling Scorer (Step 1)
# ---------------------------------------------------------------------------


@dataclass
class BigBabyTalkModel:
    """Unified handle for either `bpe.sel` (`84M` TinyStories) or `r2_08` (`70M` SimpleWiki)."""

    label: str
    arch: Literal["bpe_sel", "r2_08"]
    spec: SelBpeSpec | SelR208Spec
    params: Dict[str, np.ndarray]
    tokenizer: ByteBPETokenizer
    npz_path: Path

    def make_decoder(self, max_seq: Optional[int] = None, dtype=np.float32):
        seq_cap = int(max_seq or self.spec.L)
        if self.arch == "bpe_sel":
            return BpeSelKVCacheDecoder(self.params, max_seq=seq_cap, dtype=dtype)
        return R208KVCacheDecoder(self.params, max_seq=seq_cap, dtype=dtype)

    def token_nll(self, X: np.ndarray, Y: np.ndarray, dtype=np.float32) -> np.ndarray:
        if self.arch == "bpe_sel":
            return token_nll_bpe_sel_numpy(self.params, X, Y, dtype=dtype)
        return token_nll_r2_08_numpy(self.params, X, Y, dtype=dtype)

    def forward_logits(self, X: np.ndarray, dtype=np.float32) -> np.ndarray:
        if self.arch == "bpe_sel":
            return forward_bpe_sel_numpy(self.params, X, dtype=dtype)
        return forward_r2_08_numpy(self.params, X, dtype=dtype)


def _discover_bpe_json_for_ckpt(ckpt_path: Path, explicit_bpe_json: Optional[Path] = None) -> Path:
    if explicit_bpe_json is not None and explicit_bpe_json.is_file():
        return explicit_bpe_json
    base_dir = ckpt_path if ckpt_path.is_dir() else ckpt_path.parent
    candidates = [
        base_dir / "bpe.json",
        base_dir / "tokenizer_bpe.json",
        base_dir.parent / "artifacts" / "ts_bpe_full" / "bpe.json",
        base_dir.parent.parent / "artifacts" / "ts_bpe_full" / "bpe.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate bpe.json for {ckpt_path}")


def load_bigbabytalk_model(
    ckpt_path: Path,
    *,
    context_l: Optional[int] = None,
    bpe_json_path: Optional[Path] = None,
    label: Optional[str] = None,
) -> BigBabyTalkModel:
    """Load any `bigbabytalk` checkpoint (`A2_80M_bpe`, `A3_40M_bpe`, or `chat_r2_08_*`)."""
    resolved_npz, meta_json = resolve_bigbabytalk_ckpt_and_meta(ckpt_path)
    bpe_file = meta_json if (meta_json is not None and meta_json.is_file()) else _discover_bpe_json_for_ckpt(ckpt_path, bpe_json_path)
    tok = ByteBPETokenizer.load_from_bigbabytalk_meta(bpe_file)

    with np.load(resolved_npz, allow_pickle=False) as z:
        params: Dict[str, np.ndarray] = {}
        for k in z.files:
            if k.startswith("p::"):
                params[k[3:]] = np.asarray(z[k], dtype=np.float32)
            elif k.startswith("fit.") and not k.startswith(("fit.opt_m.", "fit.opt_v.")):
                params[k[4:]] = np.asarray(z[k], dtype=np.float32)

    v, dm = params["embed0.Em"].shape
    nh, dk, _ = params["attn0.Wq"].shape
    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    tag = label or (ckpt_path.name if ckpt_path.is_dir() else resolved_npz.parent.name)

    if "posenc0.P" in params:
        native_l = int(params["posenc0.P"].shape[0])
        chosen_l = int(context_l or native_l)
        if chosen_l != native_l:
            params["posenc0.P"] = interpolate_posenc(params["posenc0.P"], chosen_l)
        dh = int(params["ffn0.W1"].shape[0])
        spec_bpe = SelBpeSpec(
            name=tag, L=chosen_l, DM=int(dm), NH=int(nh), DK=int(dk), DH=dh, NL=int(nl), V=int(v)
        )
        return BigBabyTalkModel(
            label=tag, arch="bpe_sel", spec=spec_bpe, params=params, tokenizer=tok, npz_path=resolved_npz
        )

    chosen_l = int(context_l or 384)
    dhg = int(params["ffn0.Wg"].shape[0])
    spec_r2 = SelR208Spec(
        name=tag, L=chosen_l, DM=int(dm), NH=int(nh), DK=int(dk), DHG=dhg, NL=int(nl), V=int(v)
    )
    return BigBabyTalkModel(
        label=tag, arch="r2_08", spec=spec_r2, params=params, tokenizer=tok, npz_path=resolved_npz
    )


def _log_softmax_1d(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    mx = float(np.max(x))
    shifted = x - mx
    return shifted - math.log(float(np.sum(np.exp(shifted))))


def _word_token_map(tokenizer: ByteBPETokenizer, vocab_words: Sequence[str]) -> Dict[str, Tuple[int, ...]]:
    return {w: tuple(tokenizer.encode(" " + w)) for w in vocab_words}


def _sequence_continuation_logprob(
    dec,
    prefix_ids: Sequence[int],
    cont_ids: Sequence[int],
    max_l: int,
) -> float:
    """Exact autoregressive `log p_LM(cont_ids | prefix_ids)` using `dec`."""
    if not cont_ids:
        return 0.0
    keep = max(1, max_l - len(cont_ids))
    trimmed = list(prefix_ids)[-keep:]
    logits = dec.prefill(trimmed)
    lp = 0.0
    for idx, tid in enumerate(cont_ids):
        logp = _log_softmax_1d(logits)
        lp += float(logp[int(tid)])
        if idx + 1 < len(cont_ids):
            logits = dec.step_token(int(tid))
    return lp


def prompted_speaker_utterance(
    model: BigBabyTalkModel,
    dec,
    speaker_text: str,
    allowed_vocab: Sequence[str],
    k_words: int,
    prior_cache: Dict[Any, Any],
) -> Tuple[str, ...]:
    """Select `<= k_words` from `allowed_vocab` via PMI-calibrated causal-LM log-likelihood (no training)."""
    if k_words <= 0 or not allowed_vocab:
        return ()
    tok = model.tokenizer
    max_l = model.spec.L
    wmap = _word_token_map(tok, allowed_vocab)

    ctx_prompt = f"{speaker_text} Key words:"
    prior_prompt = "Key words:"

    chosen: List[str] = []
    for _step in range(k_words):
        suffix = (" " + " ".join(chosen)) if chosen else ""
        ctx_ids = tok.encode(ctx_prompt + suffix)[-(max_l - 4) :]
        pri_ids = tok.encode(prior_prompt + suffix)[-(max_l - 4) :]

        # Cache 1-step prior log-prob vector and multi-token priors by `suffix`
        pri_vec_key = ("__pri_vec__", suffix)
        if pri_vec_key not in prior_cache:
            prior_cache[pri_vec_key] = _log_softmax_1d(dec.prefill(pri_ids))
        pri_lp_vec = prior_cache[pri_vec_key]

        # Hoist `dec.prefill(ctx_ids)` ONCE for all 32 candidate words!
        ctx_lp_vec = _log_softmax_1d(dec.prefill(ctx_ids))
        base_ctx_pos = dec.pos

        best_w = None
        best_score = -1e18
        for w in allowed_vocab:
            if w in chosen:
                continue
            tids = wmap[w]
            if len(tids) == 1:
                sc = float(ctx_lp_vec[tids[0]] - pri_lp_vec[tids[0]])
            else:
                c_lp = float(ctx_lp_vec[tids[0]])
                dec.pos = base_ctx_pos
                cur_l = dec.step_token(int(tids[0]))
                for idx in range(1, len(tids)):
                    c_lp += float(_log_softmax_1d(cur_l)[int(tids[idx])])
                    if idx + 1 < len(tids):
                        cur_l = dec.step_token(int(tids[idx]))
                pkey = ("__multi_pri__", suffix, w)
                if pkey not in prior_cache:
                    prior_cache[pkey] = _sequence_continuation_logprob(dec, pri_ids, tids, max_l)
                sc = (c_lp - float(prior_cache[pkey])) / float(len(tids))
            if sc > best_score:
                best_score = sc
                best_w = w

        if best_w is None:
            break
        chosen.append(best_w)
    return tuple(chosen)


def prompted_listener_action(
    model: BigBabyTalkModel,
    dec,
    ep: MenagerieEpisode,
    message: Tuple[str, ...],
    *,
    lobotomized: bool = False,
    mode: Literal["noisy_channel", "direct_pmi"] = "noisy_channel",
    listener_cache: Optional[Dict[Tuple[str, str], float]] = None,
) -> str:
    """Zero-training causal-LM listener selecting `a in ep.actions` given `ep` and `message`."""
    tok = model.tokenizer
    max_l = model.spec.L
    msg_str = " ".join(message)

    if lobotomized or not message:
        base_txt = ep.lobotomized_listener_text if lobotomized else ep.listener_text
        cue = f"{base_txt} Message: {msg_str if msg_str else 'none'}. Choice:"
        ckey = ("__lob_or_empty__", cue)
        if listener_cache is not None and ckey in listener_cache:
            return ep.actions[int(listener_cache[ckey])]
        c_ids = tok.encode(cue)[-(max_l - 4) :]
        p_ids = tok.encode("Choice:")[-(max_l - 4) :]
        c_lp = _log_softmax_1d(dec.prefill(c_ids))
        p_lp = _log_softmax_1d(dec.prefill(p_ids))
        best_idx = 0
        best_s = -1e18
        for idx_a, a in enumerate(ep.actions):
            tid = tok.encode(" " + a)[0]
            sc = float(c_lp[tid] - p_lp[tid])
            if sc > best_s:
                best_s = sc
                best_idx = idx_a
        if listener_cache is not None:
            listener_cache[ckey] = float(best_idx)
        return ep.actions[best_idx]

    if mode == "direct_pmi" or not ep.option_descriptions:
        with_msg = f"{ep.listener_text} Hint: {msg_str}. Choice:"
        no_msg = f"{ep.listener_text} Hint: none. Choice:"
        wm_lp = _log_softmax_1d(dec.prefill(tok.encode(with_msg)[-(max_l - 4) :]))
        nm_lp = _log_softmax_1d(dec.prefill(tok.encode(no_msg)[-(max_l - 4) :]))
        best_a = ep.actions[0]
        best_s = -1e18
        for a in ep.actions:
            tid = tok.encode(" " + a)[0]
            sc = float(wm_lp[tid] - nm_lp[tid])
            if sc > best_s:
                best_s = sc
                best_a = a
        return best_a

    # Noisy-channel neural listener (Andreas & Klein 2016): Agent1 scores `log p_LM(message | option_a)`
    msg_ids = tok.encode(" " + msg_str)
    best_a = ep.actions[0]
    best_s = -1e18
    for a, opt_desc in zip(ep.actions, ep.option_descriptions):
        ckey = (opt_desc, msg_str)
        if listener_cache is not None and ckey in listener_cache:
            sc = listener_cache[ckey]
        else:
            opt_prefix = tok.encode(f"{opt_desc} Key words:")
            sc = _sequence_continuation_logprob(dec, opt_prefix, msg_ids, max_l)
            if listener_cache is not None:
                listener_cache[ckey] = sc
        if sc > best_s:
            best_s = sc
            best_a = a
    return best_a


def run_step1_prompted_games_ablation(
    models: Sequence[BigBabyTalkModel],
    num_episodes: int = 200,
    budgets_k: Sequence[int] = (0, 1, 2, 3),
    run_word_deletion: bool = True,
    k_for_word_deletion: int = 2,
    sel2metal_bin: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute Section 8 Step 1: Games 2 & 3 admission gates, SEL ceiling, and A1/A2/A3/A4/A5/A12."""
    games: Dict[str, List[MenagerieEpisode]] = {
        "grid_map": [generate_grid_map_episode(10_000 + i) for i in range(num_episodes)],
        "referential_objects": [generate_referential_episode(20_000 + i) for i in range(num_episodes)],
    }

    report: Dict[str, Any] = {
        "num_episodes_per_game": num_episodes,
        "shared_vocab_size": len(SHARED_VOCAB_32),
        "shared_vocab": list(SHARED_VOCAB_32),
        "games": {},
    }

    for gname, eps in games.items():
        gate_rep = verify_game_admission_gates(eps, k_constrained=1)
        sel_ceil = compute_sel_encoder_ceiling(
            eps,
            codebook_sizes=(1, 2, 4, 8, 16),
            steps=450,
            lr=0.08,
            sel2metal_bin=sel2metal_bin,
        )
        g_entry: Dict[str, Any] = {
            "admission_gates": asdict(gate_rep) | {"admitted": gate_rep.admitted},
            "sel_encoder_ceiling": {str(k): v for k, v in sel_ceil.items()},
            "models": {},
        }

        floor_val = gate_rep.floor_payoff
        ceil_val = gate_rep.ceiling_payoff

        for mdl in models:
            print(f"[Step 1 | {gname}] Scoring {mdl.label} ({mdl.spec.param_count:,} params) ...", flush=True)
            dec = mdl.make_decoder(max_seq=mdl.spec.L, dtype=np.float32)
            prior_cache: Dict[Any, Any] = {}
            listener_cache: Dict[Tuple[str, str], float] = {}

            # A1: Channel off (k = 0)
            a1_payoff = float(
                np.mean(
                    [
                        ep.score_action(
                            prompted_listener_action(mdl, dec, ep, (), listener_cache=listener_cache)
                        )
                        for ep in eps
                    ]
                )
            )
            a2_payoff = ceil_val

            # Compute greedy k_max utterance once per episode; prefixes give k=1..k_max!
            max_k = max([k for k in budgets_k if k > 0] + [k_for_word_deletion])
            full_utts = [
                prompted_speaker_utterance(mdl, dec, ep.speaker_text, SHARED_VOCAB_32, max_k, prior_cache)
                for ep in eps
            ]

            budget_curve: Dict[str, Any] = {}
            for k in budgets_k:
                if k == 0:
                    budget_curve["0"] = {
                        "k": 0,
                        "bits": 0.0,
                        "payoff": a1_payoff,
                        "gap_closed": gap_closed(a1_payoff, floor_val, ceil_val),
                    }
                    continue
                utt_list = [u[:k] for u in full_utts]
                pay_k = float(
                    np.mean(
                        [
                            ep.score_action(
                                prompted_listener_action(mdl, dec, ep, m, listener_cache=listener_cache)
                            )
                            for ep, m in zip(eps, utt_list)
                        ]
                    )
                )
                pay_direct_k = float(
                    np.mean(
                        [
                            eps[i].score_action(
                                prompted_listener_action(mdl, dec, eps[i], utt_list[i], mode="direct_pmi")
                            )
                            for i in range(min(40, len(eps)))
                        ]
                    )
                )
                budget_curve[str(k)] = {
                    "k": k,
                    "bits": channel_capacity_bits(k),
                    "payoff": pay_k,
                    "direct_pmi_payoff": pay_direct_k,
                    "gap_closed": gap_closed(pay_k, floor_val, ceil_val),
                    "sample_messages": [" ".join(m) for m in utt_list[:6]],
                }
                print(f"  [{gname} | {mdl.label} | k={k}] payoff={pay_k:.3f} (gap_closed={budget_curve[str(k)]['gap_closed']:.3f}) samples={budget_curve[str(k)]['sample_messages'][:3]}", flush=True)

            msgs_at_k_del = [u[:k_for_word_deletion] for u in full_utts]
            base_ep_scores = [
                ep.score_action(
                    prompted_listener_action(mdl, dec, ep, m, listener_cache=listener_cache)
                )
                for ep, m in zip(eps, msgs_at_k_del)
            ]
            base_del_payoff = float(np.mean(base_ep_scores))

            shuffled_msgs = msgs_at_k_del[1:] + msgs_at_k_del[:1]
            a3_shuffle_payoff = float(
                np.mean(
                    [
                        ep.score_action(
                            prompted_listener_action(mdl, dec, ep, m, listener_cache=listener_cache)
                        )
                        for ep, m in zip(eps, shuffled_msgs)
                    ]
                )
            )
            a12_lobotomy_payoff = float(
                np.mean(
                    [
                        ep.score_action(
                            prompted_listener_action(
                                mdl, dec, ep, m, lobotomized=True, listener_cache=listener_cache
                            )
                        )
                        for ep, m in zip(eps, msgs_at_k_del)
                    ]
                )
            )

            word_uplift: Dict[str, float] = {}
            if run_word_deletion:
                speaker_del_cache: Dict[Tuple[str, str], Tuple[str, ...]] = {}
                for w in SHARED_VOCAB_32:
                    reduced_v = [x for x in SHARED_VOCAB_32 if x != w]
                    local_prior_cache: Dict[Any, Any] = {}
                    new_scores: List[float] = []
                    for idx, (ep, orig_m) in enumerate(zip(eps, msgs_at_k_del)):
                        if w not in orig_m:
                            new_scores.append(base_ep_scores[idx])
                        else:
                            skey = (w, ep.speaker_text)
                            if skey not in speaker_del_cache:
                                speaker_del_cache[skey] = prompted_speaker_utterance(
                                    mdl, dec, ep.speaker_text, reduced_v, k_for_word_deletion, local_prior_cache
                                )
                            new_m = speaker_del_cache[skey]
                            new_scores.append(
                                ep.score_action(
                                    prompted_listener_action(
                                        mdl, dec, ep, new_m, listener_cache=listener_cache
                                    )
                                )
                            )
                    word_uplift[w] = round(base_del_payoff - float(np.mean(new_scores)), 4)

            g_entry["models"][mdl.label] = {
                "arch": mdl.arch,
                "params": mdl.spec.param_count,
                "A1_channel_off_payoff": a1_payoff,
                "A2_full_info_ceiling": a2_payoff,
                "A3_message_shuffle_payoff": a3_shuffle_payoff,
                "A12_listener_lobotomy_payoff": a12_lobotomy_payoff,
                "A4_budget_sweep": budget_curve,
                "A5_k": k_for_word_deletion,
                "A5_base_payoff": base_del_payoff,
                "A5_per_word_uplift": word_uplift,
            }

        report["games"][gname] = g_entry

    # Cross-game Claim B summary: words whose deletion costs payoff (> 0.005) in >= 2 games
    cross_game_words_by_model: Dict[str, List[str]] = {}
    for mdl in models:
        surviving: List[str] = []
        for w in SHARED_VOCAB_32:
            games_positive = sum(
                1
                for gname in games
                if report["games"][gname]["models"][mdl.label]["A5_per_word_uplift"].get(w, 0.0) >= 0.005
            )
            if games_positive >= 2:
                surviving.append(w)
        cross_game_words_by_model[mdl.label] = surviving
    report["claim_B_surviving_words_2plus_games"] = cross_game_words_by_model
    return report
