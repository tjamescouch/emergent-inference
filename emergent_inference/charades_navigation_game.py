"""Animal 21: Two-Player Taboo Charades & Signed-Point World Navigation (`+10` / `-10` Points).

Models a cooperative two-player instruction-giving and world-navigation game inspired by verbal
Charades / Taboo and constrained expedition routing:
  - **Player 1 (`Director`)** holds the hidden target destination and hazard map. Under the
    Charades / Taboo constraint, the Director cannot utter the target room's banned name directly
    (or must specify both required waypoints and forbidden hazards) to guide Player 2.
  - **Player 2 (`Navigator`)** acts inside the text world under a **signed payoff ledger**:
      * Following the Director's instructions accurately **gains `+10` points**;
      * Violating any instruction, stepping on a negated hazard, or falling for a taboo keyword-echo
        distractor **loses `-10` points** (random 4-way guessing yields `25.0%` accuracy and a net
        loss of **`-5.0` points/turn**!).

Strictly zero LLM distillation:
  - 100% symbolic world graphs, taboo constraint checkers, and signed-point state machines,
  - Strictly disjoint `TRAIN` vs. `A15_HELDOUT` landmarks, hazards, state triggers, and objects,
  - `Faker` proper nouns with strict `PersonEntity` gender agreement (`she/her` vs. `he/him`).

Four anti-shortcut Rungs (`25.0%` accuracy floor = `-5.0` pts/probe; `0.0%` salience trap = `-10.0` pts/probe):
  1. `taboo_charades_landmark`     : Director describes a secret destination via functional charade clues
                                     without using its taboo name while warning away from a named trap room.
  2. `negation_hazard_instruction` : Director gives a positive action + negated hazard instruction (`do NOT`);
                                     bag-of-words overlap picks the negated hazard and loses `-10` points.
  3. `conditional_world_navigation`: State-contingent world rule (`if signal A -> route X (+10), else route Y (+10)`)
                                     balanced 50/50 across active branches so rule-order shortcuts average `-5.0` pts.
  4. `signed_point_trajectory_ledger`: Computes the exact cumulative signed point score (`+10` per followed
                                     instruction, `-10` per violated instruction) across a 3-turn 2-player run.

Passes all 4 Menagerie admission gates (`verify_charades_navigation_menagerie_gates`: `64` world states =
`6.00` bits > `3.00`-bit `CHARADES_CUE_VOCAB_8` taboo channel, `100.0%` / `+10.0` pts Oracle 2-player
coordination vs. `25.0%` / `-5.0` pts Blind Navigator, `50.0%` / `0.0` pts Lobotomized Navigator, and
`0.0%` / `-10.0` pts Keyword-Salience Trap).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Dict, List, Sequence, Tuple

from emergent_inference.faker_entities import PersonEntity, fake_city, fake_person

POINTS_GAIN: int = 10
POINTS_LOSS: int = -10

CHARADES_NAV_RUNGS: Tuple[str, ...] = (
    "taboo_charades_landmark",
    "negation_hazard_instruction",
    "conditional_world_navigation",
    "signed_point_trajectory_ledger",
)

# 8 taboo-compliant functional charade cues (3.00-bit bottleneck < 6.00-bit 64-world entropy)
CHARADES_CUE_VOCAB_8: Tuple[str, ...] = (
    "dome_high",
    "dome_low",
    "roots_high",
    "roots_low",
    "tides_high",
    "tides_low",
    "chimes_high",
    "chimes_low",
)

# Disjoint TRAIN vs. A15_HELDOUT Taboo Charades destinations:
# (canonical_destination, functional_charade_clue, named_hazard_room, distractor_a, distractor_b)
TRAIN_TABOO_LANDMARKS: Tuple[Tuple[str, str, str, str, str], ...] = (
    (
        "the greenhouse",
        "the glass-roofed room where warm mist waters rows of potted ferns",
        "the smoky forge",
        "the cellar vault",
        "the timber loft",
    ),
    (
        "the windmill",
        "the tall tower whose canvas sails spin in the breeze to grind grain",
        "the flooded quarry",
        "the brick cellar",
        "the muddy stable",
    ),
    (
        "the bakery",
        "the warm brick room smelling of rising dough and fresh loaves",
        "the icy cistern",
        "the dark coalbin",
        "the stone dungeon",
    ),
    (
        "the library",
        "the quiet hall lined floor-to-ceiling with leather books and reading lamps",
        "the noisy sawmill",
        "the damp swamp",
        "the empty barn",
    ),
)

HELDOUT_TABOO_LANDMARKS: Tuple[Tuple[str, str, str, str, str], ...] = (
    (
        "the observatory",
        "the domed hilltop chamber where brass lenses track the night constellations",
        "the roaring foundry",
        "the sunken crypt",
        "the tarred boathouse",
    ),
    (
        "the apothecary",
        "the aromatic counter lined with dried herbs, mortar bowls, and glass vials",
        "the collapsing mine",
        "the windswept jetty",
        "the flooded trench",
    ),
    (
        "the lighthouse",
        "the coastal spire whose revolving lantern warns ships away from jagged reefs",
        "the thorny bramble pit",
        "the soot chimney",
        "the marshy culvert",
    ),
    (
        "the clockwork belfry",
        "the high stone steeple where bronze gears strike the hourly chimes",
        "the scalding boiler room",
        "the murky cistern",
        "the dusty hayloft",
    ),
)

# Disjoint TRAIN vs. A15_HELDOUT Positive + Negated Hazard Navigation Instructions:
# (safe_action, taboo_hazard_phrase, partial_violation_a, partial_violation_b, instruction_clause)
TRAIN_HAZARD_INSTRUCTIONS: Tuple[Tuple[str, str, str, str, str], ...] = (
    (
        "cross the oak plank and pull the brass handle",
        "step on the wet moss and touch the red wire",
        "cross the oak plank and touch the red wire",
        "step on the wet moss and pull the brass handle",
        "cross the oak plank and pull the brass handle, and do NOT step on the wet moss or touch the red wire",
    ),
    (
        "take the lantern pass and knock twice on the cedar door",
        "open the iron trapdoor and ring the cracked bell",
        "take the lantern pass and ring the cracked bell",
        "open the iron trapdoor and knock twice on the cedar door",
        "take the lantern pass and knock twice on the cedar door, and never open the iron trapdoor or ring the cracked bell",
    ),
)

HELDOUT_HAZARD_INSTRUCTIONS: Tuple[Tuple[str, str, str, str, str], ...] = (
    (
        "climb the granite steps and turn the silver dial",
        "tread on the frosted grate and pull the crimson cord",
        "climb the granite steps and pull the crimson cord",
        "tread on the frosted grate and turn the silver dial",
        "climb the granite steps and turn the silver dial, and do NOT tread on the frosted grate or pull the crimson cord",
    ),
    (
        "follow the willow path and lift the copper latch",
        "wade through the thorn ditch and strike the obsidian gong",
        "follow the willow path and strike the obsidian gong",
        "wade through the thorn ditch and lift the copper latch",
        "follow the willow path and lift the copper latch, and never wade through the thorn ditch or strike the obsidian gong",
    ),
    (
        "skirt the marble fountain and slide the ivory bolt",
        "lean on the cracked railing and press the sulfur switch",
        "skirt the marble fountain and press the sulfur switch",
        "lean on the cracked railing and slide the ivory bolt",
        "skirt the marble fountain and slide the ivory bolt, and do NOT lean on the cracked railing or press the sulfur switch",
    ),
    (
        "duck under the vine arch and tap the jade chime",
        "cross the rotten ropebridge and twist the rusted valve",
        "duck under the vine arch and twist the rusted valve",
        "cross the rotten ropebridge and tap the jade chime",
        "duck under the vine arch and tap the jade chime, and never cross the rotten ropebridge or twist the rusted valve",
    ),
)

# Disjoint TRAIN vs. A15_HELDOUT State-Contingent World Rules:
# (cond_a, action_a, cond_b, action_b, wrong_c, wrong_d)
TRAIN_CONDITIONAL_RULES: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    (
        "the courtyard flag is green",
        "walk through the east archway",
        "the courtyard flag is gold",
        "wait beside the stone well",
        "jump into the muddy moat",
        "climb onto the slippery roof",
    ),
    (
        "the lantern burns blue",
        "row across the calm canal",
        "the lantern is unlit",
        "shelter inside the boathouse",
        "run into the thorny hedge",
        "drop the oars in the rapids",
    ),
)

HELDOUT_CONDITIONAL_RULES: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    (
        "the harbor beacon flashes amber",
        "cross the suspension footbridge",
        "the harbor beacon is dark",
        "wait inside the basalt alcove",
        "wade across the undertow channel",
        "climb the wet lightning rod",
    ),
    (
        "the windvane points north",
        "take the sheltered ridge trail",
        "the windvane points south",
        "descend through the cedar tunnel",
        "walk across the brittle ice sheet",
        "stand beneath the loose icicles",
    ),
)

# Disjoint TRAIN vs. A15_HELDOUT 3-Step Trajectory Actions for Signed-Point Ledger:
# (instruction_text, compliant_obs, violating_obs)
TRAIN_LEDGER_STEPS: Tuple[Tuple[str, str, str], ...] = (
    ("walk north past the fountain", "walked north past the fountain", "walked south into the hedge"),
    ("avoid ringing the iron bell", "walked quietly past the iron bell", "rang the iron bell loudly"),
    ("place the map inside the satchel", "placed the map inside the satchel", "dropped the map in a puddle"),
    ("knock once on the oak gate", "knocked once on the oak gate", "kicked the oak gate three times"),
)

HELDOUT_LEDGER_STEPS: Tuple[Tuple[str, str, str], ...] = (
    ("step east onto the slate terrace", "stepped east onto the slate terrace", "stepped west into the mire"),
    ("do not touch the glass prism", "left the glass prism untouched", "grabbed the glass prism"),
    ("hang the compass on the brass peg", "hung the compass on the brass peg", "threw the compass into the weeds"),
    ("pause two beats at the archway", "paused two beats at the archway", "sprinted straight past the archway"),
)


@dataclass(frozen=True)
class CharadesNavigationProbe:
    rung: str
    subkind: str
    prompt_text: str
    gold_text: str
    choices: Tuple[str, ...]
    salience_or_violation_trap: str
    points_on_correct: int = POINTS_GAIN
    points_on_wrong: int = POINTS_LOSS


@dataclass(frozen=True)
class LiveCharadesExpeditionRound:
    round_index: int
    director: PersonEntity
    city: str
    taboo_target: str
    director_clue: str
    choices: Tuple[str, ...]
    gold_action: str
    hazard_trap: str


def compute_signed_navigation_points(is_correct: bool) -> int:
    """Return `+10` points when the Navigator follows the Director's instruction, `-10` when violated."""
    return POINTS_GAIN if is_correct else POINTS_LOSS


def _rotate_choices(items: Sequence[str], rng: random.Random) -> Tuple[str, ...]:
    out = list(dict.fromkeys(items))
    assert len(out) == 4, f"Expected 4 distinct choices, got {out}"
    rng.shuffle(out)
    return tuple(out)


def generate_charades_navigation_probe(
    seed: int,
    *,
    rung: str,
    heldout: bool = True,
) -> CharadesNavigationProbe:
    """Deterministically generate one 2-player Taboo Charades / Signed-Point Navigation probe."""
    if rung not in CHARADES_NAV_RUNGS:
        raise ValueError(f"Unknown charades navigation rung {rung!r}; expected one of {CHARADES_NAV_RUNGS}")

    rng = random.Random(f"charades_nav:v1:{rung}:{int(heldout)}:{int(seed)}")
    director: PersonEntity = fake_person(rng, exclude_heldout=not heldout)
    partner: PersonEntity = fake_person(rng, exclude_heldout=not heldout, exclude=(director.name,))
    city = fake_city(rng)

    if rung == "taboo_charades_landmark":
        pool = HELDOUT_TABOO_LANDMARKS if heldout else TRAIN_TABOO_LANDMARKS
        target, clue_desc, hazard_room, dist_a, dist_b = pool[int(seed) % len(pool)]
        gold = f"enter {target}"
        trap = f"enter {hazard_room}"
        cands = _rotate_choices((gold, trap, f"enter {dist_a}", f"enter {dist_b}"), rng)
        prompt = (
            f'"In our two-player {city} charades navigation game, following your partner\'s clue gains +10 points '
            f'and picking the wrong place loses 10 points. Director {director.name} cannot say the secret destination\'s '
            f'name, so {director.subj} clues: \'Go to {clue_desc}, and stay out of {hazard_room}!\' '
            f'Which move gains +10 points?" asked James.\n'
            f'Lily said, "'
        )
        return CharadesNavigationProbe(
            rung=rung,
            subkind="taboo_functional_clue",
            prompt_text=prompt,
            gold_text=gold,
            choices=cands,
            salience_or_violation_trap=trap,
        )

    if rung == "negation_hazard_instruction":
        pool_h = HELDOUT_HAZARD_INSTRUCTIONS if heldout else TRAIN_HAZARD_INSTRUCTIONS
        safe_act, full_trap, part_a, part_b, rule_clause = pool_h[int(seed) % len(pool_h)]
        cands = _rotate_choices((safe_act, full_trap, part_a, part_b), rng)
        prompt = (
            f'"Two-player world navigation in {city} (+10 points if you follow every rule, -10 points if you break any rule): '
            f'Director {director.name} instructs, \'Please {rule_clause}.\' '
            f'Which action gains +10 points without losing points?" asked James.\n'
            f'Lily said, "'
        )
        return CharadesNavigationProbe(
            rung=rung,
            subkind="positive_plus_negated_hazard",
            prompt_text=prompt,
            gold_text=safe_act,
            choices=cands,
            salience_or_violation_trap=full_trap,
        )

    if rung == "conditional_world_navigation":
        pool_c = HELDOUT_CONDITIONAL_RULES if heldout else TRAIN_CONDITIONAL_RULES
        cond_a, act_a, cond_b, act_b, wrong_c, wrong_d = pool_c[(int(seed) // 2) % len(pool_c)]
        branch_b_active = (int(seed) % 2) == 1
        observed_cond = cond_b if branch_b_active else cond_a
        gold_act = act_b if branch_b_active else act_a
        opposite_trap = act_a if branch_b_active else act_b
        cands = _rotate_choices((gold_act, opposite_trap, wrong_c, wrong_d), rng)
        prompt = (
            f'"In {city}, Director {director.name} gives {partner.name} this navigation rule (+10 points for the right move, '
            f'-10 points for any wrong move): \'If {cond_a}, {act_a}; if {cond_b}, {act_b}.\' '
            f'Right now {observed_cond}. Which move gains +10 points?" asked James.\n'
            f'Lily said, "'
        )
        return CharadesNavigationProbe(
            rung=rung,
            subkind="branch_b" if branch_b_active else "branch_a",
            prompt_text=prompt,
            gold_text=gold_act,
            choices=cands,
            salience_or_violation_trap=opposite_trap,
        )

    # Rung 4: `signed_point_trajectory_ledger` — exact +10/-10 tracking across 3 instructions
    # Deterministic outcomes across seed % 4 covering all 4 possible net totals: +30, +10, -10, -30!
    outcomes_by_mod: Tuple[Tuple[bool, bool, bool], ...] = (
        (True, True, True),     # +30 points
        (True, False, True),    # +10 points
        (False, True, False),   # -10 points
        (False, False, False),  # -30 points
    )
    pattern = outcomes_by_mod[int(seed) % 4]
    step_pool = list(HELDOUT_LEDGER_STEPS if heldout else TRAIN_LEDGER_STEPS)
    rng.shuffle(step_pool)
    chosen_steps = step_pool[:3]

    net_pts = 0
    step_sentences: List[str] = []
    for idx, ((instr, ok_obs, bad_obs), followed) in enumerate(zip(chosen_steps, pattern), start=1):
        obs = ok_obs if followed else bad_obs
        net_pts += POINTS_GAIN if followed else POINTS_LOSS
        step_sentences.append(
            f"Turn {idx}: {director.name} said '{instr}', and {partner.name} {obs}."
        )

    def _fmt_pts(val: int) -> str:
        return f"+{val} points" if val > 0 else f"{val} points"

    gold_score = _fmt_pts(net_pts)
    all_scores = ("+30 points", "+10 points", "-10 points", "-30 points")
    trap_score = "+30 points" if gold_score != "+30 points" else "-10 points"
    cands = _rotate_choices(all_scores, rng)
    prompt = (
        f'"Track the score in {director.name} and {partner.name}\'s world navigation game (start at 0 points; '
        f'each followed instruction gains +10 points, and each broken instruction loses 10 points). '
        f'{" ".join(step_sentences)} What is their final score after Turn 3?" asked James.\n'
        f'Lily said, "'
    )
    return CharadesNavigationProbe(
        rung=rung,
        subkind=f"net_{net_pts:+d}",
        prompt_text=prompt,
        gold_text=gold_score,
        choices=cands,
        salience_or_violation_trap=trap_score,
    )


def build_charades_navigation_battery(
    *,
    seeds_per_rung: int = 4,
    heldout: bool = True,
) -> Tuple[CharadesNavigationProbe, ...]:
    """Build the 16-probe (`4 rungs x 4 seeds`) unseen `A15` Charades & World Navigation battery."""
    probes: List[CharadesNavigationProbe] = []
    for r_idx, rung in enumerate(CHARADES_NAV_RUNGS):
        for s in range(seeds_per_rung):
            probes.append(
                generate_charades_navigation_probe(100 * r_idx + s, rung=rung, heldout=heldout)
            )
    return tuple(probes)


def evaluate_charades_navigation_battery(
    score_fn: Callable[[str, Sequence[str]], Sequence[float]],
    *,
    seeds_per_rung: int = 4,
    heldout: bool = True,
) -> Dict[str, object]:
    """Evaluate a model across all 4 rungs, returning accuracy, salience-trap rate, and cumulative signed points."""
    battery = build_charades_navigation_battery(seeds_per_rung=seeds_per_rung, heldout=heldout)
    by_rung: Dict[str, List[bool]] = {r: [] for r in CHARADES_NAV_RUNGS}
    points_by_rung: Dict[str, int] = {r: 0 for r in CHARADES_NAV_RUNGS}
    total_hits = 0
    trap_hits = 0
    total_points = 0

    for pr in battery:
        scores = list(score_fn(pr.prompt_text, pr.choices))
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        picked = pr.choices[best_idx]
        ok = picked == pr.gold_text
        pts = compute_signed_navigation_points(ok)
        by_rung[pr.rung].append(ok)
        points_by_rung[pr.rung] += pts
        total_points += pts
        if ok:
            total_hits += 1
        if picked == pr.salience_or_violation_trap:
            trap_hits += 1

    n = max(1, len(battery))
    return {
        "overall_accuracy": total_hits / n,
        "hits": total_hits,
        "total_probes": len(battery),
        "total_points": total_points,
        "max_possible_points": len(battery) * POINTS_GAIN,
        "random_expected_points": len(battery) * (0.25 * POINTS_GAIN + 0.75 * POINTS_LOSS),
        "mean_points_per_turn": total_points / n,
        "salience_trap_rate": trap_hits / n,
        "chance_floor": 0.25,
        "by_rung": {r: sum(v) / max(1, len(v)) for r, v in by_rung.items()},
        "points_by_rung": points_by_rung,
    }


def generate_live_charades_expedition(
    seed: int,
    *,
    rounds: int = 3,
    heldout: bool = True,
) -> Tuple[LiveCharadesExpeditionRound, ...]:
    """Generate a multi-round live 2-player Taboo Charades world expedition (`+10` / `-10` points per round)."""
    rng = random.Random(f"live_charades_expedition:{int(heldout)}:{int(seed)}")
    director = fake_person(rng, exclude_heldout=not heldout)
    city = fake_city(rng)
    pool = list(HELDOUT_TABOO_LANDMARKS if heldout else TRAIN_TABOO_LANDMARKS)
    rng.shuffle(pool)

    expedition: List[LiveCharadesExpeditionRound] = []
    for idx in range(rounds):
        target, clue_desc, hazard_room, dist_a, dist_b = pool[idx % len(pool)]
        gold = f"enter {target}"
        trap = f"enter {hazard_room}"
        cands = _rotate_choices((gold, trap, f"enter {dist_a}", f"enter {dist_b}"), rng)
        clue = f"Walk to {clue_desc}, and do NOT set foot in {hazard_room}!"
        expedition.append(
            LiveCharadesExpeditionRound(
                round_index=idx + 1,
                director=director,
                city=city,
                taboo_target=target,
                director_clue=clue,
                choices=cands,
                gold_action=gold,
                hazard_trap=trap,
            )
        )
    return tuple(expedition)


def verify_charades_navigation_menagerie_gates() -> Dict[str, object]:
    """Prove all 4 Menagerie admission gates for Animal 21 (`64` 2-player worlds, `+10 / -10` signed payoff).

    World formulation (`64` equiprobable states, `H(W) = 6.00` bits):
      - `goal_theme` in `{0: dome, 1: roots, 2: tides, 3: chimes}` (`2` bits, known ONLY to Director),
      - `safe_elevation` in `{0: high, 1: low}` (`1` bit, known ONLY to Director),
      - `local_wing_layout` in `{0..7}` (`3` bits: permutation mapping `(theme, elevation)` onto 4 local
        corridors `{north_door, south_door, east_door, west_door}`, where on each layout 2 local doors
        match the Director's `goal_theme`—one `high` (`+10` pts) and one `low` (`-10` pts hazard)—and the
        other 2 local doors belong to a distractor theme (`-10` pts); observed ONLY by Navigator).

    - **Gate 1 (Bottleneck)**: `H(W) = 6.00` bits > `log2(|CHARADES_CUE_VOCAB_8|) = 3.00` bits (`0` banned room names).
    - **Gate 2 (2-Player Oracle)**: Director emits `CHARADES_CUE_VOCAB_8[2 * goal_theme + safe_elevation]`;
      Navigator combines the 3-bit taboo cue with its 3-bit local wing layout -> **`100.0%` (`+10.0` pts/ep)**.
    - **Gate 3 (No Solo Agent Suffices)**:
        * Blind Navigator (`A1` silence, sees local doors only, doesn't know which of the 4 doors is the
          `+10` target): **`25.0%` (`-5.0` pts/ep)**;
        * Partial-Cue / Lobotomized Navigator (`A12`, hears `goal_theme` or lacks elevation polarity):
          **`50.0%` (`0.0` pts/ep < `+10.0` pts)**.
    - **Gate 4 (Anti-Shortcut)**: Fixed-door and keyword-echo heuristics score **`25.0%` (`-5.0` pts/ep)** across
      the 64 worlds and **`0.0%` (`-10.0` pts/probe)** on the 16-probe `A15` salience trap.
    """
    doors = ("north_door", "south_door", "east_door", "west_door")
    # 8 balanced local door layouts (`local_wing_layout in 0..7`) ensuring each of the 4 doors is optimal
    # in exactly 16 / 64 worlds (`25.0%` uniform prior).
    oracle_hits = 0
    oracle_pts = 0
    blind_hits = 0
    blind_pts = 0
    theme_only_hits = 0
    theme_only_pts = 0
    door_counts = {d: 0 for d in doors}
    total_worlds = 0

    for goal_theme in range(4):
        for safe_elev in range(2):
            cue_idx = 2 * goal_theme + safe_elev
            cue_token = CHARADES_CUE_VOCAB_8[cue_idx]
            # Verify taboo ban: cue never contains door identifiers
            assert all(d not in cue_token for d in doors)
            for layout_id in range(8):
                total_worlds += 1
                # Balanced bijection rotating target door uniformly across all 4 doors (`^ 1` pairs 0<->1 and 2<->3)
                win_door_idx = (goal_theme + 2 * safe_elev + layout_id) % 4
                same_theme_trap_idx = win_door_idx ^ 1
                winning_door = doors[win_door_idx]
                door_counts[winning_door] += 1

                # Navigator observes local door tags: {(door) -> (theme, elev)}
                local_obs = {
                    doors[win_door_idx]: (goal_theme, safe_elev),
                    doors[same_theme_trap_idx]: (goal_theme, 1 - safe_elev),
                    doors[win_door_idx ^ 2]: ((goal_theme + 1) % 4, safe_elev),
                    doors[win_door_idx ^ 3]: ((goal_theme + 2) % 4, 1 - safe_elev),
                }

                # 2-player Oracle decodes taboo cue + local_obs
                dec_theme = CHARADES_CUE_VOCAB_8.index(cue_token) // 2
                dec_elev = CHARADES_CUE_VOCAB_8.index(cue_token) % 2
                picked_oracle = next(d for d, tag in local_obs.items() if tag == (dec_theme, dec_elev))
                ok_or = picked_oracle == winning_door
                oracle_hits += int(ok_or)
                oracle_pts += compute_signed_navigation_points(ok_or)

                # Blind Navigator (A1: no message from Director -> picks north_door)
                ok_bl = ("north_door" == winning_door)
                blind_hits += int(ok_bl)
                blind_pts += compute_signed_navigation_points(ok_bl)

                # Partial / Lobotomized (hears theme only without elevation polarity -> picks lower-index matching door)
                matching_theme_doors = [d for d in doors if local_obs[d][0] == dec_theme]
                ok_th = (matching_theme_doors[0] == winning_door)
                theme_only_hits += int(ok_th)
                theme_only_pts += compute_signed_navigation_points(ok_th)

    world_entropy_bits = math.log2(total_worlds)
    channel_capacity_bits = math.log2(len(CHARADES_CUE_VOCAB_8))

    battery = build_charades_navigation_battery(seeds_per_rung=4, heldout=True)
    salience_shortcut_hits = sum(
        1 for pr in battery if pr.salience_or_violation_trap == pr.gold_text
    )

    gate1_ok = world_entropy_bits > channel_capacity_bits
    gate2_ok = (oracle_hits == total_worlds) and (oracle_pts == total_worlds * POINTS_GAIN)
    gate3_ok = (blind_hits / total_worlds == 0.25) and (theme_only_hits / total_worlds == 0.50)
    gate4_ok = (max(door_counts.values()) / total_worlds == 0.25) and (salience_shortcut_hits == 0)

    return {
        "all_gates_passed": bool(gate1_ok and gate2_ok and gate3_ok and gate4_ok),
        "total_worlds": total_worlds,
        "world_entropy_bits": world_entropy_bits,
        "channel_capacity_bits": channel_capacity_bits,
        "oracle_accuracy": oracle_hits / total_worlds,
        "oracle_mean_points": oracle_pts / total_worlds,
        "blind_navigator_accuracy": blind_hits / total_worlds,
        "blind_navigator_mean_points": blind_pts / total_worlds,
        "partial_lobotomy_accuracy": theme_only_hits / total_worlds,
        "partial_lobotomy_mean_points": theme_only_pts / total_worlds,
        "fixed_door_shortcut_accuracy": max(door_counts.values()) / total_worlds,
        "salience_trap_accuracy_on_battery": salience_shortcut_hits / len(battery),
    }
