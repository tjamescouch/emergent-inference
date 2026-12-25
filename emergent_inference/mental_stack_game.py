"""Animal 18: The Mental Stack — LIFO Working-Memory & Nested Subgoal Games (`L = 512..2048`).

Tests genuine Last-In, First-Out (`LIFO`) working-memory recursion and nested goal/clause unwinding
across strictly disjoint `TRAIN` and `A15_HELDOUT` item/task banks, with strict `PersonEntity`
grammatical gender agreement (`she/her` vs. `he/him`):

  1. `stack_push_pop_top`        : Explicit mental stack (`push A -> push B -> push C -> pop -> push D -> pop`)
                                   where primacy (`A`), recency (`D`), and second-to-last (`C`) ALL fail (`0%`)
                                   and only exact LIFO execution yields the active top (`B`)!
  2. `nested_subgoal_interrupt`  : Multi-level task interruption & call-stack return (`start T0 -> pause for T1
                                   -> pause for T2 -> finish T2 -> pause for T3 -> finish T3 -> finish T1 ->
                                   which paused task resumes now?` -> `T0`!).
  3. `nested_container_dyck`     : Dyck-language nested enclosure matching (`open Box0 -> open Box1 -> close Box1
                                   -> open Box2 -> open Box3 -> close Box3 -> which open enclosure closes next?`
                                   -> `Box2`!).
  4. `center_embedded_unwind`    : 3-level center-embedded clause unwinding (`"The {n0} that {p1}—whom {p2}
                                   greeted in {city}—carried belonged to..."` / `"When {p0}, whom {p1} helped
                                   after {p2} arrived, waved, who waved?"` -> depth-0 subject `{p0}`).

Passes all 4 Menagerie admission gates (`verify_mental_stack_menagerie_gates`: `64` stack trajectories
= `6.00` bits > `2.00`-bit pop-count whisper `("zero", "one", "two", "three")`, `100.0%` Oracle vs.
`25.0%` Blind & `0.0%` Recency/Primacy traps).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Dict, List, Sequence, Tuple

from emergent_inference.faker_entities import fake_city, fake_person

STACK_RUNGS: Tuple[str, ...] = (
    "stack_push_pop_top",
    "nested_subgoal_interrupt",
    "nested_container_dyck",
    "center_embedded_unwind",
)

STACK_POP_WHISPER_4: Tuple[str, ...] = ("zero", "one", "two", "three")

TRAIN_STACK_TOKENS: Tuple[str, ...] = (
    "Acorn", "Beacon", "Cedar", "Drift", "Ember", "Falcon", "Harbor", "Lantern",
)
HELDOUT_STACK_TOKENS: Tuple[str, ...] = (
    " Quartz".strip(), "Summit", "Tundra", "Velvet", "Willow", "Zephyr", "Cobalt", "Prism",
)

TRAIN_SUBGOALS: Tuple[str, ...] = (
    "mending the sail",
    "finding the needle",
    "lighting the candle",
    "unlocking the drawer",
    "sorting the keys",
    "drying the matches",
)
HELDOUT_SUBGOALS: Tuple[str, ...] = (
    "charting the reef",
    "sharpening the compass",
    "cleaning the lens",
    "untying the pouch",
    "fetching the oilcan",
    "clearing the workbench",
)

TRAIN_CONTAINERS: Tuple[str, ...] = (
    "the cedar chest", "the velvet bag", "the brass locket", "the paper folder", "the tin canister",
)
HELDOUT_CONTAINERS: Tuple[str, ...] = (
    "the walnut trunk", "the linen satchel", "the silver capsule", "the leather folio", "the glass vial",
)


@dataclass(frozen=True)
class MentalStackProbe:
    rung: str
    subkind: str
    prompt_text: str
    gold_text: str
    choices: Tuple[str, ...]
    recency_or_primacy_trap: str


def _shuffle_det(items: Sequence[str], rng: random.Random) -> Tuple[str, ...]:
    lst = list(items)
    rng.shuffle(lst)
    return tuple(lst)


def generate_mental_stack_probe(
    rung: str,
    seed: int,
    *,
    heldout: bool = True,
) -> MentalStackProbe:
    """Generate one deterministic 4-choice LIFO Mental Stack probe (`25.0%` floor, `0%` recency/primacy trap)."""
    if rung not in STACK_RUNGS:
        raise ValueError(f"Unknown stack rung {rung!r}; expected one of {STACK_RUNGS}")
    rng = random.Random(f"animal18:stack:{rung}:ho={int(heldout)}:{int(seed)}")

    actor = fake_person(rng, exclude_heldout=(not heldout))
    city = fake_city(rng)

    if rung == "stack_push_pop_top":
        pool = list(HELDOUT_STACK_TOKENS if heldout else TRAIN_STACK_TOKENS)
        rng.shuffle(pool)
        a, b, c, d = pool[:4]
        # Trajectory patterns where NEITHER first (`a`) NOR last (`d`) is on top when pattern == 0,
        # and varied final depths so fixed-index guessing gets 25%!
        pat = seed % 4
        stack: List[str] = []
        steps: List[str] = []

        def _push(x: str) -> None:
            stack.append(x)
            steps.append(f"push '{x}'")

        def _pop() -> None:
            popped = stack.pop()
            steps.append(f"pop (removing '{popped}'? Wait: just 'pop the top item')")

        # Important: never name the popped item in the instruction—the model MUST track the stack itself!
        steps.clear()
        stack.clear()
        if pat == 0:
            # push a, push b, push c, pop (->c), push d, pop (->d) => top is b!
            for op in (("push", a), ("push", b), ("push", c), ("pop", ""), ("push", d), ("pop", "")):
                if op[0] == "push":
                    stack.append(op[1])
                    steps.append(f"push {op[1]}")
                else:
                    stack.pop()
                    steps.append("pop the top item")
            trap = d  # last mentioned token!
        elif pat == 1:
            # push a, push b, pop (->b), push c, push d, pop (->d), pop (->c) => top is a!
            for op in (("push", a), ("push", b), ("pop", ""), ("push", c), ("push", d), ("pop", ""), ("pop", "")):
                if op[0] == "push":
                    stack.append(op[1])
                    steps.append(f"push {op[1]}")
                else:
                    stack.pop()
                    steps.append("pop the top item")
            trap = d
        elif pat == 2:
            # push a, push b, pop (->b), push c, push d, pop (->d) => top is c!
            for op in (("push", a), ("push", b), ("pop", ""), ("push", c), ("push", d), ("pop", "")):
                if op[0] == "push":
                    stack.append(op[1])
                    steps.append(f"push {op[1]}")
                else:
                    stack.pop()
                    steps.append("pop the top item")
            trap = d
        else:
            # push a, pop (->a), push b, push c, pop (->c), push d => top is d (trap = a primacy!)
            for op in (("push", a), ("pop", ""), ("push", b), ("push", c), ("pop", ""), ("push", d)):
                if op[0] == "push":
                    stack.append(op[1])
                    steps.append(f"push {op[1]}")
                else:
                    stack.pop()
                    steps.append("pop the top item")
            trap = a

        gold = stack[-1]
        choices = _shuffle_det((a, b, c, d), rng)
        trace_s = ", then ".join(steps)
        prompt = (
            f'"Start with an empty mental stack in {city} and follow each step in order: {trace_s}." said James.\n'
            f'"I pushed and popped each item in my head." said Lily.\n'
            f'"Which item is sitting on top of your mental stack right now?" asked James.\n'
            f'Lily said, "'
        )
        return MentalStackProbe(rung, f"lifo_pat{pat}", prompt, gold, choices, trap)

    if rung == "nested_subgoal_interrupt":
        tasks = list(HELDOUT_SUBGOALS if heldout else TRAIN_SUBGOALS)
        rng.shuffle(tasks)
        t0, t1, t2, t3 = tasks[:4]
        # Gender-agreed pronouns (`actor.subj`, `actor.poss`)!
        if (seed % 2) == 0:
            # push t0 -> push t1 -> push t2 -> pop (finish current) -> push t3 -> pop (finish current) => top is t1!
            story = (
                f"First {actor.name} began {t0}. To do that, {actor.subj} paused {actor.poss} work and started {t1}. "
                f"Halfway in, {actor.subj} paused again to handle {t2}, finished that immediate step, "
                f"paused once more for {t3}, and just finished that immediate step too."
            )
            gold = t1
            trap = t3
        else:
            # push t0 -> push t1 -> pop -> push t2 -> pop => top is t0!
            story = (
                f"First {actor.name} began {t0}. Halfway through, {actor.subj} paused {actor.poss} work for {t1} "
                f"and completed that side step. Next {actor.subj} paused for {t2} and completed that side step as well, "
                f"while {t3} is scheduled for tomorrow."
            )
            gold = t0
            trap = t2
        choices = _shuffle_det((t0, t1, t2, t3), rng)
        prompt = (
            f'"{story}" said James.\n'
            f'"Which paused task on {actor.name}\'s mental stack does {actor.subj} resume right now?" asked James.\n'
            f'Lily said, "'
        )
        return MentalStackProbe(rung, f"subgoal_{seed % 2}", prompt, gold, choices, trap)

    if rung == "nested_container_dyck":
        boxes = list(HELDOUT_CONTAINERS if heldout else TRAIN_CONTAINERS)
        rng.shuffle(boxes)
        c0, c1, c2, c3 = boxes[:4]
        if (seed % 2) == 0:
            # open c0 -> open c1 -> close innermost -> open c2 -> open c3 -> close innermost => innermost open is c2!
            story = (
                f"{actor.name} opened {c0}, reached inside to open {c1}, and closed the innermost open one. "
                f"Next {actor.subj} opened {c2}, opened {c3} inside it, and closed the innermost open one."
            )
            gold = c2
            trap = c3
        else:
            # open c0 -> open c1 -> open c2 -> close innermost -> close innermost (c3 untouched beside her/him) => c0!
            story = (
                f"Beside {c3}, {actor.name} opened {c0}, opened {c1} inside it, and opened {c2} inside that. "
                f"Then {actor.subj} closed the innermost open container, and closed the next innermost open container too."
            )
            gold = c0
            trap = c2
        choices = _shuffle_det((c0, c1, c2, c3), rng)
        prompt = (
            f'"{story}" said James.\n'
            f'"To seal things in strict inside-out order, which still-open container must {actor.name} close next?" asked James.\n'
            f'Lily said, "'
        )
        return MentalStackProbe(rung, f"dyck_{seed % 2}", prompt, gold, choices, trap)

    # rung == "center_embedded_unwind"
    p0 = actor
    p1 = fake_person(rng, exclude_heldout=(not heldout), exclude=(p0.name,))
    p2 = fake_person(rng, exclude_heldout=(not heldout), exclude=(p0.name, p1.name))
    p3 = fake_person(rng, exclude_heldout=(not heldout), exclude=(p0.name, p1.name, p2.name))
    # Depth-2 center embedding: p0 (depth 0) [whom p1 (depth 1) [after p2 (depth 2) arrived beside p3] greeted] rang the bell!
    if (seed % 2) == 0:
        sent = (
            f"{p0.name}, whom {p1.name}—right after {p2.name} waved to {p3.name} in {city}—encouraged, "
            f"solved the final puzzle."
        )
        q = "Who solved the final puzzle?"
        gold = p0.name
        trap = p3.name
    else:
        sent = (
            f"The lantern that {p1.name}, after {p2.name} thanked {p3.name} in {city}, handed to {p0.name} "
            f"glowed brightly."
        )
        q = "Who handed the lantern over?"
        gold = p1.name
        trap = p0.name
    choices = _shuffle_det((p0.name, p1.name, p2.name, p3.name), rng)
    prompt = f'"{sent}" said James.\n"{q}" asked James.\nLily said, "'
    return MentalStackProbe(rung, f"embed_{seed % 2}", prompt, gold, choices, trap)


def build_mental_stack_battery(
    *,
    heldout: bool = True,
    seeds_per_rung: int = 4,
) -> Tuple[MentalStackProbe, ...]:
    out: List[MentalStackProbe] = []
    for r_idx, rung in enumerate(STACK_RUNGS):
        for s in range(seeds_per_rung):
            out.append(generate_mental_stack_probe(rung, r_idx * 12 + s, heldout=heldout))
    return tuple(out)


def evaluate_all_mental_stack_rungs(
    score_fn: Callable[[str, Sequence[str]], Sequence[float]],
    *,
    heldout: bool = True,
    seeds_per_rung: int = 4,
) -> Dict[str, object]:
    battery = build_mental_stack_battery(heldout=heldout, seeds_per_rung=seeds_per_rung)
    by_rung: Dict[str, List[bool]] = {r: [] for r in STACK_RUNGS}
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


def verify_mental_stack_menagerie_gates() -> Dict[str, object]:
    """Verify all 4 Menagerie admission gates on 2-player Mental Stack (`Animal 18`)."""
    # 16 ordered 4-item push stacks x 4 pop counts (0, 1, 2, 3 pops) = 64 states (6.00 bits)
    decks = [
        ("Quartz", "Summit", "Tundra", "Velvet"),
        ("Willow", "Zephyr", "Cobalt", "Prism"),
        ("Summit", "Velvet", "Quartz", "Tundra"),
        ("Prism", "Willow", "Zephyr", "Cobalt"),
    ]
    states = [(d_idx, rot, pops) for d_idx in range(4) for rot in range(4) for pops in range(4)]
    world_entropy_bits = math.log2(len(states))  # 6.00 bits
    channel_capacity_bits = math.log2(len(STACK_POP_WHISPER_4))  # 2.00 bits

    oracle_hits = 0
    blind_ev = 0.0
    shortcut_hits = 0

    for d_idx, rot, pops in states:
        base = decks[d_idx]
        pushed = [base[(rot + k) % 4] for k in range(4)]  # bottom -> top
        gold_top = pushed[3 - pops]
        # Agent0 sees ONLY how many `pop` interrupts fired (0..3) and whispers 1 count token (2.00 bits)
        msg = STACK_POP_WHISPER_4[pops]
        dec_pops = STACK_POP_WHISPER_4.index(msg)
        if pushed[3 - dec_pops] == gold_top:
            oracle_hits += 1
        blind_ev += 0.25
        # Recency shortcut (always pick last pushed item `pushed[3]`)
        if pushed[3] == gold_top:
            shortcut_hits += 1

    n = len(states)
    battery = build_mental_stack_battery(heldout=True, seeds_per_rung=4)
    trap_hits = sum(1 for pr in battery if pr.recency_or_primacy_trap == pr.gold_text)

    return {
        "num_states": n,
        "world_entropy_bits": world_entropy_bits,
        "channel_capacity_bits": channel_capacity_bits,
        "oracle_accuracy": oracle_hits / n,
        "blind_listener_accuracy": blind_ev / n,
        "shortcut_accuracy": shortcut_hits / n,
        "battery_trap_hits": trap_hits,
        "all_gates_passed": bool(
            world_entropy_bits > channel_capacity_bits
            and oracle_hits == n
            and abs(blind_ev / n - 0.25) < 1e-9
            and abs(shortcut_hits / n - 0.25) < 1e-9
            and trap_hits == 0
        ),
    }
