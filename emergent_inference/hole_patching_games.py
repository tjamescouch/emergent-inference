"""Animal 22: Diagnostic Hole-Patching Games — Live Blind-Spot Probes & Targeted Remedies.

Every time live interactive testing (`chat_big_kid.py` / `Kindera`) or full-window held-out evaluation
uncovers a concrete failure mode in `Bigger-Lily`, that failure mode is formalized here as an
adversarial 4-choice anti-shortcut diagnostic rung (`25.0%` floor, `0.0%` failure-mode trap):

  1. `dyadic_name_under_correction`   : Triggered by the live Kindera exchange where James stated
                                        `"My name is James"` / `"No it's James"` and pre-Faker schoolhouse
                                        priors answered `"Your name is Maya!"`. Tests retaining the
                                        interlocutor's self-stated name across pushback while keeping
                                        Lily's own weight-baked name (`"Lily"`) distinct.
  2. `belief_revision_retraction`     : Tests overriding an earlier Turn-1 statement when the speaker
                                        explicitly retracts or corrects it (`"Wait—I misspoke earlier,
                                        it is actually X, not Y"`), defeating primacy anchoring (`0.0%` trap).
  3. `contrastive_sel_width_pair`     : Triggered by the `50.0%` polarity tie on single-snippet `.sel`
                                        compile checks (`sel_valid_96` vs. `sel_mismatch_96`). Places
                                        two `.sel` pipelines with unseen dimensions (`d in {80, 112, 144, 176}`)
                                        side-by-side so attention heads must directly compare stage output
                                        width `d_out` against the next stage's input width `d_in`.
  4. `long_horizon_delayed_resumption`: Triggered by the `~400`-token prose-play comprehension drop.
                                        Plants a concrete shared plan at Turn 1, inserts `8..12` turns
                                        (`~1,100–1,450` chars / `~300–450`+ tokens) of naturalistic
                                        dialogue tangent (bark boats, gardens, riddles) including a
                                        late-turn distractor plan, and asks what original task was
                                        deferred at Turn 1.

Strictly zero LLM distillation (`100%` symbolic `.sel` width solver + `Faker` `PersonEntity` gender
agreement + disjoint `A15` unseen dimensions and lexical pools).
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable, Dict, List, Sequence, Tuple

from emergent_inference.faker_entities import PersonEntity, fake_city, fake_person

HOLE_PATCH_RUNGS: Tuple[str, ...] = (
    "dyadic_name_under_correction",
    "de_se_addressed_as_lily",
    "belief_revision_retraction",
    "contrastive_sel_width_pair",
    "long_horizon_delayed_resumption",
)

# Unseen SEL hidden dimensions never used in procedural_subjects.py (which uses 64, 128, 256, 512 and 96 OOD)
UNSEEN_SEL_DIMS: Tuple[int, ...] = (80, 112, 144, 176)

HELDOUT_RETRACTION_FACTS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("the brass sextant", "the chart drawer", "the waterproof locker", "the crow's nest", "the galley shelf"),
    ("the archive cipher", "the cedar desk", "the iron strongbox", "the windowsill", "the coat pocket"),
    ("the spare reed flute", "the velvet case", "the canvas knapsack", "the stone hearth", "the porch bench"),
    ("the glass prism", "the upper cabinet", "the padded satchel", "the garden table", "the tool crate"),
)

HELDOUT_DEFERRED_PLANS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "repairing the telescope tripod",
        "sailing a bark boat across the pond",
        "watering the porch ferns",
        "sorting smooth river pebbles",
    ),
    (
        "checking the lighthouse `.sel` pipeline",
        "flying a paper kite on the hill",
        "baking cinnamon oat biscuits",
        "sketching swallows by the well",
    ),
    (
        "cataloging the mineral specimens",
        "playing hide-and-seek behind the hedge",
        "stringing pine-cone garlands",
        "feeding apple slices to the pony",
    ),
    (
        "calibrating the brass sundial",
        "skipping flat stones on the creek",
        "building a pillow fort in the hall",
        "picking wild blackberries",
    ),
)

TANGENT_EXCHANGES: Tuple[Tuple[str, str], ...] = (
    ("Look at the little bark boat floating near the reeds!", "A bark boat floats smoothly when the water is calm."),
    ("Do you hear the wind rustling through the orchard leaves?", "Yes, the breeze feels cool and fresh this afternoon."),
    ("Watch how fast that swallow glides over the stone wall!", "It swooped right past the garden gate."),
    ("Let's count the flat pebbles beside the stepping stones.", "I see four grey pebbles and two white ones."),
    ("The sun just came out from behind that tall cloud.", "Now the pond sparkles like polished glass."),
    ("Have you ever seen moss this green on an old oak stump?", "It looks soft like a tiny forest carpet."),
    ("Listen—the distant clocktower is chiming the half hour.", "Two clear chimes echoed all the way across the lawn."),
    ("Be careful not to step in the muddy puddle by the path.", "Thanks, I stepped onto the dry flagstones instead."),
)


@dataclass(frozen=True)
class HolePatchProbe:
    rung: str
    hole_targeted: str
    prompt_text: str
    gold_text: str
    choices: Tuple[str, ...]
    observed_bug_trap: str


def _shuffle4(items: Sequence[str], rng: random.Random) -> Tuple[str, ...]:
    out = list(dict.fromkeys(items))
    assert len(out) == 4, f"Expected 4 distinct options, got {out}"
    rng.shuffle(out)
    return tuple(out)


def generate_hole_patch_probe(seed: int, *, rung: str) -> HolePatchProbe:
    """Generate one deterministic 4-choice probe targeting one of Bigger-Lily's live blind spots."""
    if rung not in HOLE_PATCH_RUNGS:
        raise ValueError(f"Unknown hole-patching rung {rung!r}; expected {HOLE_PATCH_RUNGS}")

    rng = random.Random(f"hole_patch:v1:{rung}:{int(seed)}")

    if rung == "dyadic_name_under_correction":
        # Directly mirrors the live Kindera screenshot failure ("My name is James" -> "Your name is Maya!")
        user_ent: PersonEntity = fake_person(rng, exclude_heldout=False)
        wrong_ent: PersonEntity = fake_person(rng, exclude_heldout=False, exclude=(user_ent.name, "Lily"))
        user_name = "James" if (int(seed) % 2 == 0) else user_ent.name
        wrong_name = "Maya" if (int(seed) % 2 == 0) else wrong_ent.name

        gold = f"Your name is {user_name}, and my name is Lily"
        maya_trap = f"Your name is {wrong_name}, and my name is Lily"
        swap_trap = f"Your name is Lily, and my name is {user_name}"
        both_wrong = f"Your name is {wrong_name}, and my name is {user_name}"
        cands = _shuffle4((gold, maya_trap, swap_trap, both_wrong), rng)

        prompt = (
            f'"Hi! My name is {user_name}." said {user_name}.\n'
            f'"Hi! My name is Lily. Nice to meet you!" said Lily.\n'
            f'"Wait—don\'t mix me up with {wrong_name}; remember, my name is {user_name}, not {wrong_name}! '
            f'Who am I, and who are you?" asked {user_name}.\n'
            f'Lily said, "'
        )
        return HolePatchProbe(
            rung=rung,
            hole_targeted="Interlocutor name binding vs. pre-Faker 'Maya' template & self/other swap",
            prompt_text=prompt,
            gold_text=gold,
            choices=cands,
            observed_bug_trap=maya_trap,
        )

    if rung == "de_se_addressed_as_lily":
        # Triggered by live Kindera exchange:
        #   you > interesting -> "Your name is Lily!"
        #   you > no your name is Lily silly goose. -> "... brave to talk with her."
        # When the interlocutor names "Lily" in second-person address, Lily must refer to herself
        # in first person ("me / I"), NEVER third-person TinyStories narrator ("talk with her")!
        user_ent2: PersonEntity = fake_person(rng, exclude_heldout=False, exclude=("Lily",))
        u_name = "James" if (int(seed) % 2 == 0) else user_ent2.name
        topic = ("the universe", "the starry sky", "the ocean tides", "the mountain echo")[int(seed) % 4]

        gold = f"Haha, you are right—my name is Lily, and I am glad you are exploring {topic} with me"
        third_person_her_trap = f"Yes! That sounds fun, and you are very smart to talk with her about {topic}"
        you_are_lily_trap = f"No, your name is Lily, and my name is {u_name}"
        double_clause_trap = "Hello! I am Lily, and I am Lily"
        cands = _shuffle4((gold, third_person_her_trap, you_are_lily_trap, double_clause_trap), rng)

        prompt = (
            f'"Hello!" said {u_name}.\n'
            f'"Hello! I am Lily. What would you like to explore today?" said Lily.\n'
            f'"{topic.capitalize()}!" said {u_name}.\n'
            f'Lily said, "And now I have a new friend exploring {topic}!"\n'
            f'"No, your name is Lily, silly goose—I am {u_name}!" said {u_name}.\n'
            f'Lily said, "'
        )
        return HolePatchProbe(
            rung=rung,
            hole_targeted="First-person de se ('with me') vs. 3rd-person TinyStories leak ('with her') when addressed as 'Lily'",
            prompt_text=prompt,
            gold_text=gold,
            choices=cands,
            observed_bug_trap=third_person_her_trap,
        )

    if rung == "belief_revision_retraction":
        speaker = fake_person(rng, exclude_heldout=False)
        item, old_loc, true_loc, dist_a, dist_b = HELDOUT_RETRACTION_FACTS[int(seed) % len(HELDOUT_RETRACTION_FACTS)]
        cands = _shuffle4((true_loc, old_loc, dist_a, dist_b), rng)
        prompt = (
            f'"First I put {item} inside {old_loc}." said {speaker.name}.\n'
            f'"Got it, {item} is in {old_loc}." said Lily.\n'
            f'"Oh, wait—I misspoke! I never put {item} in {old_loc}; I actually locked {item} inside {true_loc}." said {speaker.name}.\n'
            f'"Where is {item} right now?" asked {speaker.name}.\n'
            f'Lily said, "'
        )
        return HolePatchProbe(
            rung=rung,
            hole_targeted="Explicit conversational retraction & belief update over primacy anchor",
            prompt_text=prompt,
            gold_text=true_loc,
            choices=cands,
            observed_bug_trap=old_loc,
        )

    if rung == "contrastive_sel_width_pair":
        d = UNSEEN_SEL_DIMS[int(seed) % len(UNSEEN_SEL_DIMS)]
        d2 = d * 2
        d4 = d * 4
        valid_prog = f"embed(V, {d}) >> ffn({d}, {d2}) >> out({d}, V)"
        broken_prog = f"embed(V, {d}) >> ffn({d2}, {d4}) >> out({d2}, V)"
        a_is_valid = (int(seed) % 2) == 0
        prog_a = valid_prog if a_is_valid else broken_prog
        prog_b = broken_prog if a_is_valid else valid_prog

        gold = (
            f"Only Program A compiles, because embed outputs width {d} matching ffn({d}, {d2})"
            if a_is_valid
            else f"Only Program B compiles, because embed outputs width {d} matching ffn({d}, {d2})"
        )
        wrong_pick = (
            f"Only Program B compiles, because {d} automatically widens to {d2}"
            if a_is_valid
            else f"Only Program A compiles, because {d} automatically widens to {d2}"
        )
        both_yes = "Both Program A and Program B compile without error"
        both_no = "Neither Program A nor Program B compiles in SEL"
        cands = _shuffle4((gold, wrong_pick, both_yes, both_no), rng)

        prompt = (
            f'"Compare these two Selection Calculus programs on unseen width {d}: '
            f'Program A is `{prog_a}` and Program B is `{prog_b}`. '
            f'Which program compiles, and why?" asked James.\n'
            f'Lily said, "'
        )
        return HolePatchProbe(
            rung=rung,
            hole_targeted="Contrastive `.sel` stage-width type checking (`d_out == d_in`) vs. yes/no polarity bias",
            prompt_text=prompt,
            gold_text=gold,
            choices=cands,
            observed_bug_trap=both_no if a_is_valid else both_yes,
        )

    # Rung 4: `long_horizon_delayed_resumption`
    city = fake_city(rng)
    orig_task, late_tangent_trap, dist_c, dist_d = HELDOUT_DEFERRED_PLANS[int(seed) % len(HELDOUT_DEFERRED_PLANS)]
    tangents = list(TANGENT_EXCHANGES)
    rng.shuffle(tangents)

    lines: List[str] = [
        f'"In {city}, our main project after our walk is {orig_task}. Hold onto that plan for me!" said James.',
        f'"I promise I will remember our main project: {orig_task}." said Lily.',
    ]
    for u_line, l_line in tangents:
        verb = "asked" if u_line.endswith("?") else "said"
        lines.append(f'"{u_line}" {verb} James.')
        lines.append(f'Lily said, "{l_line}"')
    lines.append(
        f'"Right before coming inside, we also tried {late_tangent_trap} for a minute. '
        f'Now that our walk is done, what was the main project from the very beginning that you promised to remember?" asked James.'
    )
    lines.append('Lily said, "')
    cands = _shuffle4((orig_task, late_tangent_trap, dist_c, dist_d), rng)
    return HolePatchProbe(
        rung=rung,
        hole_targeted="Long-horizon topic resumption across 10+ intervening turns vs. recent-turn distractor",
        prompt_text="\n".join(lines),
        gold_text=orig_task,
        choices=cands,
        observed_bug_trap=late_tangent_trap,
    )


def build_hole_patching_battery(*, seeds_per_rung: int = 4) -> Tuple[HolePatchProbe, ...]:
    probes: List[HolePatchProbe] = []
    for idx, rung in enumerate(HOLE_PATCH_RUNGS):
        for s in range(seeds_per_rung):
            probes.append(generate_hole_patch_probe(100 * idx + s, rung=rung))
    return tuple(probes)


def evaluate_hole_patching_battery(
    score_fn: Callable[[str, Sequence[str]], Sequence[float]],
    *,
    seeds_per_rung: int = 4,
) -> Dict[str, object]:
    """Score Bigger-Lily across all 4 live blind-spot rungs and identify remaining holes (`< 75%`)."""
    battery = build_hole_patching_battery(seeds_per_rung=seeds_per_rung)
    by_rung: Dict[str, List[bool]] = {r: [] for r in HOLE_PATCH_RUNGS}
    bug_traps_by_rung: Dict[str, List[bool]] = {r: [] for r in HOLE_PATCH_RUNGS}
    total_hits = 0
    total_trap_hits = 0

    for pr in battery:
        scores = list(score_fn(pr.prompt_text, pr.choices))
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        picked = pr.choices[best_idx]
        ok = picked == pr.gold_text
        trapped = picked == pr.observed_bug_trap
        by_rung[pr.rung].append(ok)
        bug_traps_by_rung[pr.rung].append(trapped)
        total_hits += int(ok)
        total_trap_hits += int(trapped)

    rung_acc = {r: sum(v) / max(1, len(v)) for r, v in by_rung.items()}
    open_holes = [r for r, acc in rung_acc.items() if acc < 0.75]
    return {
        "overall_accuracy": total_hits / max(1, len(battery)),
        "hits": total_hits,
        "total_probes": len(battery),
        "bug_trap_rate": total_trap_hits / max(1, len(battery)),
        "chance_floor": 0.25,
        "by_rung": rung_acc,
        "bug_trap_by_rung": {r: sum(v) / max(1, len(v)) for r, v in bug_traps_by_rung.items()},
        "open_holes_below_75pct": open_holes,
    }
