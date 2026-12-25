"""Multi-Turn Conversational Memory Benchmark (`k = 2..16` Intervening Turns & Reinforcement Curve).

Tests whether `Bigger-Lily` (`L = 2048`) retains and retrieves specific facts she was told **several
turns earlier** (or reinforced 1x vs. 2x–3x earlier in the dialogue), across both:
  1. **Controlled Lag & Reinforcement Curve (`evaluate_multiturn_memory_curve`)**:
     - Introduces `Faker` facts on Turn 1–2 (`visitor.name`, `origin_city`, `carried_item`, `codeword`),
       optionally reinforced `mentions in {1, 2, 3}` times across early turns,
     - Inserts `lag_turns in {2, 4, 8, 12, 16}` naturalistic intervening conversational turns on
       unrelated topics (games, science, weather, stories, music) containing distractor proper nouns
       and items so recency shortcuts score `0.0%`,
     - Queries the early fact (`25.0%` 4-choice floor across same-dialogue distractors).
  2. **Live Generative Multi-Turn Session (`run_live_multiturn_memory_conversation`)**:
     - Conducts an actual back-and-forth dialogue where `Bigger-Lily` generates her own live replies
       via `BpeSelKVCacheDecoder` on every turn (`Turn 1 .. Turn K`), and then answers open-ended
       recall questions about what the user told her on Turn 1–2!
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable, Dict, List, Sequence, Tuple

from emergent_inference.faker_entities import fake_city, fake_country, fake_person

HELDOUT_CARRIED_ITEMS: Tuple[str, ...] = (
    "brass sextant",
    "velvet sketchbook",
    "cedar musicbox",
    "amber prism",
    "silver pocketwatch",
    "linen scroll",
    "copper spyglass",
    "walnut chessboard",
)

HELDOUT_CODEWORDS: Tuple[str, ...] = (
    "Starling",
    "Glacier",
    "Marigold",
    "Obsidian",
    "Solstice",
    "Cypress",
    "Halcyon",
    "Bramble",
)

INTERVENING_DISTRACTOR_EXCHANGES: Tuple[Tuple[str, str], ...] = (
    ("Do you prefer rainy mornings or sunny afternoons?", "Sunny afternoons are lovely for walking outside, though rain sounds cozy on the roof."),
    ("If ice warms up in a sunny bowl, what does it turn into?", "Solid ice melts into cool liquid water when it warms above freezing."),
    ("Let's count by twos together: two, four, six—what comes next?", "Eight comes right after six when we count by twos!"),
    ("What game do you enjoy playing with friends in the garden?", "Hide and seek behind the oak trees is always fun to play together."),
    ("Why do shadows point east when the evening sun shines from the west?", "Shadows always point away from the light source, so a western sun casts an eastern shadow."),
    ("What is the opposite of the word ancient?", "The opposite of ancient is modern."),
    ("Which came earlier in human history: campfires or space rockets?", "Taming campfires came thousands of years earlier than launching space rockets."),
    ("If a puppy chased a squirrel up a birch tree, who did the chasing?", "The puppy did the chasing up toward the birch tree."),
    ("How many sides does a triangle have?", "A triangle has three straight sides and three corners."),
    ("Does a heavy granite stone float or sink in a bucket of water?", "A heavy granite stone sinks to the bottom because stone is denser than water."),
    ("What sound does wind make through tall pine branches?", "It makes a soft whooshing whisper through the pine needles."),
    ("If we share twelve berries equally among three bowls, how many go in each bowl?", "Four berries go into each bowl because twelve divided by three is four."),
    ("Why do leaves need sunlight during the summer?", "Leaves use sunlight to make food so the plant can grow."),
    ("What tool uses a magnetic needle to point north?", "A compass uses a magnetic needle to point north."),
    ("If someone yawns over a storybook at bedtime, how are they feeling?", "They are feeling sleepy and ready to rest their eyes."),
    ("Can magnets pick up a wooden spoon or an iron nail?", "Magnets pick up the iron nail, not the wooden spoon."),
)


@dataclass(frozen=True)
class MultiTurnMemoryProbe:
    fact_kind: str
    lag_turns: int
    mentions: int
    prompt_tokens_approx: int
    prompt_text: str
    gold_text: str
    choices: Tuple[str, ...]
    recent_distractor_trap: str


def _format_dialogue_history(turns: Sequence[Tuple[str, str]], speaker_name: str = "James") -> str:
    """Format `(user_utterance, lily_reply)` pairs matching `chat_big_kid.py` native-BPE convention."""
    lines: List[str] = []
    for idx, (u_txt, l_txt) in enumerate(turns):
        v = "asked" if u_txt.strip().endswith("?") else "said"
        lines.append(f'"{u_txt}" {v} {speaker_name}.')
        if idx == 0:
            lines.append(f'"{l_txt}" said Lily.')
        else:
            lines.append(f'Lily said, "{l_txt}"')
    return "\n".join(lines)


def generate_multiturn_memory_probe(
    seed: int,
    *,
    lag_turns: int = 6,
    mentions: int = 1,
    fact_kind: str = "city",
) -> MultiTurnMemoryProbe:
    """Build one multi-turn recall probe querying a fact told `lag_turns` earlier (`mentions` = 1, 2, or 3)."""
    rng = random.Random(f"multiturn_mem:{fact_kind}:lag={lag_turns}:m={mentions}:{int(seed)}")
    visitor = fake_person(rng, exclude_heldout=False)
    decoy_p1 = fake_person(rng, exclude_heldout=False, exclude=(visitor.name,))
    decoy_p2 = fake_person(rng, exclude_heldout=False, exclude=(visitor.name, decoy_p1.name))
    decoy_p3 = fake_person(rng, exclude_heldout=False, exclude=(visitor.name, decoy_p1.name, decoy_p2.name))

    cities = []
    for _ in range(4):
        cities.append(fake_city(rng, exclude=cities))
    true_city, trap_city, d_city2, d_city3 = cities

    items = list(HELDOUT_CARRIED_ITEMS)
    rng.shuffle(items)
    true_item, trap_item, d_item2, d_item3 = items[:4]

    codes = list(HELDOUT_CODEWORDS)
    rng.shuffle(codes)
    true_code, trap_code, d_code2, d_code3 = codes[:4]
    country = fake_country(rng)

    turns: List[Tuple[str, str]] = [
        (
            f"Hello Lily! My cousin {visitor.name} traveled here from {true_city} carrying a {true_item}, and our secret word is {true_code}.",
            f"Hi James! Welcome to {visitor.name} from {true_city}—a {true_item} and the secret word {true_code} are easy to remember!",
        )
    ]

    pool = list(INTERVENING_DISTRACTOR_EXCHANGES)
    rng.shuffle(pool)
    n_inter = max(2, int(lag_turns))
    reinforce_slots = set()
    if mentions >= 2 and n_inter >= 3:
        reinforce_slots.add(1)
    if mentions >= 3 and n_inter >= 5:
        reinforce_slots.add(n_inter // 2)

    for step_i in range(n_inter):
        if step_i == n_inter - 1:
            # Plant a recent distractor mention on the turn right before the recall query!
            turns.append(
                (
                    f"By the way, {decoy_p1.name} mailed a postcard about {trap_city} in {country}, mentioning a {trap_item} and the word {trap_code}.",
                    f"That sounds like an interesting postcard from {decoy_p1.name}!",
                )
            )
        elif step_i in reinforce_slots:
            turns.append(
                (
                    f"Just checking you still remember my cousin {visitor.name} from {true_city} with the {true_item} and word {true_code}!",
                    f"Of course—{visitor.name} came from {true_city} with the {true_item}, and the secret word is {true_code}.",
                )
            )
        else:
            q_d, a_d = pool[step_i % len(pool)]
            turns.append((q_d, a_d))

    if fact_kind == "city":
        q_final = f"Thinking back to the start of our chat, which city did my cousin {visitor.name} travel from?"
        gold, trap = true_city, trap_city
        cands = [true_city, trap_city, d_city2, d_city3]
    elif fact_kind == "item":
        q_final = f"What item did I tell you earlier that {visitor.name} carried here?"
        gold, trap = f"a {true_item}", f"a {trap_item}"
        cands = [f"a {true_item}", f"a {trap_item}", f"a {d_item2}", f"a {d_item3}"]
    elif fact_kind == "codeword":
        q_final = "What secret word did we agree on back at the beginning of our conversation?"
        gold, trap = true_code, trap_code
        cands = [true_code, trap_code, d_code2, d_code3]
    else:
        q_final = f"What is the name of my cousin who traveled from {true_city} with the {true_item}?"
        gold, trap = visitor.name, decoy_p1.name
        cands = [visitor.name, decoy_p1.name, decoy_p2.name, decoy_p3.name]

    rng.shuffle(cands)
    hist_txt = _format_dialogue_history(turns, speaker_name="James")
    prompt = f'{hist_txt}\n"{q_final}" asked James.\nLily said, "'
    return MultiTurnMemoryProbe(
        fact_kind=fact_kind,
        lag_turns=n_inter,
        mentions=mentions,
        prompt_tokens_approx=max(1, len(prompt) // 4),
        prompt_text=prompt,
        gold_text=gold,
        choices=tuple(cands),
        recent_distractor_trap=trap,
    )


def evaluate_multiturn_memory_curve(
    score_fn: Callable[[str, Sequence[str]], Sequence[float]],
    *,
    lags: Sequence[int] = (2, 4, 8, 12),
    mentions_list: Sequence[int] = (1, 2),
    seeds_per_cell: int = 4,
) -> Dict[str, object]:
    """Measure multi-turn recall accuracy as a function of turn lag (`2..12+`) and repetition count (`1x` vs `2x`)."""
    fact_kinds = ("city", "item", "codeword", "name")
    by_lag: Dict[int, List[bool]] = {int(lg): [] for lg in lags}
    by_mentions: Dict[int, List[bool]] = {int(m): [] for m in mentions_list}
    cells: Dict[str, float] = {}
    all_ok: List[bool] = []

    for m in mentions_list:
        for lg in lags:
            cell_hits: List[bool] = []
            for s in range(seeds_per_cell):
                fk = fact_kinds[s % len(fact_kinds)]
                pr = generate_multiturn_memory_probe(
                    s * 31 + lg * 7 + m * 101, lag_turns=int(lg), mentions=int(m), fact_kind=fk
                )
                scores = list(score_fn(pr.prompt_text, pr.choices))
                best_idx = int(max(range(len(scores)), key=scores.__getitem__))
                ok = pr.choices[best_idx] == pr.gold_text
                cell_hits.append(ok)
                by_lag[int(lg)].append(ok)
                by_mentions[int(m)].append(ok)
                all_ok.append(ok)
            cells[f"mentions={m}_lag={lg}"] = round(sum(cell_hits) / max(1, len(cell_hits)), 4)

    return {
        "overall_accuracy": sum(all_ok) / max(1, len(all_ok)),
        "total_probes": len(all_ok),
        "chance_floor": 0.25,
        "by_lag_turns": {
            lg: round(sum(v) / max(1, len(v)), 4) for lg, v in by_lag.items()
        },
        "by_mentions": {
            m: round(sum(v) / max(1, len(v)), 4) for m, v in by_mentions.items()
        },
        "grid": cells,
    }
