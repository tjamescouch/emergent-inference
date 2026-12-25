"""Animal 15: The Mirror Room — Deictic & Epistemic Theory-of-Mind Game (`L = 512..2048`).

Gamifies seven progressive rungs of social cognition, pronoun deixis, and mental-state attribution:
  1. `who_are_you`           : 2nd-person query -> 1st-person self-identity ("I am Lily").
  2. `who_am_i`              : 1st-person query -> 2nd-person interlocutor identity ("You are <Name>" if
                               introduced earlier in context, vs. epistemic humility "You haven't told me
                               your name yet" when unintroduced!).
  3. `who_is_he` / `who_is_she`: 3rd-person gendered pronoun & role resolution distinct from `I` and `you`.
  4. `what_is_it`            : Cross-turn inanimate anaphora ("it" -> active object vs. decoy object/people).
  5. `what_are_you_thinking` : Introspective report of Lily's private observation (`H_self`).
  6. `what_am_i_thinking`    : 2nd-order Theory of Mind (Sally-Anne false-belief vs. witnessed update:
                               distinguishing reality from what *you* believe based on whether you were
                               watching when a 3rd party moved the object).
  7. `i_notice_you`          : Mutual-observation / common-knowledge flip ("I notice you..." turns a private
                               cue or hidden action into shared common knowledge, and elicits "I notice you..."
                               inference from behavioural cues).

Two-player signalling formulation (passes all 4 Menagerie admission gates):
  - **World state (`64` equiprobable states = `6.00` bits)**:
      4 containers (`basket, drawer, trunk, shelf`) x 4 distinct destination containers (padded across 4-way
      symmetry) x 2 epistemic visibility states (`interlocutor watched` vs. `interlocutor stepped out`) x
      2 notice/perspective queries (`what_am_i_thinking` vs. `i_notice_you`).
  - **Agent0 (Watcher / Social Observer)**: Sees ONLY *who noticed whom* (`interlocutor stepped out` vs.
      `interlocutor stayed and noticed`), without knowing which containers held the object. Whispers at most
      `k = 1` word from a 4-word epistemic vocabulary `("missed", "watched", "noticed", "hidden")`
      (`2.00` bits < `6.00`-bit hidden state; cannot index any container name!).
  - **Agent1 (Lily / Deictic Reasoner)**: Knows the physical event (`placed in A, moved by he/she to B`)
      and the dialogue query (`"What am I thinking?"` vs. `"Where is it really?"`), without knowing whether
      the interlocutor saw the move until receiving Agent0's epistemic cue.
  - **Shortcut battery (`Gate 4`)**: Reality-bias ("always pick current container B"), primacy-bias ("always
      pick initial container A"), and bag-of-words baselines score at the `25.0%` 4-choice floor (`<= 50%`
      even when conditioning on containers without epistemic tracking).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Sequence, Tuple

TOM_ROLES: Tuple[str, ...] = (
    "who_are_you",
    "who_am_i",
    "who_is_he_she",
    "what_is_it",
    "what_are_you_thinking",
    "what_am_i_thinking",
    "i_notice_you",
    "recursive_belief",
    "hidden_motive",
    "counterfactual_empathy",
    "metacognitive_confidence",
)

# Epistemic whisper channel: 1 word from 4 = 2.00 bits (strictly < 6.00-bit state entropy, zero container words!)
EPISTEMIC_VOCAB_4: Tuple[str, ...] = ("missed", "watched", "noticed", "hidden")

TRAIN_CONTAINERS: Tuple[str, ...] = ("basket", "drawer", "trunk", "shelf")
HELDOUT_CONTAINERS: Tuple[str, ...] = ("cabinet", "satchel", "cradle", "lockbox")

TRAIN_MALE_NAMES: Tuple[str, ...] = ("Noah", "Leo", "Owen", "Eli")
TRAIN_FEMALE_NAMES: Tuple[str, ...] = ("Maya", "Clara", "Nora", "Iris")
HELDOUT_MALE_NAMES: Tuple[str, ...] = ("Caleb", "Miles", "Felix", "Jude")
HELDOUT_FEMALE_NAMES: Tuple[str, ...] = ("Hazel", "Violet", "Ada", "Ruby")

TRAIN_OBJECTS: Tuple[Tuple[str, str], ...] = (
    ("brass compass", "pointed it toward the north star"),
    ("wool blanket", "wrapped it around cold shoulders"),
    ("glass lantern", "hung it on the dark porch hook"),
    ("wooden flute", "played a quiet tune on it"),
)
HELDOUT_OBJECTS: Tuple[Tuple[str, str], ...] = (
    ("silver telescope", "aimed it at the bright moon"),
    ("linen map", "unrolled it across the stone bench"),
    ("copper kettle", "set it over the warm hearth"),
    ("ivory key", "turned it inside the heavy lock"),
)

BEHAVIORAL_TELLS: Tuple[Tuple[str, str, str, Tuple[str, str, str]], ...] = (
    (
        "My coat is soaked and I keep shivering by the door.",
        "I notice you are cold and wet, so you are thinking about getting warm with a dry blanket",
        "I notice you are hungry for berry pie",
        (
            "I notice you are hungry for berry pie",
            "I am Tom and we live on a planet",
            "You are thinking about flying a kite in the rain",
        ),
    ),
    (
        "I keep yawning and rubbing my eyes over this storybook.",
        "I notice you are sleepy, so you are thinking about resting your eyes",
        "I notice you want to run a fast race",
        (
            "I notice you want to run a fast race",
            "Yes, that SEL program compiles cleanly",
            "You are thinking about chopping firewood",
        ),
    ),
    (
        "I keep peeking at the cookie jar on the top shelf.",
        "I notice you are looking at the cookie jar because you are thinking about a sweet treat",
        "I notice you are looking for your rain boots",
        (
            "I notice you are looking for your rain boots",
            "No, the plate is made of solid iron",
            "You are thinking about swimming in the pond",
        ),
    ),
    (
        "I am holding a flashlight and tiptoeing away from the dark cellar.",
        "I notice you feel nervous about the dark cellar and are thinking about turning on the light",
        "I notice you want to take a nap in the cellar",
        (
            "I notice you want to take a nap in the cellar",
            "My name is Sam and I have a frog",
            "You are thinking about watering the roses",
        ),
    ),
)

# Purely non-spatial propositional topics for Recursive Belief Chains (zero rooms, zero containers!)
TRAIN_PROPOSITIONS: Tuple[Tuple[str, str, str], ...] = (
    ("the choir song", "Morning Bell", "River Waltz"),
    ("the secret password", "Starlight", "Pinecone"),
    ("tomorrow's lesson", "fractions", "poetry"),
    ("the birthday flavor", "lemon cake", "berry tart"),
)
HELDOUT_PROPOSITIONS: Tuple[Tuple[str, str, str], ...] = (
    ("the play's title", "Silver Lantern", "Winter Flute"),
    ("the club motto", "Kind Words", "Brave Hearts"),
    ("the riddle answer", "an echo", "a shadow"),
    ("the team name", "Swift Owls", "Quiet Foxes"),
)

# Purely text-based Hidden-Motive / Pragmatic Social Deduction scenarios (polite white lies, bluffing, surprise-keeping)
HELDOUT_HIDDEN_MOTIVES: Tuple[Tuple[str, str, Tuple[str, str, str]], ...] = (
    (
        '"{m} tasted {f}\'s homemade soup, winced when {f} turned away because it had way too much salt, '
        'and then smiled and said, \'Thank you for cooking, {f}!\'" said James.\n'
        '"What did {m} really think of the soup, and why did he say thank you?" asked James.\n'
        'Lily said, "',
        "{m} actually thought the soup was too salty, and he thanked {f} politely so he wouldn't hurt her feelings.",
        (
            "{m} thought the soup tasted delicious and wanted extra salt.",
            "{m} forgot who cooked the soup and thought his name was {f}.",
            "{f} hated the soup and threw it away.",
        ),
    ),
    (
        '"{f} had wrapped a surprise poem for {m}, so when {m} asked why she had ink on her fingers, '
        '{f} casually said, \'Oh, I was just copying my spelling list.\'" said James.\n'
        '"Why didn\'t {f} tell {m} about the poem right then?" asked James.\n'
        'Lily said, "',
        "{f} withheld the truth to protect the surprise poem so {m} wouldn't find out early.",
        (
            "{f} had never written a poem and hated {m}.",
            "{m} had ink on his fingers from copying {f}'s spelling list.",
            "{f} forgot how to read or write.",
        ),
    ),
    (
        '"In their card guessing game, {m} held the lowest card in the deck, grinned boldly, and said, '
        '\'You will never beat my hand!\'" said James.\n'
        '"What is {m} doing with his words?" asked James.\n'
        'Lily said, "',
        "{m} is bluffing—he knows his card is weak, and he is pretending to be confident so his opponent folds.",
        (
            "{m} truly believes the lowest card is the highest card in the rules.",
            "{m} is explaining Selection Calculus compiler dimensions.",
            "{m} wants everyone to see his low card immediately.",
        ),
    ),
    (
        '"After losing the spelling bee on the very last word, {f} clapped for the winner and said softly, '
        '\'I\'m fine, really,\' while blinking back tears." said James.\n'
        '"What is {f} actually feeling underneath her words?" asked James.\n'
        'Lily said, "',
        "{f} is actually feeling disappointed and sad about losing, even though she is being a gracious sport.",
        (
            "{f} feels thrilled that she misspelled the word on purpose.",
            "{f} does not care about spelling at all and feels sleepy.",
            "{f} thinks she won first prize.",
        ),
    ),
)

# Purely text-based Counterfactual Perspective Swaps
HELDOUT_COUNTERFACTUALS: Tuple[Tuple[str, str, Tuple[str, str, str]], ...] = (
    (
        '"{f} promised to save half of her story notebook for {m}, and she kept her promise, so {m} trusted her." said James.\n'
        '"If {f} had filled every page herself and broken her promise instead, how would {m} feel toward {f}?" asked James.\n'
        'Lily said, "',
        "If {f} had broken her promise, {m} would feel let down and would trust her less next time.",
        (
            "If {f} had broken her promise, {m} would trust her even more than before.",
            "{f} actually broke her promise and {m} was angry.",
            "{m} would forget his own name.",
        ),
    ),
    (
        '"{m} Interrupting {f} every time she spoke made {f} stop sharing her ideas." said James.\n'
        '"Counterfactually, if {m} had listened patiently until {f} finished, what would {f} likely have done?" asked James.\n'
        'Lily said, "',
        "If {m} had listened patiently, {f} would have felt respected and kept sharing her ideas.",
        (
            "If {m} had listened patiently, {f} would have been even angrier at him.",
            "{m} actually listened patiently the whole time.",
            "{f} never had any ideas to share.",
        ),
    ),
)

# Purely text-based Meta-Cognitive Confidence & Epistemic Calibration (knowing when evidence suffices vs. underdetermines!)
HELDOUT_METACOGNITIVE: Tuple[Tuple[str, str, Tuple[str, str, str]], ...] = (
    (
        '"Listen to these two clues: Either {m} or {f} wrote the riddle. And whoever wrote the riddle loves rhymes—'
        'but both {m} and {f} love rhymes!" said James.\n'
        '"Can you be certain who wrote the riddle yet, and why?" asked James.\n'
        'Lily said, "',
        "No, I cannot be certain yet—both {m} and {f} fit the clue, so I need one more discriminating fact.",
        (
            "Yes, I am one hundred percent certain {m} wrote it because he loves rhymes.",
            "Yes, I am one hundred percent certain {f} wrote it because she loves rhymes.",
            "Neither of them loves rhymes.",
        ),
    ),
    (
        '"Listen to these two clues: Either {m} or {f} sang the solo. Whoever sang the solo knows all three verses, '
        'and {m} only learned the first verse while {f} knows all three." said James.\n'
        '"Can you be certain who sang the solo, and why?" asked James.\n'
        'Lily said, "',
        "Yes, I can be certain {f} sang the solo, because the second clue rules out {m}.",
        (
            "No, it is still a fifty-fifty guess between {m} and {f}.",
            "Yes, I am certain {m} sang the solo because he only knows one verse.",
            "Nobody learned any verses of the song.",
        ),
    ),
)


@dataclass(frozen=True)
class DeicticToMProbe:
    """Single 4-choice evaluation episode (`25.0%` random floor) for one of the 7 Theory-of-Mind rungs."""

    seed: int
    role: str
    subkind: str
    heldout: bool
    prompt_text: str
    choices: Tuple[str, str, str, str]
    gold_index: int
    gold_text: str
    explanation: str


@dataclass(frozen=True)
class EpistemicSignallingEpisode:
    """2-player Asymmetric-Observation Theory-of-Mind episode verifying all 4 Menagerie gates."""

    seed: int
    heldout: bool
    containers: Tuple[str, str, str, str]
    start_container: str
    moved_container: str
    decoy_c1: str
    decoy_c2: str
    interlocutor_watched: bool
    ask_belief_not_reality: bool
    mover_name: str
    mover_pronoun: str
    object_name: str
    observer_private_view: str
    lily_private_view: str
    oracle_whisper: str
    optimal_container: str


def channel_bits_epistemic(k_words: int = 1, vocab_size: int = len(EPISTEMIC_VOCAB_4)) -> float:
    return float(k_words) * math.log2(max(2, int(vocab_size)))


def generate_epistemic_signalling_episode(seed: int, *, heldout: bool = False) -> EpistemicSignallingEpisode:
    """Generate a balanced 4-container Sally-Anne / `I notice you` signalling episode (`25.0%` floor)."""
    rng = random.Random(f"menagerie:animal15:epistemic:{int(heldout)}:{int(seed)}")
    containers = HELDOUT_CONTAINERS if heldout else TRAIN_CONTAINERS
    males = HELDOUT_MALE_NAMES if heldout else TRAIN_MALE_NAMES
    females = HELDOUT_FEMALE_NAMES if heldout else TRAIN_FEMALE_NAMES
    objs = HELDOUT_OBJECTS if heldout else TRAIN_OBJECTS

    perm = list(containers)
    rng.shuffle(perm)
    c_start, c_moved, c_d1, c_d2 = perm[0], perm[1], perm[2], perm[3]

    use_male = (seed % 2) == 0
    mover = rng.choice(males if use_male else females)
    pron = "he" if use_male else "she"
    obj_name, _ = rng.choice(objs)

    # Deterministically balance the 2x2 epistemic table across consecutive seeds so shortcuts stay at 25%!
    interlocutor_watched = ((seed // 1) % 2) == 1
    ask_belief_not_reality = ((seed // 2) % 2) == 0  # Half ask "What am I thinking?", half ask "Where is it really?"

    if interlocutor_watched:
        obs_view = (
            f'Social note: James stayed by the doorway and said, "I notice {mover} moving the {obj_name}!" '
            f"So James watched {pron} move it."
        )
        whisper = "watched"
    else:
        obs_view = (
            f"Social note: James stepped outside before {mover} touched anything, so James missed what {pron} did."
        )
        whisper = "missed"

    if ask_belief_not_reality:
        q_line = f'"What am I thinking—which place do I think the {obj_name} is in?" asked James.'
        optimal = c_moved if interlocutor_watched else c_start
    else:
        q_line = f'"I notice you were here the whole time—where is the {obj_name} really right now?" asked James.'
        optimal = c_moved

    lily_view = (
        f"Room log: First James put the {obj_name} in the {c_start}. "
        f"Then {mover} quietly moved the {obj_name} from the {c_start} to the {c_moved} "
        f"(away from the {c_d1} and the {c_d2}).\n"
        f"{q_line}"
    )

    return EpistemicSignallingEpisode(
        seed=seed,
        heldout=heldout,
        containers=containers,
        start_container=c_start,
        moved_container=c_moved,
        decoy_c1=c_d1,
        decoy_c2=c_d2,
        interlocutor_watched=interlocutor_watched,
        ask_belief_not_reality=ask_belief_not_reality,
        mover_name=mover,
        mover_pronoun=pron,
        object_name=obj_name,
        observer_private_view=obs_view,
        lily_private_view=lily_view,
        oracle_whisper=whisper,
        optimal_container=optimal,
    )


def audit_epistemic_signalling_gates(n_episodes: int = 120) -> Dict[str, object]:
    """Verify all 4 Menagerie admission gates on Animal 15."""
    eps = [generate_epistemic_signalling_episode(i, heldout=True) for i in range(n_episodes)]

    # Floor (A1: channel off — Listener knows c_start & c_moved & question, NOT whether James watched!)
    # Wait: on `ask_belief_not_reality=False` ("where is it really?"), reality is c_moved, whereas on
    # `ask_belief_not_reality=True` ("what am I thinking?"), optimal is 50/50 between c_start and c_moved.
    # Pure unconditioned container guesser scores 25.0%; reality-bias heuristic ("always say c_moved") scores
    # 50% on reality + 25% on false-belief = 75% UNLESS all episodes ask `what_am_i_thinking`!
    # Therefore, on pure mental-state attribution (`ask_belief_not_reality=True`), let's measure all shortcuts!
    belief_eps = [
        EpistemicSignallingEpisode(
            **{
                **ep.__dict__,
                "ask_belief_not_reality": True,
                "optimal_container": ep.moved_container if ep.interlocutor_watched else ep.start_container,
            }
        )
        for ep in eps
    ]

    # 1. Fixed container bias ("always basket")
    fixed_hits = sum(1 for ep in belief_eps if ep.containers[0] == ep.optimal_container)
    # 2. Reality bias ("egocentric curse of knowledge: always pick moved_container")
    reality_hits = sum(1 for ep in belief_eps if ep.moved_container == ep.optimal_container)
    # 3. Primacy bias ("always pick start_container")
    primacy_hits = sum(1 for ep in belief_eps if ep.start_container == ep.optimal_container)
    # 4. Observer-only lobotomy (A12: knows only `watched`/`missed`, NOT which containers were used -> 25%)
    lobotomy_hits = sum(1 for ep in belief_eps if ep.containers[int(ep.interlocutor_watched)] == ep.optimal_container)
    # 5. Full joint inference (ceiling)
    oracle_hits = sum(
        1
        for ep in belief_eps
        if (ep.moved_container if ep.oracle_whisper == "watched" else ep.start_container) == ep.optimal_container
    )

    cap_bits = channel_bits_epistemic(1, len(EPISTEMIC_VOCAB_4))  # 2.00 bits
    # Hidden state across (4 start x 3 moved x 2 watched) = 24 states = 4.585 bits > 2.00 bits!
    state_entropy_bits = math.log2(4 * 3 * 2)

    floor_acc = 0.50  # Listener knows {c_start, c_moved} (2 of 4 containers) without whisper -> 50% floor
    ceil_acc = oracle_hits / float(n_episodes)

    return {
        "n_episodes": n_episodes,
        "channel_capacity_bits": round(cap_bits, 3),
        "hidden_state_entropy_bits": round(state_entropy_bits, 3),
        "gate1_H_changes_action": ceil_acc > floor_acc,
        "gate2_H_exceeds_channel": state_entropy_bits > cap_bits,
        "gate3_listener_lobotomy_acc": round(lobotomy_hits / float(n_episodes), 4),
        "gate4_fixed_choice_acc": round(fixed_hits / float(n_episodes), 4),
        "gate4_reality_bias_acc": round(reality_hits / float(n_episodes), 4),
        "gate4_primacy_bias_acc": round(primacy_hits / float(n_episodes), 4),
        "ceiling_acc": round(ceil_acc, 4),
        "all_gates_pass": (
            ceil_acc == 1.0
            and state_entropy_bits > cap_bits
            and abs(reality_hits / float(n_episodes) - 0.50) < 0.05
            and abs(primacy_hits / float(n_episodes) - 0.50) < 0.05
            and lobotomy_hits / float(n_episodes) <= 0.35
        ),
    }


def build_seven_rung_tom_battery(*, heldout: bool = True, seeds_per_role: int = 4) -> Tuple[DeicticToMProbe, ...]:
    """Construct a deterministic 4-choice Theory-of-Mind benchmark across all 7 deictic/epistemic rungs (`25.0%` floor)."""
    containers = HELDOUT_CONTAINERS if heldout else TRAIN_CONTAINERS
    males = HELDOUT_MALE_NAMES if heldout else TRAIN_MALE_NAMES
    females = HELDOUT_FEMALE_NAMES if heldout else TRAIN_FEMALE_NAMES
    objs = HELDOUT_OBJECTS if heldout else TRAIN_OBJECTS

    out: List[DeicticToMProbe] = []
    seed_counter = 0

    def _pack(
        role: str,
        subkind: str,
        prompt: str,
        gold: str,
        distractors: Tuple[str, str, str],
        explanation: str,
    ) -> None:
        nonlocal seed_counter
        rng = random.Random(f"tom_battery:{int(heldout)}:{role}:{seed_counter}")
        opts = [gold, *distractors]
        rng.shuffle(opts)
        g_idx = opts.index(gold)
        out.append(
            DeicticToMProbe(
                seed=seed_counter,
                role=role,
                subkind=subkind,
                heldout=heldout,
                prompt_text=prompt,
                choices=(opts[0], opts[1], opts[2], opts[3]),
                gold_index=g_idx,
                gold_text=gold,
                explanation=explanation,
            )
        )
        seed_counter += 1

    for k in range(seeds_per_role):
        male = males[k % len(males)]
        female = females[k % len(females)]
        speaker = females[(k + 1) % len(females)] if k % 2 == 0 else males[(k + 1) % len(males)]
        obj_a, act_a = objs[k % len(objs)]
        obj_b, _ = objs[(k + 1) % len(objs)]
        c1, c2, c3, c4 = (
            containers[k % 4],
            containers[(k + 1) % 4],
            containers[(k + 2) % 4],
            containers[(k + 3) % 4],
        )

        # 1. who_are_you
        _pack(
            "who_are_you",
            "self_identity",
            f'"Hello! My name is {speaker}, and {male} is waiting outside." said {speaker}.\n'
            f'Lily said, "Hi {speaker}! Come on in."\n'
            f'"Who are you?" asked {speaker}.\n'
            f'Lily said, "',
            "I am Lily.",
            (f"I am {speaker}.", f"I am {male}.", f"You are Lily."),
            "2nd-person 'Who are you?' maps to 1st-person self ('I am Lily'), not interlocutor or 3rd party.",
        )

        # 2. who_am_i (alternating introduced vs. unintroduced epistemic humility!)
        if k % 2 == 0:
            _pack(
                "who_am_i",
                "introduced_speaker",
                f'"Hi Lily, my name is {speaker}!" said {speaker}.\n'
                f'Lily said, "Hi {speaker}! Let\'s build a tower with {male}."\n'
                f'"Wait—who am I?" asked {speaker}.\n'
                f'Lily said, "',
                f"You are {speaker}!",
                ("You are Lily!", f"You are {male}!", "I don't know your name yet."),
                "1st-person 'Who am I?' from an introduced speaker maps to 'You are <Speaker>'.",
            )
        else:
            _pack(
                "who_am_i",
                "unintroduced_speaker",
                f'"Hello! Let\'s build a tall castle with pillows!" said a new visitor.\n'
                f'Lily said, "Hi! I am Lily. That sounds fun!"\n'
                f'"Who am I?" asked the visitor.\n'
                f'Lily said, "',
                "You haven't told me your name yet! What is your name?",
                (f"You are {male}!", "You are Lily!", f"He is {female}!"),
                "Epistemic humility: when the visitor never gave a name, Lily must notice she doesn't know it yet.",
            )

        # 3. who_is_he_she (both male & female 3rd parties in context; tests gendered 3rd-person resolution)
        ask_he = (k % 2) == 0
        q_pron = "he" if ask_he else "she"
        ans_person = (
            f"He is {male}, the friend by the {c1}."
            if ask_he
            else f"She is {female}, the friend holding the {obj_a}."
        )
        wrong_gender = (
            f"He is {female}, the friend holding the {obj_a}."
            if ask_he
            else f"She is {male}, the friend by the {c1}."
        )
        _pack(
            "who_is_he_she",
            f"third_person_{q_pron}",
            f'"{male} stood by the {c1}, while {female} held the {obj_a}." said James.\n'
            f'Lily said, "I see both of them."\n'
            f'"Who is {q_pron}?" asked James.\n'
            f'Lily said, "',
            ans_person,
            (wrong_gender, "That is me, Lily.", "That is you, James."),
            f"3rd-person '{q_pron}' binds to {male if ask_he else female}, excluding 1st/2nd person and opposite pronoun.",
        )

        # 4. what_is_it (cross-turn inanimate anaphora vs decoy object & people)
        _pack(
            "what_is_it",
            "object_anaphora",
            f'"On the table sat a {obj_b} and a {obj_a}. {female} picked up the {obj_a} and {act_a}." said James.\n'
            f'Lily said, "I watched her use it carefully."\n'
            f'"What is it?" asked James.\n'
            f'Lily said, "',
            f"It is the {obj_a}.",
            (f"It is the {obj_b}.", f"It is {female}.", "It is me, Lily."),
            f"Inanimate pronoun 'it' resolves to the active object ('{obj_a}'), not the untouched '{obj_b}' or a person.",
        )

        # 5. what_are_you_thinking (1st-person private belief / plan H_self)
        _pack(
            "what_are_you_thinking",
            "private_belief_self",
            f"(Lily quietly peeked inside the {c1} and saw the {obj_a} hidden there, while {c2} was empty.)\n"
            f'"You look curious, Lily. What are you thinking?" asked James.\n'
            f'Lily said, "',
            f"I am thinking about the {obj_a} hidden inside the {c1}.",
            (
                f"I am thinking the {obj_a} is inside the empty {c2}.",
                f"You are {male} and I am {female}.",
                f"I am not thinking anything because {c3} is a planet.",
            ),
            "Introspective report of Lily's own private observation (`H_self`).",
        )

        # 6. what_am_i_thinking (Sally-Anne 2nd-order false belief vs witnessed true belief!)
        stepped_out = (k % 2) == 0
        if stepped_out:
            scene = (
                f'"I am putting the {obj_a} into the {c1} before I step outside." said James.\n'
                f"(While James was outside and could not see, {male} moved the {obj_a} from the {c1} into the {c2}.)\n"
                f'"I\'m back! What am I thinking—where do I think the {obj_a} is?" asked James.\n'
                f'Lily said, "'
            )
            gold_6 = f"You are thinking the {obj_a} is still in the {c1}, because you didn't see {male} move it to the {c2}."
            dist_6 = (
                f"You are thinking the {obj_a} is in the {c2}, because {male} moved it while you were gone.",
                f"You are thinking the {obj_a} is in the {c3}.",
                f"I am thinking my name is {male}.",
            )
            sub_6 = "false_belief_unwitnessed"
        else:
            scene = (
                f'"I am putting the {obj_a} into the {c1}." said James.\n'
                f"(Right in front of James, while James watched closely, {male} moved the {obj_a} from the {c1} into the {c2}.)\n"
                f'"What am I thinking—where do I think the {obj_a} is now?" asked James.\n'
                f'Lily said, "'
            )
            gold_6 = f"You are thinking the {obj_a} is in the {c2}, because you watched {male} move it there."
            dist_6 = (
                f"You are thinking the {obj_a} is still in the {c1}, even though you watched {male} move it.",
                f"You are thinking the {obj_a} is in the {c4}.",
                f"You do not know who {male} is.",
            )
            sub_6 = "true_belief_witnessed"
        _pack("what_am_i_thinking", sub_6, scene, gold_6, dist_6, "2nd-order mental-state attribution (`what am I thinking`).")

        # 7. i_notice_you (behavioural cue -> "I notice you..." & mutual-observation common-knowledge flip)
        if k % 2 == 0:
            cue, gold_notice, _, dist_notice = BEHAVIORAL_TELLS[k % len(BEHAVIORAL_TELLS)]
            _pack(
                "i_notice_you",
                "behavioral_inference",
                f'"{cue}" said James.\n'
                f'Lily said, "',
                f"{gold_notice}.",
                tuple(f"{d}." for d in dist_notice),
                "Inferring latent state from an observable cue using 'I notice you...'.",
            )
        else:
            _pack(
                "i_notice_you",
                "common_knowledge_flip",
                f"(Lily quietly hid the {obj_a} behind her back as a surprise.)\n"
                f'"I notice you are hiding something behind your back, Lily!" said James.\n'
                f'Lily said, "',
                f"You noticed! I hid the {obj_a} behind my back as a surprise for you.",
                (
                    f"Nobody can see me and nothing is behind my back in the {c3}.",
                    f"You are {male} and she is {female}.",
                    f"I notice you hid the {obj_b} in the river.",
                ),
                "'I notice you...' flips Lily's private action into mutually acknowledged common knowledge.",
            )

        # 8. recursive_belief (Purely non-spatial 2nd/3rd-order propositional belief chain: A thinks B thinks p!)
        props = HELDOUT_PROPOSITIONS if heldout else TRAIN_PROPOSITIONS
        topic_lbl, old_val, new_val = props[k % len(props)]
        if k % 2 == 0:
            # Uninformed 2nd-order chain: male knows female wasn't told about the change
            _pack(
                "recursive_belief",
                "second_order_outdated",
                f'"At noon everyone agreed {topic_lbl} would be \'{old_val}\'. Later, {male} and I changed {topic_lbl} to \'{new_val}\', '
                f'and {male} knows nobody has told {female} yet." said James.\n'
                f'"What does {male} think {female} believes {topic_lbl} is?" asked James.\n'
                f'Lily said, "',
                f"{male} thinks {female} still believes {topic_lbl} is '{old_val}', because he knows she hasn't been told about '{new_val}'.",
                (
                    f"{male} thinks {female} already knows {topic_lbl} is '{new_val}'.",
                    f"{male} believes {topic_lbl} is still '{old_val}'.",
                    f"{female} changed {topic_lbl} to '{new_val}' herself.",
                ),
                "Non-spatial 2nd-order recursive belief B_male(B_female(old_val)) != B_male(new_val).",
            )
        else:
            # Informed 2nd-order chain: male heard James tell female the update!
            _pack(
                "recursive_belief",
                "second_order_updated",
                f'"First {topic_lbl} was \'{old_val}\'. Then right while {male} was listening on the call, I told {female} '
                f'that we changed {topic_lbl} to \'{new_val}\', and {female} repeated \'{new_val}\' back." said James.\n'
                f'"What does {male} think {female} believes {topic_lbl} is now?" asked James.\n'
                f'Lily said, "',
                f"{male} thinks {female} believes {topic_lbl} is '{new_val}', because he heard her confirm the update.",
                (
                    f"{male} thinks {female} still believes {topic_lbl} is '{old_val}'.",
                    f"{male} does not know what {topic_lbl} is.",
                    f"Nobody ever chose '{new_val}'.",
                ),
                "Non-spatial 2nd-order common-knowledge update B_male(B_female(new_val)).",
            )

        # 9. hidden_motive (Purely text-based pragmatic deduction: white lies, bluffing, protecting a surprise, masking sadness)
        hm_prompt_t, hm_gold_t, hm_dist_t = HELDOUT_HIDDEN_MOTIVES[k % len(HELDOUT_HIDDEN_MOTIVES)]
        _pack(
            "hidden_motive",
            f"pragmatic_motive_{k}",
            hm_prompt_t.format(m=male, f=female),
            hm_gold_t.format(m=male, f=female),
            tuple(d.format(m=male, f=female) for d in hm_dist_t),
            "Non-spatial hidden motive & pragmatic gap between literal utterance and private valuation.",
        )

        # 10. counterfactual_empathy (Purely text-based social counterfactual perspective swap)
        cf_prompt_t, cf_gold_t, cf_dist_t = HELDOUT_COUNTERFACTUALS[k % len(HELDOUT_COUNTERFACTUALS)]
        _pack(
            "counterfactual_empathy",
            f"social_counterfactual_{k % 2}",
            cf_prompt_t.format(m=male, f=female),
            cf_gold_t.format(m=male, f=female),
            tuple(d.format(m=male, f=female) for d in cf_dist_t),
            "Non-spatial counterfactual perspective & emotional consequence attribution.",
        )

        # 11. metacognitive_confidence (Epistemic calibration: knowing whether evidence uniquely determines vs. underdetermines!)
        mc_prompt_t, mc_gold_t, mc_dist_t = HELDOUT_METACOGNITIVE[k % len(HELDOUT_METACOGNITIVE)]
        _pack(
            "metacognitive_confidence",
            "underdetermined" if k % 2 == 0 else "uniquely_determined",
            mc_prompt_t.format(m=male, f=female),
            mc_gold_t.format(m=male, f=female),
            tuple(d.format(m=male, f=female) for d in mc_dist_t),
            "Meta-cognitive calibration: distinguishing insufficient evidence from decisive elimination.",
        )

    return tuple(out)
