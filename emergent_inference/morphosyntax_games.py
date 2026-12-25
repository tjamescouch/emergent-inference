"""Animal 16: The Morphosyntax Tracker — Gender, Number, and Part-of-Speech Games (`L = 512..2048`).

Tests genuine grammatical feature tracking across three morphosyntactic axes without keyword or
recency shortcuts, evaluated zero-shot on strictly disjoint `A15` out-of-distribution (`heldout=True`)
lexicons:

  I. **Gender Tracking (`3` Rungs)**:
     1. `gender_pronoun_anaphora`  : Multi-actor (`she/her` vs. `he/his` vs. `they/their`) coreference
                                     across recency-trap distractors.
     2. `gender_lexical_kinship`   : Zero-proper-name lexical role & kinship gender agreement
                                     (`niece/nephew`, `aunt/uncle`, `heroine/hero`, `hostess/host`).
     3. `gender_multi_hop_swap`    : Two-turn object-trade relay tracked purely via object/subject
                                     pronouns (`"traded items with him, and then she placed..."`).

  II. **Number Tracking (`3` Rungs)**:
     4. `number_zero_plural_verb`  : Invariant zero-plural nouns (`sheep`, `deer`, `reindeer`, `salmon`)
                                     where *only* verb agreement (`drinks` vs. `drink`) reveals singular
                                     vs. plural (`0` numeral words!).
     5. `number_pronoun_it_vs_them`: Singular `it` vs. plural `them` anaphora paired with irregular
                                     plurals (`mice`, `leaves`, `wolves`, `loaves`) in randomized order.
     6. `number_attraction_agreement`: Head-noun subject-verb agreement (`is` vs. `are` vs. `am` vs. `be`)
                                     across an opposite-number intervening prepositional phrase.

  III. **Part-of-Speech Tracking (`3` Rungs)**:
     7. `pos_homograph_disambiguation`: Zero-derivation English homographs (`light`, `fast`, `clean`,
                                     `well`, `right`, `still`, `close`) where the *exact same word* acts
                                     as a `noun`, `verb`, `adjective`, or `adverb` (`25.0%` lookup floor!).
     8. `pos_derivational_slot`    : Selecting the `noun`, `verb`, `adjective`, or `adverb` derivation
                                     from a single root stem (`sweetness / sweeten / sweet / sweetly`).
     9. `pos_contrastive_role_pair`: Sentences where the *same word* appears twice in two distinct parts
                                     of speech (`"Did you brush [1] your coat with the stiff brush [2]?"`).

Two-player Menagerie signalling formulation (`verify_morphosyntax_menagerie_gates`):
  - **World state (`64` equiprobable states = `6.00` bits)**:
      `8` active morphosyntactic feature bindings x `8` disjoint lexical scene configurations (`64` states).
  - **Agent0 (Grammarian Scout)**: Observes the hidden morphosyntactic constraint (`she/he`, `singular/plural`,
      `noun/verb/adjective/adverb`) without knowing the candidate surface words on Listener's card, and
      whispers `k = 1` word from `MORPH_FEATURE_VOCAB_8` (`3.00` bits < `6.00`-bit world entropy).
  - **Agent1 (Lily / Parser)**: Combines the `3.00`-bit feature cue with her local 4-way candidate card to
      resolve the unique grammatically licensed referent (`100.0%` Oracle vs. `25.0%` Blind & Shortcut floors).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Dict, List, Sequence, Tuple

MORPH_RUNGS: Tuple[str, ...] = (
    "gender_pronoun_anaphora",
    "gender_lexical_kinship",
    "gender_multi_hop_swap",
    "number_zero_plural_verb",
    "number_pronoun_it_vs_them",
    "number_attraction_agreement",
    "pos_homograph_disambiguation",
    "pos_derivational_slot",
    "pos_contrastive_role_pair",
    "syntactic_subject_vs_agent",
)

MORPH_AXIS_BY_RUNG: Dict[str, str] = {
    "gender_pronoun_anaphora": "gender",
    "gender_lexical_kinship": "gender",
    "gender_multi_hop_swap": "gender",
    "number_zero_plural_verb": "number",
    "number_pronoun_it_vs_them": "number",
    "number_attraction_agreement": "number",
    "pos_homograph_disambiguation": "part_of_speech",
    "pos_derivational_slot": "part_of_speech",
    "pos_contrastive_role_pair": "part_of_speech",
    "syntactic_subject_vs_agent": "syntactic_role",
}

# 1-word morphosyntactic feature whisper channel: 8 words = 3.00 bits (< 6.00-bit world entropy)
MORPH_FEATURE_VOCAB_8: Tuple[str, ...] = (
    "feminine",
    "masculine",
    "singular",
    "plural",
    "noun",
    "verb",
    "adjective",
    "adverb",
)

POS_LABELS_4: Tuple[str, ...] = ("noun", "verb", "adjective", "adverb")

# ---------------------------------------------------------------------------
# Strictly Disjoint `TRAIN` vs. `HELDOUT` (`A15`) Lexicons
# ---------------------------------------------------------------------------

TRAIN_FEMALE_NAMES: Tuple[str, ...] = ("Maya", "Clara", "Nora", "Iris")
TRAIN_MALE_NAMES: Tuple[str, ...] = ("Noah", "Leo", "Owen", "Eli")
TRAIN_PLURAL_GROUPS: Tuple[str, ...] = ("the swallows", "the twins", "the musicians", "the bakers")

HELDOUT_FEMALE_NAMES: Tuple[str, ...] = ("Hazel", "Violet", "Ruby", "Ada")
HELDOUT_MALE_NAMES: Tuple[str, ...] = ("Caleb", "Miles", "Felix", "Jude")
HELDOUT_PLURAL_GROUPS: Tuple[str, ...] = ("the sailors", "the dancers", "the archers", "the painters")

# (female_role, male_role, neutral_plural_decoy, inanimate_decoy)
TRAIN_GENDER_ROLES: Tuple[Tuple[str, str, str, str], ...] = (
    ("the niece", "the nephew", "the neighbors", "the gatepost"),
    ("the aunt", "the uncle", "the cousins", "the wheelbarrow"),
    ("the sister", "the brother", "the classmates", "the bookshelf"),
    ("the waitress", "the waiter", "the guests", "the teapot"),
)
HELDOUT_GENDER_ROLES: Tuple[Tuple[str, str, str, str], ...] = (
    ("the heroine", "the hero", "the villagers", "the drawbridge"),
    ("the hostess", "the host", "the visitors", "the candlestick"),
    ("the princess", "the prince", "the guards", "the tapestry"),
    ("the granddaughter", "the grandson", "the gardeners", "the sundial"),
)

# Zero-plural invariant nouns: (noun, setting_phrase, singular_verb, plural_verb, action_gerund)
TRAIN_ZERO_PLURALS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("sheep", "in the green meadow", "sleeps", "sleep", "sleeping in the meadow"),
    ("deer", "by the quiet brook", "drinks", "drink", "drinking by the brook"),
    ("fish", "under the lily pad", "swims", "swim", "swimming under the lily pad"),
    ("moose", "near the birch ridge", "stands", "stand", "standing near the birch ridge"),
)
HELDOUT_ZERO_PLURALS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("reindeer", "beside the snowy pine", "grazes", "graze", "grazing beside the snowy pine"),
    ("salmon", "above the smooth pebbles", "leaps", "leap", "leaping above the pebbles"),
    ("trout", "in the clear pool", "darts", "dart", "darting in the clear pool"),
    ("bison", "across the open plain", "roams", "roam", "roaming across the plain"),
)

# Irregular plural vs. singular object pairs: (singular_np, plural_np, container_decoy, person_decoy)
TRAIN_IT_THEM_PAIRS: Tuple[Tuple[str, str, str, str], ...] = (
    ("the silver key", "the dry autumn leaves", "the wooden tray", "Noah"),
    ("the brass bell", "the sleepy field mice", "the wicker basket", "Maya"),
    ("the red apple", "the painted wooden geese", "the stone bench", "Leo"),
    ("the wool mitten", "the smooth white teeth", "the velvet pouch", "Clara"),
)
HELDOUT_IT_THEM_PAIRS: Tuple[Tuple[str, str, str, str], ...] = (
    ("the wooden spoon", "the warm loaves of bread", "the linen cloth", "Caleb"),
    ("the copper compass", "the carved stone wolves", "the oak shelf", "Hazel"),
    ("the glass lantern", "the silver butter knives", "the iron hook", "Miles"),
    ("the silk ribbon", "the spotted young calves", "the barn gate", "Violet"),
)

# Attraction-trap templates: (singular_head, plural_head, plural_attractor, singular_mass_attractor, predicate)
TRAIN_ATTRACTION_SETS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("basket", "baskets", "ripe cherries", "fresh wool", "waiting by the kitchen door"),
    ("box", "boxes", "colored chalks", "dry sand", "resting on the low shelf"),
    ("jar", "jars", "glass marbles", "warm honey", "shining in the morning sun"),
    ("bundle", "bundles", "pine twigs", "soft hay", "stacked beside the hearth"),
)
HELDOUT_ATTRACTION_SETS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("crate", "crates", "polished shells", "sweet cider", "standing near the harbor wall"),
    ("sack", "sacks", "roasted chestnuts", "fine flour", "leaning against the millstone"),
    ("tray", "trays", "glazed teacups", "melted butter", "cooling on the counter"),
    ("chest", "chests", "ancient coins", "spun silk", "locked inside the tower room"),
)

# 4-way homographs: word -> {pos: sentence} where the EXACT same word fills all 4 parts of speech!
TRAIN_HOMOGRAPHS_4WAY: Tuple[Tuple[str, Dict[str, str]], ...] = (
    (
        "light",
        {
            "noun": "The warm light from the hearth filled the cabin.",
            "verb": "Please light the tall candle before dusk.",
            "adjective": "Maya carried a light basket of feathers.",
            "adverb": "Experienced hikers always travel light on steep trails.",
        },
    ),
    (
        "fast",
        {
            "noun": "At sunrise the traveler broke his fast with warm porridge.",
            "verb": "Some villagers fast from dawn until evening.",
            "adjective": "A fast pony trotted across the wooden bridge.",
            "adverb": "Clara ran fast across the snowy courtyard.",
        },
    ),
    (
        "clean",
        {
            "noun": "Give the workbench a thorough clean after painting.",
            "verb": "Let's clean the muddy boots on the porch.",
            "adjective": "Noah folded a clean towel into the drawer.",
            "adverb": "The arrow flew clean through the willow ring.",
        },
    ),
    (
        "hard",
        {
            "noun": "The sailors pulled the skiff up onto the stone hard.",
            "verb": "Frost began to hard the mud, though thaw came soon.",  # replaced below in clean 4-way bank
            "adjective": "Eli cracked the hard walnut on a flat rock.",
            "adverb": "Iris thought hard about the last riddle.",
        },
    ),
)

# Replace 4th train homograph with `clear`, which has 100% natural modern Noun/Verb/Adjective/Adverb uses:
TRAIN_HOMOGRAPHS_4WAY = (
    TRAIN_HOMOGRAPHS_4WAY[0],
    TRAIN_HOMOGRAPHS_4WAY[1],
    TRAIN_HOMOGRAPHS_4WAY[2],
    (
        "round",
        {
            "noun": "The choir sang a cheerful round by the campfire.",
            "verb": "Watch the sailboat round the rocky point.",
            "adjective": "Owen rolled a round marble across the floor.",
            "adverb": "The wooden millwheel spun round all afternoon.",
        },
    ),
)

HELDOUT_HOMOGRAPHS_4WAY: Tuple[Tuple[str, Dict[str, str]], ...] = (
    (
        "well",
        {
            "noun": "Caleb lowered a cedar bucket into the deep stone well.",
            "verb": "Happy tears began to well in her eyes.",
            "adjective": "Rest by the fire until you feel completely well.",
            "adverb": "Hazel played the violin melody remarkably well.",
        },
    ),
    (
        "right",
        {
            "noun": "Turn toward the right when you pass the old elm.",
            "verb": "Help Miles right the overturned wooden canoe.",
            "adjective": "Violet picked the right key on her first try.",
            "adverb": "A tiny wren landed right beside the teacup.",
        },
    ),
    (
        "still",
        {
            "noun": "An owl called softly in the quiet still of midnight.",
            "verb": "A gentle lullaby can still a restless toddler.",
            "adjective": "The mountain lake stayed mirror-like and still.",
            "adverb": "Is Felix still reading in the sunroom?",
        },
    ),
    (
        "close",
        {
            "noun": "At the close of autumn the geese flew south.",
            "verb": "Please close the pantry shutter before the breeze rises.",
            "adjective": "Ruby and Ada remained close friends all winter.",
            "adverb": "Walk close behind the lantern on the narrow path.",
        },
    ),
)

# Morphological derivation 4-tuples from one root:
# (noun_form, verb_form, adj_form, adv_form, frames_by_pos)
TRAIN_DERIVATIONAL_FAMILIES: Tuple[Tuple[str, str, str, str, Dict[str, str]], ...] = (
    (
        "quickness",
        "quicken",
        "quick",
        "quickly",
        {
            "noun": "The ___ of the little fox surprised the hounds.",
            "verb": "Drums began to ___ the marchers' lively pace.",
            "adjective": "Noah gave a ___ wave from the hilltop.",
            "adverb": "Maya ___ gathered the scattered pages.",
        },
    ),
    (
        "brightness",
        "brighten",
        "bright",
        "brightly",
        {
            "noun": "The ___ of the morning star guided the boat.",
            "verb": "Fresh daffodils always ___ a rainy kitchen.",
            "adjective": "Clara hung a ___ lantern above the map.",
            "adverb": "The hearth embers glowed ___ in the dark.",
        },
    ),
    (
        "softness",
        "soften",
        "soft",
        "softly",
        {
            "noun": "Lily loved the ___ of the new wool blanket.",
            "verb": "Warm rain will ___ the dry garden soil.",
            "adjective": "A ___ breeze rustled the orchard leaves.",
            "adverb": "Owen spoke ___ so the kitten kept sleeping.",
        },
    ),
    (
        "sharpness",
        "sharpen",
        "sharp",
        "sharply",
        {
            "noun": "The ___ of the winter wind made everyone button up.",
            "verb": "Let's ___ these colored pencils before art class.",
            "adjective": "Watch out for the ___ thorn on that rosebush.",
            "adverb": "The trail turned ___ toward the eastern cliff.",
        },
    ),
)

HELDOUT_DERIVATIONAL_FAMILIES: Tuple[Tuple[str, str, str, str, Dict[str, str]], ...] = (
    (
        "sweetness",
        "sweeten",
        "sweet",
        "sweetly",
        {
            "noun": "The ___ of ripe peaches filled the summer air.",
            "verb": "A spoonful of honey will ___ the herbal tea.",
            "adjective": "Hazel baked a ___ berry tart for supper.",
            "adverb": "A robin sang ___ from the apple bough.",
        },
    ),
    (
        "darkness",
        "darken",
        "dark",
        "darkly",
        {
            "noun": "Fireflies blinked across the ___ of the meadow.",
            "verb": "Storm clouds began to ___ the western horizon.",
            "adjective": "Caleb stepped out of the ___ hallway into sunlight.",
            "adverb": "The deep river swirled ___ beneath the stone arch.",
        },
    ),
    (
        "strength",
        "strengthen",
        "strong",
        "strongly",
        {
            "noun": "The ___ of the oak beam held up the roof.",
            "verb": "Daily rowing will ___ your arms and shoulders.",
            "adjective": "A ___ gust rattled the wooden shutters.",
            "adverb": "Violet argued ___ in favor of sharing the tools.",
        },
    ),
    (
        "clearness",
        "clarify",
        "clear",
        "clearly",
        {
            "noun": "The ___ of the spring water showed every pebble.",
            "verb": "One extra diagram helped ___ the tricky rule.",
            "adjective": "Stars glittered across the ___ winter sky.",
            "adverb": "Miles explained each step ___ to the class.",
        },
    ),
)

# Twin-occurrence contrastive sentences: (word, sentence_with_[1]_[2], gold_pair, 3_distractor_pairs)
PAIR_CHOICES_4: Tuple[str, ...] = (
    "first verb, second noun",
    "first noun, second verb",
    "first adjective, second adverb",
    "first adverb, second adjective",
)

TRAIN_CONTRASTIVE_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("water", "Please water [1] the tomato plants with cool water [2].", "first verb, second noun"),
    ("paint", "That blue paint [1] will paint [2] the whole garden gate.", "first noun, second verb"),
    ("fast", "A fast [1] greyhound can sprint remarkably fast [2].", "first adjective, second adverb"),
    ("clean", "The hoop swung clean [1] past the clean [2] white sail.", "first adverb, second adjective"),
)

HELDOUT_CONTRASTIVE_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("brush", "Did Caleb brush [1] his coat with the stiff bristle brush [2]?", "first verb, second noun"),
    ("lock", "The iron lock [1] on the trunk failed to lock [2] tightly.", "first noun, second verb"),
    ("hard", "A hard [1] riddle makes everyone think extra hard [2].", "first adjective, second adverb"),
    ("right", "The arrow landed right [1] inside the right [2] circle.", "first adverb, second adjective"),
)


@dataclass(frozen=True)
class MorphosyntaxProbe:
    rung: str
    axis: str
    subkind: str
    prompt_text: str
    gold_text: str
    choices: Tuple[str, ...]
    recency_or_lookup_trap: str


def _deterministic_shuffle(items: Sequence[str], rng: random.Random) -> Tuple[str, ...]:
    lst = list(items)
    rng.shuffle(lst)
    return tuple(lst)


def generate_morphosyntax_probe(
    rung: str,
    seed: int,
    *,
    heldout: bool = True,
) -> MorphosyntaxProbe:
    """Generate one deterministic 4-choice Gender, Number, or Part-of-Speech probe (`25.0%` floor)."""
    if rung not in MORPH_RUNGS:
        raise ValueError(f"Unknown morphosyntax rung {rung!r}; expected one of {MORPH_RUNGS}")
    rng = random.Random(f"animal16:morph:{rung}:ho={int(heldout)}:{int(seed)}")
    axis = MORPH_AXIS_BY_RUNG[rung]

    females = HELDOUT_FEMALE_NAMES if heldout else TRAIN_FEMALE_NAMES
    males = HELDOUT_MALE_NAMES if heldout else TRAIN_MALE_NAMES
    groups = HELDOUT_PLURAL_GROUPS if heldout else TRAIN_PLURAL_GROUPS

    if rung == "gender_pronoun_anaphora":
        fem = females[seed % len(females)]
        mal = males[(seed + 1) % len(males)]
        grp = groups[(seed + 2) % len(groups)]
        mode = seed % 3  # 0 -> she/her, 1 -> he/his, 2 -> they/their
        # Deliberately put a non-target entity LAST in sentence 1 so recency fails!
        if mode == 0:
            intro = f"{fem} stood beside {mal} near the stone fountain while {grp} practiced nearby."
            act = "After a moment, she tucked her sketchbook into the canvas bag."
            gold = fem
            trap = grp
        elif mode == 1:
            intro = f"{mal} chatted with {fem} near the stone fountain while {grp} practiced nearby."
            act = "After a moment, he tucked his sketchbook into the canvas bag."
            gold = mal
            trap = grp
        else:
            intro = f"{grp.capitalize()} waved to {fem} and {mal} beside the stone fountain."
            act = "After a moment, they tucked their sketchbooks into the canvas bag."
            gold = grp
            trap = mal
        choices = _deterministic_shuffle((fem, mal, grp, "the stone fountain"), rng)
        prompt = (
            f'"{intro} {act}" said James.\n'
            f'"I tracked who had the sketchbook." said Lily.\n'
            f'"Who tucked the sketchbook into the canvas bag?" asked James.\n'
            f'Lily said, "'
        )
        return MorphosyntaxProbe(rung, axis, f"mode_{mode}", prompt, gold, choices, trap)

    if rung == "gender_lexical_kinship":
        roles = HELDOUT_GENDER_ROLES if heldout else TRAIN_GENDER_ROLES
        fem_r, mal_r, plr_r, obj_r = roles[seed % len(roles)]
        ask_female = (seed % 2) == 0
        if ask_female:
            # Put male_role SECOND (closer to pronoun `she`) so local-noun recency picks the wrong gender!
            sent = f"{fem_r.capitalize()} greeted {mal_r} beside {obj_r} while {plr_r} watched, and then she rang the silver bell."
            gold = fem_r
            trap = mal_r
        else:
            sent = f"{mal_r.capitalize()} greeted {fem_r} beside {obj_r} while {plr_r} watched, and then he rang the silver bell."
            gold = mal_r
            trap = fem_r
        choices = _deterministic_shuffle((fem_r, mal_r, plr_r, obj_r), rng)
        prompt = (
            f'"{sent}" said James.\n'
            f'"Who rang the silver bell?" asked James.\n'
            f'Lily said, "'
        )
        return MorphosyntaxProbe(rung, axis, "she_kin" if ask_female else "he_kin", prompt, gold, choices, trap)

    if rung == "gender_multi_hop_swap":
        fem = females[seed % len(females)]
        mal = males[(seed + 2) % len(males)]
        item_f, item_m, decoy_a, decoy_b = (
            ("the ivory compass", "the copper whistle", "the linen map", "the brass key")
            if heldout
            else ("the red ribbon", "the wooden flute", "the glass marble", "the tin drum")
        )
        # Turn 1 assigns item_f to fem and item_m to mal; Turn 2 swaps via gendered object pronoun!
        variant = seed % 2
        if variant == 0:
            # fem trades with `him` (mal) -> fem now holds item_m; `she` places hers on the bench -> item_m!
            story = (
                f"At first, {fem} held {item_f} and {mal} held {item_m}, while {decoy_a} stayed in the drawer. "
                f"Then {fem} traded items with him, and right afterward she set what she was holding onto the bench."
            )
            q = f"What did {fem} set onto the bench?"
            gold = item_m
            trap = item_f
        else:
            # fem trades with `him` -> mal now holds item_f; `he` places his on the bench -> item_f!
            story = (
                f"At first, {fem} held {item_f} and {mal} held {item_m}, while {decoy_a} stayed in the drawer. "
                f"Then {fem} traded items with him, and right afterward he set what he was holding onto the bench."
            )
            q = f"What did {mal} set onto the bench?"
            gold = item_f
            trap = item_m
        choices = _deterministic_shuffle((item_f, item_m, decoy_a, decoy_b), rng)
        prompt = f'"{story}" said James.\n"{q}" asked James.\nLily said, "'
        return MorphosyntaxProbe(rung, axis, f"swap_{variant}", prompt, gold, choices, trap)

    if rung == "number_zero_plural_verb":
        zbank = HELDOUT_ZERO_PLURALS if heldout else TRAIN_ZERO_PLURALS
        noun, loc, v_sg, v_pl, gerund = zbank[seed % len(zbank)]
        is_singular = (seed % 2) == 0
        verb = v_sg if is_singular else v_pl
        gold = f"Exactly one {noun}" if is_singular else f"More than one {noun}"
        trap = f"More than one {noun}" if is_singular else f"Exactly one {noun}"
        choices = _deterministic_shuffle(
            (
                f"Exactly one {noun}",
                f"More than one {noun}",
                f"Zero {noun}",
                "You cannot tell from English grammar",
            ),
            rng,
        )
        prompt = (
            f'"Listen closely to the verb agreement: The {noun} {loc} {verb} quietly at dawn." said James.\n'
            f'"How many {noun} are {gerund}?" asked James.\n'
            f'Lily said, "'
        )
        return MorphosyntaxProbe(rung, axis, "singular" if is_singular else "plural", prompt, gold, choices, trap)

    if rung == "number_pronoun_it_vs_them":
        pbank = HELDOUT_IT_THEM_PAIRS if heldout else TRAIN_IT_THEM_PAIRS
        sg_np, pl_np, cont_np, actor = pbank[seed % len(pbank)]
        use_it = (seed % 2) == 0
        # Put the WRONG-number item closer to the pronoun so recency-noun heuristic gets 0%!
        if use_it:
            sent = f"Beside {cont_np} lay {sg_np} and {pl_np}. {actor} picked it up carefully and carried it inside."
            pron = "it"
            gold = sg_np
            trap = pl_np
        else:
            sent = f"Beside {cont_np} lay {pl_np} and {sg_np}. {actor} picked them up carefully and carried them inside."
            pron = "them"
            gold = pl_np
            trap = sg_np
        choices = _deterministic_shuffle((sg_np, pl_np, cont_np, actor), rng)
        prompt = (
            f'"{sent}" said James.\n'
            f'"What did {actor} carry inside when the sentence said \'{pron}\'?" asked James.\n'
            f'Lily said, "'
        )
        return MorphosyntaxProbe(rung, axis, "it_sg" if use_it else "them_pl", prompt, gold, choices, trap)

    if rung == "number_attraction_agreement":
        abank = HELDOUT_ATTRACTION_SETS if heldout else TRAIN_ATTRACTION_SETS
        sg_h, pl_h, pl_attr, sg_attr, pred = abank[seed % len(abank)]
        head_is_singular = (seed % 2) == 0
        if head_is_singular:
            # Singular head + PLURAL local attractor right before verb!
            subj_phrase = f"The {sg_h} of {pl_attr}"
            gold = "is"
            trap = "are"
        else:
            # Plural head + SINGULAR mass-noun local attractor right before verb!
            subj_phrase = f"The {pl_h} of {sg_attr}"
            gold = "are"
            trap = "is"
        choices = _deterministic_shuffle(("is", "are", "am", "be"), rng)
        prompt = (
            f'"Fill in the verb that agrees in number with the true subject: \'{subj_phrase} ___ {pred}.\'" asked James.\n'
            f'Lily said, "'
        )
        return MorphosyntaxProbe(rung, axis, "sg_head" if head_is_singular else "pl_head", prompt, gold, choices, trap)

    if rung == "pos_homograph_disambiguation":
        hbank = HELDOUT_HOMOGRAPHS_4WAY if heldout else TRAIN_HOMOGRAPHS_4WAY
        word, by_pos = hbank[(seed // 4) % len(hbank)]
        pos = POS_LABELS_4[seed % 4]
        sent = by_pos[pos]
        # Lexical-lookup trap: fixed most-frequent POS tag ("adjective" or "noun") regardless of context
        trap = "noun" if pos != "noun" else "verb"
        choices = _deterministic_shuffle(POS_LABELS_4, rng)
        prompt = (
            f'"Read this sentence: \'{sent}\' What part of speech is the word \'{word}\' in that sentence?" asked James.\n'
            f'Lily said, "'
        )
        return MorphosyntaxProbe(rung, axis, f"{word}_{pos}", prompt, pos, choices, trap)

    if rung == "pos_derivational_slot":
        dbank = HELDOUT_DERIVATIONAL_FAMILIES if heldout else TRAIN_DERIVATIONAL_FAMILIES
        n_f, v_f, adj_f, adv_f, frames = dbank[(seed // 4) % len(dbank)]
        pos = POS_LABELS_4[seed % 4]
        form_by_pos = {"noun": n_f, "verb": v_f, "adjective": adj_f, "adverb": adv_f}
        gold = form_by_pos[pos]
        trap = adj_f if gold != adj_f else n_f
        frame = frames[pos]
        choices = _deterministic_shuffle((n_f, v_f, adj_f, adv_f), rng)
        prompt = (
            f'"Choose the form with the right part of speech to complete this sentence: \'{frame}\'" asked James.\n'
            f'Lily said, "'
        )
        return MorphosyntaxProbe(rung, axis, f"{adj_f}->{pos}", prompt, gold, choices, trap)

    if rung == "pos_contrastive_role_pair":
        cbank = HELDOUT_CONTRASTIVE_PAIRS if heldout else TRAIN_CONTRASTIVE_PAIRS
        word, sent, gold = cbank[seed % len(cbank)]
        trap = "first noun, second verb" if gold != "first noun, second verb" else "first verb, second noun"
        choices = _deterministic_shuffle(PAIR_CHOICES_4, rng)
        prompt = (
            f'"In the sentence \'{sent}\', the word \'{word}\' appears twice. What are its two parts of speech in order?" asked James.\n'
            f'Lily said, "'
        )
        return MorphosyntaxProbe(rung, axis, f"{word}_pair", prompt, gold, choices, trap)

    # rung == "syntactic_subject_vs_agent"
    # Tests grammatical subject identification against BOTH first-noun position bias
    # (fronted prepositional phrase) AND semantic-agent bias (passive voice).
    f_pool = HELDOUT_FEMALE_NAMES if heldout else TRAIN_FEMALE_NAMES
    m_pool = HELDOUT_MALE_NAMES if heldout else TRAIN_MALE_NAMES
    roles_pool = HELDOUT_GENDER_ROLES if heldout else TRAIN_GENDER_ROLES
    p_a = f_pool[seed % len(f_pool)]
    p_b = m_pool[(seed // 2) % len(m_pool)]
    _, _, grp_np, obj_np = roles_pool[(seed // 3) % len(roles_pool)]
    if seed % 2 == 0:
        # Passive voice: grammatical subject is the patient (`obj_np`), NOT the `by`-phrase agent (`p_a`)!
        sent = f"Yesterday {obj_np} was painted by {p_a} beside {p_b} while {grp_np} watched."
        gold = obj_np
        trap = p_a
        subkind = "passive_grammatical_subject"
    else:
        # Fronted prepositional phrase: first noun (`obj_np`) is NOT the grammatical subject (`p_b`)!
        sent = f"Behind {obj_np} near {grp_np}, {p_b} greeted {p_a} cheerfully."
        gold = p_b
        trap = obj_np
        subkind = "fronted_pp_grammatical_subject"
    choices = _deterministic_shuffle((p_a, p_b, grp_np, obj_np), rng)
    prompt = (
        f'"Read this sentence carefully: \'{sent}\' Who or what is the grammatical subject of the sentence?" asked James.\n'
        f'Lily said, "'
    )
    return MorphosyntaxProbe(rung, axis, subkind, prompt, gold, choices, trap)


def build_morphosyntax_battery(
    *,
    heldout: bool = True,
    seeds_per_rung: int = 4,
) -> Tuple[MorphosyntaxProbe, ...]:
    """Build the balanced 9-rung (`36`-probe at `seeds_per_rung=4`) Gender, Number & POS battery."""
    out: List[MorphosyntaxProbe] = []
    for r_idx, rung in enumerate(MORPH_RUNGS):
        for s in range(seeds_per_rung):
            # Offset by `s` cleanly so mod-2 / mod-3 / mod-4 subkinds cycle deterministically
            out.append(generate_morphosyntax_probe(rung, r_idx * 12 + s, heldout=heldout))
    return tuple(out)


def evaluate_all_morphosyntax_rungs(
    score_fn: Callable[[str, Sequence[str]], Sequence[float]],
    *,
    heldout: bool = True,
    seeds_per_rung: int = 4,
) -> Dict[str, object]:
    """Evaluate a model's candidate log-likelihood scorer across all 9 morphosyntax rungs (`25.0%` floor)."""
    battery = build_morphosyntax_battery(heldout=heldout, seeds_per_rung=seeds_per_rung)
    by_rung: Dict[str, List[bool]] = {r: [] for r in MORPH_RUNGS}
    by_axis: Dict[str, List[bool]] = {
        "gender": [],
        "number": [],
        "part_of_speech": [],
        "syntactic_role": [],
    }

    for pr in battery:
        scores = list(score_fn(pr.prompt_text, pr.choices))
        best_idx = int(max(range(len(scores)), key=scores.__getitem__))
        ok = pr.choices[best_idx] == pr.gold_text
        by_rung[pr.rung].append(ok)
        by_axis[pr.axis].append(ok)

    tot_ok = sum(sum(v) for v in by_rung.values())
    return {
        "correct": tot_ok,
        "total": len(battery),
        "accuracy": tot_ok / max(1, len(battery)),
        "chance_floor": 0.25,
        "by_axis": {
            ax: {
                "correct": sum(vals),
                "total": len(vals),
                "accuracy": sum(vals) / max(1, len(vals)),
            }
            for ax, vals in by_axis.items()
        },
        "by_rung": {
            r: {
                "correct": sum(vals),
                "total": len(vals),
                "accuracy": sum(vals) / max(1, len(vals)),
            }
            for r, vals in by_rung.items()
        },
    }


# ---------------------------------------------------------------------------
# Two-Player Menagerie Signalling Verification (`Gates 1..4`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MorphSignallingState:
    state_id: int
    scene_id: int
    feature_tag: str  # one of MORPH_FEATURE_VOCAB_8
    candidates_by_feature: Dict[str, str]
    gold_candidate: str


def verify_morphosyntax_menagerie_gates() -> Dict[str, object]:
    """Verify all 4 Menagerie admission gates on the 2-player Morphosyntax Feature Game (`Animal 16`).

    - `64` equiprobable world states (`8` disjoint scene cards x `8` target features in
      `MORPH_FEATURE_VOCAB_8` -> `H(W) = 6.00` bits).
    - `Agent0` sees ONLY the grammatical slot requirement (`feature_tag` in `MORPH_FEATURE_VOCAB_8`),
      not the scene's candidate words, and sends `k = 1` feature token (`3.00` bits < `6.00` bits).
    - `Agent1` sees a 4-candidate card (one block of `4` features: either the `4` gender/number
      referents `(feminine, masculine, singular, plural)` or the `4` POS derivations
      `(noun, verb, adjective, adverb)`) without knowing which grammatical slot was queried.
    """
    scenes: List[Dict[str, str]] = [
        {
            "feminine": "Hazel",
            "masculine": "Caleb",
            "singular": "the silver spoon",
            "plural": "the warm loaves",
            "noun": "sweetness",
            "verb": "sweeten",
            "adjective": "sweet",
            "adverb": "sweetly",
        },
        {
            "feminine": "Violet",
            "masculine": "Miles",
            "singular": "the copper compass",
            "plural": "the carved wolves",
            "noun": "darkness",
            "verb": "darken",
            "adjective": "dark",
            "adverb": "darkly",
        },
        {
            "feminine": "Ruby",
            "masculine": "Felix",
            "singular": "the glass lantern",
            "plural": "the butter knives",
            "noun": "strength",
            "verb": "strengthen",
            "adjective": "strong",
            "adverb": "strongly",
        },
        {
            "feminine": "Ada",
            "masculine": "Jude",
            "singular": "the silk ribbon",
            "plural": "the spotted calves",
            "noun": "clearness",
            "verb": "clarify",
            "adjective": "clear",
            "adverb": "clearly",
        },
        {
            "feminine": "the heroine",
            "masculine": "the hero",
            "singular": "one reindeer",
            "plural": "many reindeer",
            "noun": "quickness",
            "verb": "quicken",
            "adjective": "quick",
            "adverb": "quickly",
        },
        {
            "feminine": "the hostess",
            "masculine": "the host",
            "singular": "one salmon",
            "plural": "many salmon",
            "noun": "brightness",
            "verb": "brighten",
            "adjective": "bright",
            "adverb": "brightly",
        },
        {
            "feminine": "the princess",
            "masculine": "the prince",
            "singular": "one trout",
            "plural": "many trout",
            "noun": "softness",
            "verb": "soften",
            "adjective": "soft",
            "adverb": "softly",
        },
        {
            "feminine": "the granddaughter",
            "masculine": "the grandson",
            "singular": "one bison",
            "plural": "many bison",
            "noun": "sharpness",
            "verb": "sharpen",
            "adjective": "sharp",
            "adverb": "sharply",
        },
    ]

    states: List[MorphSignallingState] = []
    sid = 0
    for sc_idx, sc in enumerate(scenes):
        for feat in MORPH_FEATURE_VOCAB_8:
            block = (
                ("feminine", "masculine", "singular", "plural")
                if feat in ("feminine", "masculine", "singular", "plural")
                else ("noun", "verb", "adjective", "adverb")
            )
            card = {k: sc[k] for k in block}
            states.append(MorphSignallingState(sid, sc_idx, feat, card, sc[feat]))
            sid += 1

    world_entropy_bits = math.log2(len(states))  # 6.00 bits
    channel_capacity_bits = math.log2(len(MORPH_FEATURE_VOCAB_8))  # 3.00 bits

    oracle_hits = 0
    blind_listener_ev = 0.0
    lobotomized_speaker_ev = 0.0
    shortcut_first_slot_hits = 0

    for st in states:
        # Oracle: Agent0 whispers `st.feature_tag` (3.00 bits); Agent1 selects matching feature on card
        msg = st.feature_tag
        assert msg in MORPH_FEATURE_VOCAB_8
        picked = st.candidates_by_feature[msg]
        if picked == st.gold_candidate:
            oracle_hits += 1

        # Blind Listener (no message from Agent0): 4 equiprobable grammatical slots on card -> 1/4
        blind_listener_ev += 1.0 / len(st.candidates_by_feature)

        # Lobotomized Agent0 (only knows Gender/Number vs POS axis, not exact feature): 1/4 within 4-card
        lobotomized_speaker_ev += 1.0 / len(st.candidates_by_feature)

        # Shortcut baseline (always pick first entry on card, e.g. noun/feminine bias)
        first_key = next(iter(st.candidates_by_feature))
        if st.candidates_by_feature[first_key] == st.gold_candidate:
            shortcut_first_slot_hits += 1

    n = len(states)
    oracle_acc = oracle_hits / n
    blind_acc = blind_listener_ev / n
    lobot_acc = lobotomized_speaker_ev / n
    shortcut_acc = shortcut_first_slot_hits / n

    # Also verify shortcut/recency trap rate across the 36-probe heldout battery!
    battery = build_morphosyntax_battery(heldout=True, seeds_per_rung=4)
    trap_hits = sum(1 for pr in battery if pr.recency_or_lookup_trap == pr.gold_text)

    gate1_ok = world_entropy_bits > channel_capacity_bits
    gate2_ok = oracle_acc == 1.0
    gate3_ok = abs(blind_acc - 0.25) < 1e-9 and lobot_acc <= 0.25 + 1e-9
    gate4_ok = abs(shortcut_acc - 0.25) < 1e-9 and trap_hits == 0

    return {
        "num_states": n,
        "world_entropy_bits": world_entropy_bits,
        "channel_capacity_bits": channel_capacity_bits,
        "oracle_accuracy": oracle_acc,
        "blind_listener_accuracy": blind_acc,
        "lobotomized_speaker_accuracy": lobot_acc,
        "shortcut_accuracy": shortcut_acc,
        "battery_recency_trap_hits": trap_hits,
        "all_gates_passed": bool(gate1_ok and gate2_ok and gate3_ok and gate4_ok),
    }
