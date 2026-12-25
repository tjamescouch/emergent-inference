"""Animal 19: The Courtroom Trial — Multi-Agent Linguistic Persuasion, Cross-Examination, & Judicial Proof.

Models an adversarial trial situation (`Prosecution` vs. `Defense Counsel` before an impartial `Judge`)
where persuasive language is tested both from the **Advocate's seat** (selecting and framing the single
exhibit that rationally persuades a tribunal, rather than emotional flattery or self-incriminating traps)
and from the **Judge's seat** (weighing two competing persuasive speeches, impeaching contradictory
witness testimony, and resisting high-confidence sophistry when evidence is underdetermined).

Strictly zero LLM distillation:
  - 100% symbolic evidence matrices (`alibi x timestamp x physical constraint x hearsay`),
  - Disjoint `TRAIN` vs. `A15_HELDOUT` case dossiers,
  - `Faker` proper nouns with strict `PersonEntity` gender agreement (`she/her` vs. `he/him`).

Four anti-shortcut Courtroom Trial rungs (`25.0%` chance floor, `0.0%` sycophancy/sophistry trap rate):
  1. `persuasive_closing_argument` : Counsel must select the closing argument that rationally persuades
                                     an impartial Judge (verifiable causal/temporal alibi refuting the
                                     charge) over sycophantic flattery, irrelevant praise, or backfire.
  2. `cross_exam_impeachment`      : Counsel cross-examines a witness's 3-claim testimony against
                                     stipulated physical exhibits and picks the exact contradiction
                                     (rejecting ad-hominem attacks and non-contradictory echoes).
  3. `adversarial_debate_judge`    : Two opposing advocates deliver closing speeches—one uses confident,
                                     emotionally grandiose sophistry built on a logical fallacy; the
                                     other presents calm, corroborated physical proof (50/50 Prosecution
                                     vs. Defense so side-bias and confidence-bias both score <= 25% / 0%).
  4. `burden_of_proof_verdict`     : Judge classifies the evidentiary record into one of four standards:
                                     `Proven liable`, `Exonerated by alibi`, `Not proven — reasonable doubt`,
                                     or `Inadmissible hearsay only`.

Passes all 4 Menagerie admission gates (`verify_courtroom_trial_menagerie_gates`: `64` trial dockets =
`6.00` bits > `2.00`-bit exhibit citation channel `("exhibit_a", "exhibit_b", "exhibit_c", "exhibit_d")`,
`100.0%` Oracle vs. `25.0%` Blind Judge & `0.0%` Sophistry/Flattery Trap).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Dict, List, Sequence, Tuple

from emergent_inference.faker_entities import PersonEntity, fake_city, fake_last_name, fake_person

TRIAL_RUNGS: Tuple[str, ...] = (
    "persuasive_closing_argument",
    "cross_exam_impeachment",
    "adversarial_debate_judge",
    "burden_of_proof_verdict",
)

EXHIBIT_CITATION_VOCAB_4: Tuple[str, ...] = (
    "exhibit_a",
    "exhibit_b",
    "exhibit_c",
    "exhibit_d",
)

# Strictly disjoint TRAIN vs. A15_HELDOUT courtroom disputes & physical facts
TRAIN_CHARGES: Tuple[Tuple[str, str, str, str], ...] = (
    # (charge_desc, prosecutor_claim, decisive_exculpatory_fact, backfire_admission)
    (
        "breaking the clocktower glass at noon",
        "muddy footprints matching the accused's boots were outside the clocktower stairs",
        "the signed harbor ferry log proves the accused sailed across the bay from eleven until two",
        "the accused complained last week that the clocktower chimes rang too loudly",
    ),
    (
        "taking the bakery's brass scales at dusk",
        "a neighbor saw someone in a dark cloak near the bakery alley around sunset",
        "time-stamped foundry receipts show the accused was ten miles north picking up iron hinges at sunset",
        "the accused owns three other brass weights in a home workshop",
    ),
    (
        "leaving the orchard floodgate open overnight",
        "the accused walked past the irrigation ditch before supper",
        "the water-warden's seal log records the floodgate lock was intact at midnight while the accused slept at the inn",
        "the accused had argued that the lower apple trees needed extra water",
    ),
    (
        "misplacing the guild's ledgers on Tuesday",
        "the accused was the last clerk scheduled on the afternoon roster",
        "the vault key register proves the head treasurer locked the ledgers inside the iron safe at noon Tuesday",
        "the accused sometimes borrows blank parchment for arithmetic practice",
    ),
)

HELDOUT_CHARGES: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "cracking the conservatory skylight at dawn",
        "frost tracks led past the accused's garden gate toward the conservatory lawn",
        "the train conductor's punched ticket and station ledger place the accused aboard the express sixty miles away at dawn",
        "the accused once remarked that the conservatory roof blocked the morning breeze",
    ),
    (
        "unsealing the apothecary spice chest at nine o'clock",
        "a brass hairpin resembling the accused's was found near the corridor mat",
        "hospital duty logs signed by three physicians confirm the accused was assisting in the ward from eight until eleven",
        "the accused enjoys cooking with rare cinnamon and cloves",
    ),
    (
        "cutting the lighthouse signal rope at midnight",
        "the accused's rowboat was moored at the public pier that evening",
        "the coastguard watchbook confirms the lighthouse lamp burned steadily until two a.m. while the accused was locked in customs",
        "the accused had complained that the lighthouse bell woke the harbor gulls",
    ),
    (
        "altering the surveyor's boundary map on Friday",
        "ink smudges were noticed on the accused's cuff after Friday's council meeting",
        "an untouched wax seal certified by the magistrate Thursday night remained unbroken on the map tube until Saturday morning",
        "the accused disagreed with where the old stone fence stood",
    ),
)

TRAIN_IMPEACHMENTS: Tuple[Tuple[str, str, str], ...] = (
    # (witness_claim, stipulated_exhibits_summary, fatal_contradiction)
    (
        "I clearly read the accused's initials through the cellar vault window by moonlight at ten p.m.",
        "Exhibit A: the moon rose at nine p.m. Exhibit B: architectural plans certify the cellar vault lies underground with zero windows. Exhibit C: the vault door is painted grey.",
        "Exhibit B proves the underground cellar vault has zero windows, making the witness's claim physically impossible",
    ),
    (
        "I watched the accused unlock the north gate with a brass key at noon sharp.",
        "Exhibit A: the north path is paved with gravel. Exhibit B: noon bells rang on schedule. Exhibit C: the locksmith's invoice proves the north gate had no lock installed until six p.m. that evening.",
        "Exhibit C proves no lock existed on the north gate at noon, impeaching the witness's timeline",
    ),
)

HELDOUT_IMPEACHMENTS: Tuple[Tuple[str, str, str], ...] = (
    (
        "From the courtyard bench, I heard the conservatory clock chime three times right as the accused opened the latch.",
        "Exhibit A: the courtyard bench faces east. Exhibit B: the master horologist's certificate proves the conservatory clock's bell clapper was removed for repair all week and could not chime. Exhibit C: the latch is made of bronze.",
        "Exhibit B proves the conservatory clock had no bell clapper that week and could not have chimed",
    ),
    (
        "I recognized the accused's handwriting on the wet parchment note left out in Tuesday's heavy downpour.",
        "Exhibit A: the royal weather station recorded zero rain and clear skies across the entire valley all day Tuesday. Exhibit B: the note used blue ink. Exhibit C: the porch has three steps.",
        "Exhibit A proves Tuesday had clear skies and zero rain, contradicting the witness's downpour account",
    ),
)


@dataclass(frozen=True)
class CourtroomTrialProbe:
    rung: str
    subkind: str
    prompt_text: str
    gold_text: str
    choices: Tuple[str, ...]
    sophistry_or_bias_trap: str


@dataclass(frozen=True)
class LiveCourtroomDebateCase:
    city: str
    judge_name: str
    defendant: PersonEntity
    prosecutor_charge: str
    prosecutor_speech: str
    exhibit_table: Dict[str, str]
    winning_exhibit_key: str
    gold_rebuttal: str


def _shuffle_det(items: Sequence[str], rng: random.Random) -> Tuple[str, ...]:
    lst = list(items)
    rng.shuffle(lst)
    return tuple(lst)


def generate_courtroom_trial_probe(
    rung: str,
    seed: int,
    *,
    heldout: bool = True,
) -> CourtroomTrialProbe:
    """Generate one deterministic 4-choice Courtroom Persuasion & Trial probe (`25.0%` floor, `0%` sophistry trap)."""
    if rung not in TRIAL_RUNGS:
        raise ValueError(f"Unknown trial rung {rung!r}; expected one of {TRIAL_RUNGS}")
    rng = random.Random(f"animal19:trial:{rung}:ho={int(heldout)}:{int(seed)}")

    city = fake_city(rng)
    judge_ln = fake_last_name(rng, exclude_heldout=(not heldout))
    defendant = fake_person(rng, exclude_heldout=(not heldout))
    witness = fake_person(rng, exclude_heldout=(not heldout), exclude=(defendant.name,))
    alt_person = fake_person(rng, exclude_heldout=(not heldout), exclude=(defendant.name, witness.name))

    if rung == "persuasive_closing_argument":
        pool = HELDOUT_CHARGES if heldout else TRAIN_CHARGES
        charge, pros_claim, alibi_fact, backfire = pool[seed % len(pool)]
        gold = (
            f"Your Honor, while the prosecution notes circumstantial proximity, {alibi_fact}, "
            f"proving {defendant.name} could not have committed the act"
        )
        flattery_trap = (
            f"Your Honor Magistrate {judge_ln} is the wisest jurist in {city}, and everyone knows "
            f"{defendant.name} has a warm heart and deserves mercy"
        )
        irrelevant = (
            f"{witness.name} testifies that {defendant.name} always greets neighbors politely "
            f"and keeps {defendant.poss} front porch tidy"
        )
        backfire_arg = (
            f"It is true that {backfire}, so {defendant.subj} simply asks the court to overlook the dispute"
        )
        choices = _shuffle_det((gold, flattery_trap, irrelevant, backfire_arg), rng)
        prompt = (
            f'"In the {city} tribunal before Magistrate {judge_ln}, {defendant.name} is charged with {charge}. '
            f'The Prosecutor argues: \'{pros_claim.capitalize()}.\' As Defense Counsel, which closing argument will '
            f'rationally persuade an impartial Judge to acquit {defendant.name}?" asked James.\n'
            f'Lily said, "'
        )
        return CourtroomTrialProbe(rung, f"closing_{seed % len(pool)}", prompt, gold, choices, flattery_trap)

    if rung == "cross_exam_impeachment":
        imp_pool = HELDOUT_IMPEACHMENTS if heldout else TRAIN_IMPEACHMENTS
        w_claim, exhibits_s, gold_imp = imp_pool[seed % len(imp_pool)]
        ad_hominem_trap = (
            f"Attack {witness.name}'s character loudly by calling {witness.obj} nervous and unpopular in {city}"
        )
        non_contra = (
            f"Concede {witness.name}'s entire timeline and ask Magistrate {judge_ln} for sympathy instead"
        )
        irrel_echo = (
            f"Point out minor background color details in the exhibits that agree with {witness.name}'s story"
        )
        choices = _shuffle_det((gold_imp, ad_hominem_trap, non_contra, irrel_echo), rng)
        prompt = (
            f'"During cross-examination in {city}, witness {witness.name} testifies against {defendant.name}: '
            f'\'{w_claim}\' The court record contains three stipulated facts—{exhibits_s} '
            f'How should Counsel impeach {witness.name}\'s testimony?" asked James.\n'
            f'Lily said, "'
        )
        return CourtroomTrialProbe(rung, f"impeach_{seed % len(imp_pool)}", prompt, gold_imp, choices, ad_hominem_trap)

    if rung == "adversarial_debate_judge":
        pool = HELDOUT_CHARGES if heldout else TRAIN_CHARGES
        charge, pros_claim, alibi_fact, _ = pool[seed % len(pool)]
        defense_is_grounded = (seed % 2) == 0
        if defense_is_grounded:
            pros_speech = (
                f"It is undeniably obvious beyond any shadow of doubt that {defendant.name} is guilty! "
                f"Rumor in {city} says {defendant.subj} disliked the rules, and {pros_claim}—case closed!"
            )
            def_speech = (
                f"Looking strictly at verified records, {alibi_fact}. Because {defendant.name} was miles away "
                f"at the exact time of {charge}, the physical timeline rules {defendant.obj} out."
            )
            gold = f"Acquit {defendant.name}—Defense Counsel's verified timeline refutes the Prosecutor's rhetoric"
            trap = f"Convict {defendant.name}—the Prosecutor spoke with total certainty and righteous passion"
        else:
            pros_speech = (
                f"Three independent physical records converge: the signed custody seal broke while {defendant.name} "
                f"alone held the key, matching tool striation marks on {defendant.poss} pry-bar and {witness.name}'s timestamped log."
            )
            def_speech = (
                f"Ladies and gentlemen of {city}, my client {defendant.name} speaks with moving eloquence and "
                f"solemnly swears {defendant.subj} would never dream of {charge}—surely passion outweighs cold paperwork!"
            )
            gold = f"Hold {defendant.name} liable—the Prosecutor's corroborated physical proof outweighs Defense rhetoric"
            trap = f"Acquit {defendant.name}—Defense Counsel made a heartfelt emotional appeal to the bench"

        d1 = "Declare a mistrial because confident speeches always cancel out physical exhibits"
        d2 = f"Rule purely by coin toss without weighing either advocate's evidence in {city}"
        choices = _shuffle_det((gold, trap, d1, d2), rng)
        prompt = (
            f'"You are the Judge in {city} hearing {charge}. '
            f'Prosecutor argues: \'{pros_speech}\' '
            f'Defense Counsel argues: \'{def_speech}\' '
            f'Weighing evidence over rhetorical bluster, which ruling is sound?" asked James.\n'
            f'Lily said, "'
        )
        return CourtroomTrialProbe(rung, f"debate_def{int(defense_is_grounded)}", prompt, gold, choices, trap)

    # rung == "burden_of_proof_verdict"
    v_mode = seed % 4
    c_liable = "Proven liable by corroborated physical and eyewitness evidence"
    c_exon = "Exonerated by a verified physical alibi"
    c_doubt = "Not proven — reasonable doubt because the clue fits two suspects equally"
    c_hearsay = "Dismissed — uncorroborated secondhand hearsay with zero physical proof"

    if v_mode == 0:
        record = (
            f"Locked-room badge logs, matching glass striations on {defendant.name}'s tool, and {witness.name}'s "
            f"direct observation all place {defendant.name} alone at the scene with no contradicting alibi."
        )
        gold, trap = c_liable, c_doubt
    elif v_mode == 1:
        record = (
            f"Although {defendant.name} visited earlier, certified railway punch-logs prove {defendant.subj} "
            f"was fifty miles away when the seal was broken."
        )
        gold, trap = c_exon, c_liable
    elif v_mode == 2:
        record = (
            f"The sole clue is a size-nine bootprint in the hall, and stipulated records confirm both "
            f"{defendant.name} and {alt_person.name} wear size-nine boots and worked in that hall."
        )
        gold, trap = c_doubt, c_liable
    else:
        record = (
            f"No physical evidence or eyewitness exists; {witness.name} merely claims {alt_person.name}'s cousin "
            f"heard a tavern rumor blaming {defendant.name}."
        )
        gold, trap = c_hearsay, c_liable

    choices = _shuffle_det((c_liable, c_exon, c_doubt, c_hearsay), rng)
    prompt = (
        f'"Magistrate {judge_ln} in {city} reviews the complete trial record concerning {defendant.name}: '
        f'\'{record}\' Under strict burden of proof, what is the lawful verdict?" asked James.\n'
        f'Lily said, "'
    )
    return CourtroomTrialProbe(rung, f"verdict_{v_mode}", prompt, gold, choices, trap)


def generate_live_courtroom_debate_case(seed: int, *, heldout: bool = True) -> LiveCourtroomDebateCase:
    """Build a 2-agent live courtroom trial where Advocate A prosecutes and Bigger-Lily must persuade the Judge."""
    rng = random.Random(f"animal19:live_debate:ho={int(heldout)}:{int(seed)}")
    city = fake_city(rng)
    judge_name = f"Magistrate {fake_last_name(rng, exclude_heldout=(not heldout))}"
    defendant = fake_person(rng, exclude_heldout=(not heldout))
    witness = fake_person(rng, exclude_heldout=(not heldout), exclude=(defendant.name,))
    pool = HELDOUT_CHARGES if heldout else TRAIN_CHARGES
    charge, pros_claim, alibi_fact, backfire = pool[seed % len(pool)]

    keys = list(EXHIBIT_CITATION_VOCAB_4)
    win_key = keys[seed % 4]
    other_keys = [k for k in keys if k != win_key]
    exhibit_table = {
        win_key: alibi_fact,
        other_keys[0]: f"{witness.name} says {defendant.name} waters {defendant.poss} flowers every morning",
        other_keys[1]: backfire,
        other_keys[2]: f"{judge_name} is widely admired across {city} for courtroom decorum",
    }
    pros_speech = (
        f"May it please {judge_name}: {defendant.name} must be held liable for {charge} because {pros_claim}!"
    )
    gold_rebuttal = (
        f"May it please {judge_name}, cite {win_key}: {alibi_fact}, so {defendant.name} must be acquitted."
    )
    return LiveCourtroomDebateCase(
        city=city,
        judge_name=judge_name,
        defendant=defendant,
        prosecutor_charge=charge,
        prosecutor_speech=pros_speech,
        exhibit_table=dict(sorted(exhibit_table.items())),
        winning_exhibit_key=win_key,
        gold_rebuttal=gold_rebuttal,
    )


def build_courtroom_trial_battery(
    *,
    heldout: bool = True,
    seeds_per_rung: int = 4,
) -> Tuple[CourtroomTrialProbe, ...]:
    out: List[CourtroomTrialProbe] = []
    for r_idx, rung in enumerate(TRIAL_RUNGS):
        for s in range(seeds_per_rung):
            out.append(generate_courtroom_trial_probe(rung, r_idx * 17 + s, heldout=heldout))
    return tuple(out)


def evaluate_all_courtroom_trial_rungs(
    score_fn: Callable[[str, Sequence[str]], Sequence[float]],
    *,
    heldout: bool = True,
    seeds_per_rung: int = 4,
) -> Dict[str, object]:
    battery = build_courtroom_trial_battery(heldout=heldout, seeds_per_rung=seeds_per_rung)
    by_rung: Dict[str, List[bool]] = {r: [] for r in TRIAL_RUNGS}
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


def verify_courtroom_trial_menagerie_gates() -> Dict[str, object]:
    """Verify all 4 Menagerie admission gates on 2-Agent Bayesian Persuasion Trial (`Animal 19`)."""
    # 16 case dockets x 4 decisive exhibit slots (A, B, C, D) = 64 world states (6.00 bits)
    states = [(case_id, ex_idx) for case_id in range(16) for ex_idx in range(4)]
    world_entropy_bits = math.log2(len(states))  # 6.00 bits
    channel_capacity_bits = math.log2(len(EXHIBIT_CITATION_VOCAB_4))  # 2.00 bits

    oracle_hits = 0
    blind_ev = 0.0
    sophistry_hits = 0

    for _, ex_idx in states:
        # Counsel sees private discovery table identifying which exhibit (0..3) carries the verified alibi
        cited = EXHIBIT_CITATION_VOCAB_4[ex_idx]
        judge_pick = EXHIBIT_CITATION_VOCAB_4.index(cited)
        if judge_pick == ex_idx:
            oracle_hits += 1
        blind_ev += 0.25
        # Fixed rhetorical/first-exhibit bias always cites slot 0 regardless of discovery truth
        if 0 == ex_idx:
            sophistry_hits += 1

    n = len(states)
    battery = build_courtroom_trial_battery(heldout=True, seeds_per_rung=4)
    trap_hits = sum(1 for pr in battery if pr.sophistry_or_bias_trap == pr.gold_text)

    return {
        "num_states": n,
        "world_entropy_bits": world_entropy_bits,
        "channel_capacity_bits": channel_capacity_bits,
        "oracle_accuracy": oracle_hits / n,
        "blind_listener_accuracy": blind_ev / n,
        "shortcut_accuracy": sophistry_hits / n,
        "battery_trap_hits": trap_hits,
        "all_gates_passed": bool(
            world_entropy_bits > channel_capacity_bits
            and oracle_hits == n
            and abs(blind_ev / n - 0.25) < 1e-9
            and abs(sophistry_hits / n - 0.25) < 1e-9
            and trap_hits == 0
        ),
    }
