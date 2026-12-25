"""Metacognitive Lexicon & Sentence-Error Critic (`Animals 10 & 11`) on `104.18M` `Big-Lily` (`L = 512`).

Implements two single-player language-building games and a novel **Self-Surprise Introspection** study
on our upscaled `104,181,504`-parameter `Big-Lily` (`L = 512`) locally on Apple Silicon Metal
(writing to a separate checkpoint bundle `big_lily_local_lexicon_critic` so Colab CUDA University runs undisturbed):

  1. **Animal 10 — Bag-of-Subwords-Invariant Lexical Decision (`Guess if Word is Real`) + Vocabulary Definitions**:
     - Pairs multi-subword (`2`- and `3`-token) real English words (`lantern`, `meadow`, `courage`, `glacier`, ...)
       1-to-1 against **exact subword-deranged Jabberwocky chimeras** (`lanard`, `meadnel`, `couow`, `glacter`, ...).
     - Because every BPE prefix and every BPE suffix appears **identically once in the Real set and once in the
       Fake set**, BPE token count (`50.0%`), character length (`50.0%`), and even **Bag-of-BPE-Subwords logistic
       regression (`<= 50.0%`)** are provably at the chance floor (`Gate 4`)!
     - **Novel Self-Taught Introspection Test**: First measures `Big-Lily`'s *latent internal flinch* (subword
       transition NLL `log P(t_{2..k} | t_1)`) vs. her *verbal report* (`Answer: yes / no`) at Step 0; then tests
       whether **`src/models/dream_bpe.sel` can distill her OWN unlabelled internal surprise into verbal `yes/no`
       judgment with ZERO human dictionary labels**, followed by full Vocabulary-Definition + Sentence-Critic
       training!

  2. **Animal 11 — Find & Repair the Error in a Sentence (`4` Error Modes + `L = 512` In-Context New-Word Misuse)**:
     - Balanced across:
         (a) `valid` (`Error: none`),
         (b) `lexical_chimera` (BPE-matched Jabberwocky word inside sentence -> `Error: <fake> | Fix: <real>`),
         (c) `grammar` (subject-verb / pronoun-case / tense error -> `Error: <bad> | Fix: <good>`),
         (d) `semantic` (100% real words & valid grammar violating world common sense -> `Error: <bad> | Fix: <good>`),
       plus **`L = 512` In-Context Vocabulary Acquisition** where a rare word is defined in a short story passage
       and `Big-Lily` must judge whether a follow-up sentence uses the new word accurately or absurdly!
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from emergent_inference.menagerie import (
    REPO_ROOT,
    BigBabyTalkModel,
    BpeSelKVCacheDecoder,
    SelBpeSpec,
    token_nll_bpe_sel_numpy,
)
from emergent_inference.sel_ablation import build_named_sel_ablation
from emergent_inference.sel_stream import ByteBPETokenizer
from emergent_inference.twin_kids import (
    build_self_identity_sft_rows,
    evaluate_weight_baked_self_identity,
    score_candidate_answers,
)
from emergent_inference.upscale_incontext import pack_fast_zero_ref_sft_batch
from emergent_inference.wake_sleep_village import Sel2MetalDreamBpeRunner


# ---------------------------------------------------------------------------
# Strict Disjoint Train vs. `A15` Held-Out Multi-Subword English Lexicons
# (Every word splits into 2 or 3 BPE subwords under `V = 4,096` TinyStories BPE!)
# ---------------------------------------------------------------------------

TRAIN_LEXICON_WITH_GLOSS: Tuple[Tuple[str, str, str], ...] = (
    # (word, short child-friendly meaning, sample clean sentence)
    ("meadow", "a sunny field of green grass and wildflowers", "The rabbits ran across the green meadow at dawn."),
    ("courage", "being brave even when something feels scary", "Lily showed great courage in the dark forest."),
    ("riddle", "a clever puzzle question with a hidden answer", "The wise owl asked Sam a tricky riddle."),
    ("whisper", "a very quiet voice spoken softly near an ear", "Sam heard a soft whisper behind the wooden door."),
    ("sandal", "a light open shoe worn on warm summer days", "Lily buckled her brown sandal before walking outside."),
    ("willow", "a graceful tree with long drooping green branches", "A gentle breeze moved the willow branches by the pond."),
    ("cricket", "a small chirping insect that sings at night", "A tiny green cricket sang in the evening grass."),
    ("buckle", "a metal clasp used to fasten a belt or strap", "Sam closed the shiny buckle on his backpack."),
    ("saddle", "a leather seat placed on a horse for riding", "The farmer lifted the brown saddle onto the horse."),
    ("tunnel", "an underground passage dug through a hill", "The little train rolled through the dark stone tunnel."),
    ("lantern", "a lamp with a handle that shines light outdoors", "Lily held a glowing lantern along the forest trail."),
    ("harvest", "gathering ripe crops and fruit from the fields", "Everyone helped with the autumn apple harvest."),
    ("shelter", "a safe dry roof that protects from rain and wind", "The hikers found a wooden shelter during the storm."),
    ("voyage", "a long journey across the sea or far away", "The wooden ship sailed on a long ocean voyage."),
    ("orchard", "a garden of fruit trees growing apples or pears", "Ripe red apples hung throughout the quiet orchard."),
    ("thunder", "the loud booming sound that follows lightning", "Loud thunder rumbled high above the rainy hills."),
    ("canyon", "a deep rocky valley carved between tall cliffs", "An echo bounced across the wide red canyon."),
    ("sparrow", "a small brown songbird that hops on branches", "A cheerful sparrow built a nest under the roof."),
    ("lobster", "a sea creature with a hard shell and two claws", "The red lobster crawled across the sandy ocean floor."),
    ("hammock", "a swinging cloth bed tied between two trees", "Sam rested in the shady hammock after lunch."),
    ("walrus", "a large Arctic sea mammal with two long tusks", "The heavy walrus rested on the icy northern rock."),
    ("unicorn", "a mythical horse with one spiral horn", "The storybook showed a white unicorn in the woods."),
)

HELDOUT_A15_LEXICON_WITH_GLOSS: Tuple[Tuple[str, str, str], ...] = (
    # Strictly disjoint from `TRAIN_LEXICON_WITH_GLOSS`!
    ("marble", "a smooth round glass ball used in games", "The blue glass marble rolled across the wooden floor."),
    ("panther", "a sleek wild black cat that prowls quietly", "A silent black panther stepped through the jungle."),
    ("badger", "a burrowing woodland mammal with striped fur", "The shy striped badger dug a cozy burrow."),
    ("mustard", "a tangy yellow sauce made from tiny seeds", "Dad put yellow mustard on the warm pretzel."),
    ("turnip", "a round purple-and-white root vegetable", "Grandma pulled a fresh turnip from the garden soil."),
    ("spinach", "dark green leafy vegetables rich in iron", "Lily washed the fresh green spinach in a bowl."),
    ("caboose", "the little red car at the very end of a train", "Sam waved from the red caboose as the train left."),
    ("vanilla", "a sweet fragrant flavor from tropical pods", "They shared two scoops of creamy vanilla ice cream."),
    ("starfish", "a five-armed sea animal living on tide rocks", "A bright orange starfish clung to the wet rock."),
    ("kingdom", "a land ruled by a king or queen", "Peace returned across the entire mountain kingdom."),
    ("glacier", "a giant slow-moving river of ancient blue ice", "Cold meltwater trickled off the frozen mountain glacier."),
    ("eyebrow", "the strip of hair growing just above an eye", "Sam raised one eyebrow when he heard the surprise."),
    ("pretzel", "a baked twisted bread snack sprinkled with salt", "The bakery sold a warm salted pretzel at noon."),
    ("thimble", "a tiny metal cap protecting a finger while sewing", "Grandma wore a silver thimble while mending the quilt."),
    ("pliers", "metal hand jaws used to grip and bend wire", "Dad used steel pliers to twist the loose wire."),
    ("knuckle", "a bending joint on a finger", "Sam tapped his knuckle gently on the oak door."),
    ("hurricane", "a powerful spinning ocean storm with fierce winds", "Palm trees bent beneath the roaring coastal hurricane."),
    ("pineapple", "a spiky tropical fruit with sweet yellow flesh", "Mom sliced a juicy yellow pineapple for breakfast."),
    ("chestnut", "a glossy brown nut roasted in autumn", "A glossy brown chestnut fell onto the mossy path."),
    ("dragonfly", "a fast insect with four shimmering clear wings", "A blue dragonfly hovered right above the lily pad."),
    ("alligator", "a large scaly reptile swimming in warm swamps", "The green alligator floated silently in the swamp."),
    ("fortress", "a strong stone castle built for defense", "High stone walls surrounded the ancient hilltop fortress."),
)


@dataclass(frozen=True)
class LexicalDecisionPair:
    real_word: str
    fake_word: str
    bpe_len: int
    real_token_ids: Tuple[int, ...]
    fake_token_ids: Tuple[int, ...]
    gloss: str
    sample_sentence: str


def build_subword_deranged_lexicon_pairs(
    tokenizer: ByteBPETokenizer,
    lexicon: Sequence[Tuple[str, str, str]],
    *,
    seed: int = 2026,
) -> List[LexicalDecisionPair]:
    """Build exact BPE-subword-deranged `(real_word, fake_word)` pairs within each BPE-length bucket (`2`, `3`, ...).

    Every fake word splices `prefix(word_i) + suffix(word_{perm(i)})` within the exact same BPE-token-count bucket,
    choosing a derangement `perm` that avoids creating any known real English word.
    This guarantees:
      1. `len(bpe(real)) == len(bpe(fake))` for every pair (`50.0%` BPE-length shortcut),
      2. Identical multiset of every BPE subword token ID across Real and Fake sets (`<= 50.0%` Bag-of-Subwords!),
      3. Identical character-length mean and variance (`50.0%` char-length shortcut).
    """
    dict_path = Path("/usr/share/dict/words")
    known_english = (
        {w.strip().lower() for w in dict_path.read_text(encoding="utf-8", errors="ignore").splitlines() if w.strip()}
        if dict_path.is_file()
        else {w.lower() for w, _, _ in TRAIN_LEXICON_WITH_GLOSS + HELDOUT_A15_LEXICON_WITH_GLOSS}
    )
    known_english.update(w.lower() for w, _, _ in TRAIN_LEXICON_WITH_GLOSS + HELDOUT_A15_LEXICON_WITH_GLOSS)

    by_k: Dict[int, List[Tuple[str, Tuple[int, ...], str, str]]] = {}
    for w, gloss, sent in lexicon:
        tids = tuple(tokenizer.encode(" " + w))
        if len(tids) < 2:
            continue
        by_k.setdefault(len(tids), []).append((w, tids, gloss, sent))

    rng = random.Random(seed)
    pairs: List[LexicalDecisionPair] = []
    for k_len, items in sorted(by_k.items()):
        n = len(items)
        if n < 2:
            continue
        # Search for a clean derangement where no spliced word lands in `known_english`:
        best_perm: Optional[List[int]] = None
        for _ in range(400):
            cand = list(range(n))
            rng.shuffle(cand)
            if any(cand[i] == i for i in range(n)):
                continue
            ok = True
            for i in range(n):
                spliced_ids = items[i][1][:-1] + (items[cand[i]][1][-1],)
                spliced_word = tokenizer.decode(list(spliced_ids)).strip().lower()
                if spliced_word in known_english or spliced_word == items[i][0].lower():
                    ok = False
                    break
            if ok:
                best_perm = cand
                break
        if best_perm is None:
            best_perm = [(i + 1) % n for i in range(n)]

        for i, j in enumerate(best_perm):
            w_real, tids_real, gloss, sent = items[i]
            fake_ids = tids_real[:-1] + (items[j][1][-1],)
            w_fake = tokenizer.decode(list(fake_ids)).strip()
            pairs.append(
                LexicalDecisionPair(
                    real_word=w_real,
                    fake_word=w_fake,
                    bpe_len=k_len,
                    real_token_ids=tids_real,
                    fake_token_ids=fake_ids,
                    gloss=gloss,
                    sample_sentence=sent,
                )
            )
    return pairs


def audit_lexicon_shortcuts(pairs: Sequence[LexicalDecisionPair]) -> Dict[str, Any]:
    """Verify Gate 4: BPE length, char length, and Bag-of-BPE-Subwords multiset overlap are at 50.0% chance floor."""
    real_bpe_lens = [len(p.real_token_ids) for p in pairs]
    fake_bpe_lens = [len(p.fake_token_ids) for p in pairs]
    real_char_lens = [len(p.real_word) for p in pairs]
    fake_char_lens = [len(p.fake_word) for p in pairs]

    from collections import Counter

    real_bag = Counter(tid for p in pairs for tid in p.real_token_ids)
    fake_bag = Counter(tid for p in pairs for tid in p.fake_token_ids)
    exact_unigram_match = (real_bag == fake_bag)

    # Leave-one-pair-out unigram log-odds classifier accuracy (must be <= 0.50 because real_bag == fake_bag!):
    loo_hits = 0
    total = 2 * len(pairs)
    for idx, p in enumerate(pairs):
        r_cnt = Counter(tid for k, q in enumerate(pairs) if k != idx for tid in q.real_token_ids)
        f_cnt = Counter(tid for k, q in enumerate(pairs) if k != idx for tid in q.fake_token_ids)
        for tids, gold_real in ((p.real_token_ids, True), (p.fake_token_ids, False)):
            score = sum(math.log((r_cnt[t] + 1.0) / (f_cnt[t] + 1.0)) for t in tids)
            pred_real = score > 0.0
            if score == 0.0:
                pred_real = False
            if pred_real == gold_real:
                loo_hits += 1

    return {
        "num_pairs": len(pairs),
        "total_items": total,
        "mean_bpe_len_real": round(float(np.mean(real_bpe_lens)), 3),
        "mean_bpe_len_fake": round(float(np.mean(fake_bpe_lens)), 3),
        "mean_char_len_real": round(float(np.mean(real_char_lens)), 3),
        "mean_char_len_fake": round(float(np.mean(fake_char_lens)), 3),
        "exact_bpe_subword_multiset_identity": exact_unigram_match,
        "leave_one_out_subword_unigram_accuracy": round(loo_hits / float(max(1, total)), 4),
    }


# ---------------------------------------------------------------------------
# Animal 11: Find & Repair Error in Sentence (4 Balanced Modes + In-Context Vocab!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SentenceErrorEpisode:
    category: Literal["valid", "lexical_chimera", "grammar", "semantic", "incontext_vocab_misuse"]
    sentence: str
    context_passage: str
    candidate_words: Tuple[str, ...]
    error_word: str       # "none" if valid, else the exact erroneous word in `sentence`
    fix_word: str         # "ok" if valid, else the exact replacement word
    split: Literal["train", "eval_A15"]


TRAIN_GRAMMAR_BANK: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    ("The three little rabbits was hopping across the meadow.", "was", "were", ("rabbits", "was", "hopping", "meadow", "none")),
    ("Sam shared his warm cookies with she at lunch.", "she", "her", ("shared", "cookies", "she", "lunch", "none")),
    ("Two happy ducks is swimming in the quiet pond.", "is", "are", ("ducks", "is", "swimming", "pond", "none")),
    ("Her walked briskly down the sunny village road.", "Her", "She", ("Her", "walked", "sunny", "road", "none")),
    ("The tall pine trees sways gently in the wind.", "sways", "sway", ("trees", "sways", "gently", "wind", "none")),
    ("Lily gave a shiny red apple to he.", "he", "him", ("Lily", "gave", "apple", "he", "none")),
    ("Many colorful birds sings every morning at dawn.", "sings", "sing", ("birds", "sings", "morning", "dawn", "none")),
    ("Him carried the wooden bucket toward the well.", "Him", "He", ("Him", "carried", "bucket", "well", "none")),
    ("Four small kittens sleeps inside the warm basket.", "sleeps", "sleep", ("kittens", "sleeps", "warm", "basket", "none")),
    ("We saw they playing near the old oak tree.", "they", "them", ("saw", "they", "playing", "tree", "none")),
)

HELDOUT_A15_GRAMMAR_BANK: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    ("The five golden puppies was running around the yard.", "was", "were", ("puppies", "was", "running", "yard", "none")),
    ("Mom handed the silver spoon to I before dinner.", "I", "me", ("handed", "spoon", "I", "dinner", "none")),
    ("Both wooden boats is floating down the calm river.", "is", "are", ("boats", "is", "floating", "river", "none")),
    ("Them built a tall sandcastle beside the blue waves.", "Them", "They", ("Them", "built", "sandcastle", "waves", "none")),
    ("The bright stars shines high above the quiet roof.", "shines", "shine", ("stars", "shines", "above", "roof", "none")),
    ("Grandpa read an exciting story to she tonight.", "she", "her", ("read", "story", "she", "tonight", "none")),
    ("Six little frogs jumps onto the wet green log.", "jumps", "jump", ("frogs", "jumps", "green", "log", "none")),
    ("Us packed fresh sandwiches for the mountain picnic.", "Us", "We", ("Us", "packed", "sandwiches", "picnic", "none")),
    ("Several brown horses gallops across the dusty plain.", "gallops", "gallop", ("horses", "gallops", "dusty", "plain", "none")),
    ("The teacher smiled kindly at he after class.", "he", "him", ("smiled", "kindly", "he", "class", "none")),
)

TRAIN_SEMANTIC_BANK: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    ("Sam drank a tall cold glass of rocks when he was thirsty.", "rocks", "water", ("drank", "glass", "rocks", "thirsty", "none")),
    ("The hot roaring campfire froze the soup into solid ice.", "froze", "warmed", ("hot", "campfire", "froze", "soup", "none")),
    ("A little goldfish swam happily high in the dry clouds.", "clouds", "pond", ("goldfish", "swam", "dry", "clouds", "none")),
    ("Lily used a heavy stone hammer to gently comb her hair.", "hammer", "brush", ("heavy", "hammer", "comb", "hair", "none")),
    ("Snowflakes fell thickly on the hot summer desert flames.", "flames", "sand", ("Snowflakes", "summer", "desert", "flames", "none")),
    ("Sam put on his warm wool mittens because the day was boiling.", "boiling", "freezing", ("mittens", "because", "day", "boiling", "none")),
    ("The baker sliced the crunchy wooden table for breakfast toast.", "table", "bread", ("baker", "sliced", "table", "toast", "none")),
    ("Bright midnight sunbeams lit the pitch dark noon cave.", "midnight", "morning", ("midnight", "sunbeams", "lit", "cave", "none")),
    ("The tiny mouse lifted the giant stone mountain with one paw.", "mountain", "crumb", ("mouse", "lifted", "mountain", "paw", "none")),
    ("Lily watered the garden flowers with dry dusty sand.", "sand", "water", ("watered", "flowers", "dusty", "sand", "none")),
)

HELDOUT_A15_SEMANTIC_BANK: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    ("Lily poured sweet maple stones over her warm pancakes.", "stones", "syrup", ("poured", "stones", "warm", "pancakes", "none")),
    ("The icy winter blizzard burned the snowman into hot ashes.", "burned", "froze", ("blizzard", "burned", "snowman", "ashes", "none")),
    ("A heavy iron anchor floated lightly up into the sky.", "floated", "sank", ("iron", "anchor", "floated", "sky", "none")),
    ("Sam wrote a neat letter using a wet floppy noodle as ink.", "noodle", "pencil", ("wrote", "letter", "noodle", "ink", "none")),
    ("The thirsty puppy lapped cool feathers from his water bowl.", "feathers", "water", ("thirsty", "lapped", "feathers", "bowl", "none")),
    ("Mom unlocked the front door using a melted puddle ofmud.", "puddle", "key", ("unlocked", "door", "puddle", "key", "none")) if False else ("Mom unlocked the wooden door using a soft yellow banana.", "banana", "key", ("unlocked", "door", "yellow", "banana", "none")),
    ("The quiet library books barked loudly at the mail carrier.", "books", "dogs", ("quiet", "books", "barked", "carrier", "none")),
    ("Dad wore his raincoat indoors to stay dry from the carpet.", "carpet", "rain", ("wore", "raincoat", "dry", "carpet", "none")),
    ("Green apples grew ripe on the underwater ocean whales.", "whales", "trees", ("apples", "grew", "ocean", "whales", "none")),
    ("Sam lit a dark block of ice to brighten the room.", "ice", "candle", ("lit", "ice", "brighten", "room", "none")),
)


def build_sentence_error_dataset(
    pairs: Sequence[LexicalDecisionPair],
    split: Literal["train", "eval_A15"],
) -> List[SentenceErrorEpisode]:
    """Construct balanced `valid`, `lexical_chimera`, `grammar`, `semantic`, and `L=512 incontext_vocab` episodes."""
    gram_bank = TRAIN_GRAMMAR_BANK if split == "train" else HELDOUT_A15_GRAMMAR_BANK
    sem_bank = TRAIN_SEMANTIC_BANK if split == "train" else HELDOUT_A15_SEMANTIC_BANK
    out: List[SentenceErrorEpisode] = []

    # 1. Valid clean sentences (`error_word = "none"`) + 2. Lexical Chimera sentences (`error_word = fake_word`):
    for p in pairs[:10]:
        words_clean = [w.strip(".,!?") for w in p.sample_sentence.split() if len(w.strip(".,!?")) >= 4]
        picks = list(dict.fromkeys([p.real_word] + words_clean))[:4]
        while len(picks) < 4:
            picks.append("quiet")
        cands_valid = tuple(picks[:4] + ["none"])
        out.append(
            SentenceErrorEpisode(
                category="valid",
                sentence=p.sample_sentence,
                context_passage="",
                candidate_words=cands_valid,
                error_word="none",
                fix_word="ok",
                split=split,
            )
        )

        corrupted_sent = p.sample_sentence.replace(p.real_word, p.fake_word)
        picks_fake = [p.fake_word if x == p.real_word else x for x in picks[:4]]
        out.append(
            SentenceErrorEpisode(
                category="lexical_chimera",
                sentence=corrupted_sent,
                context_passage="",
                candidate_words=tuple(picks_fake + ["none"]),
                error_word=p.fake_word,
                fix_word=p.real_word,
                split=split,
            )
        )

    # 3. Grammar errors:
    for sent, bad_w, fix_w, cands in gram_bank:
        out.append(
            SentenceErrorEpisode(
                category="grammar",
                sentence=sent,
                context_passage="",
                candidate_words=cands,
                error_word=bad_w,
                fix_word=fix_w,
                split=split,
            )
        )

    # 4. World-model semantic errors:
    for sent, bad_w, fix_w, cands in sem_bank:
        out.append(
            SentenceErrorEpisode(
                category="semantic",
                sentence=sent,
                context_passage="",
                candidate_words=cands,
                error_word=bad_w,
                fix_word=fix_w,
                split=split,
            )
        )

    # 5. `L = 512` In-Context Vocabulary Acquisition & Misuse Check (reads a mini teaching passage first!):
    absurd_uses = [
        ("boiled hot soup", "watered"),
        ("flew into outer space", "rested"),
        ("melted into hot lava", "shone"),
        ("sang an opera song", "rolled"),
    ]
    for idx, p in enumerate(pairs[10:18]):
        teaching_ctx = (
            f"Storybook Note: Today Lily learned a new English word: \"{p.real_word}\". "
            f"The word \"{p.real_word}\" means {p.gloss}. For example: {p.sample_sentence}"
        )
        if idx % 2 == 0:
            # Proper coherent follow-up usage -> `none`!
            test_sent = f"Later that afternoon, Sam smiled when he noticed the {p.real_word} nearby."
            cands_ic = ("afternoon", "smiled", p.real_word, "nearby", "none")
            err_w, fx_w = "none", "ok"
        else:
            # Absurd misuse contradicting the newly taught definition!
            bad_verb = ("ate", "drank", "baked", "melted")[idx % 4]
            test_sent = f"Because {p.real_word} is delicious hot soup, Sam {bad_verb} a bowl of {p.real_word}."
            cands_ic = ("delicious", "bowl", p.real_word, "Sam", "none")
            err_w, fx_w = p.real_word, "soup"
        out.append(
            SentenceErrorEpisode(
                category="incontext_vocab_misuse",
                sentence=test_sent,
                context_passage=teaching_ctx,
                candidate_words=cands_ic,
                error_word=err_w,
                fix_word=fx_w,
                split=split,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Latent Internal Flinch (Self-Surprise Introspection) vs. Verbal Report
# ---------------------------------------------------------------------------


def compute_word_internal_cohesion_logprob(
    model: BigBabyTalkModel,
    params: Dict[str, np.ndarray],
    word: str,
) -> float:
    """Measure `Big-Lily`'s *internal subword transition log-probability* `mean_{j>=1} log P(t_j | context, t_{<j})`.

    Note: scores ONLY the cross-subword gluing transitions `t_1 -> t_2 (-> t_3)` inside neutral carrier frames
    (`"Lily saw a <word>."` and `"The word was <word>."`), cancelling out first-subword unigram prior!
    """
    tok = model.tokenizer
    dec = BpeSelKVCacheDecoder(params, max_seq=model.spec.L, dtype=np.float32)

    def _lsm(v: np.ndarray) -> np.ndarray:
        vf = np.asarray(v, dtype=np.float64)
        mx = float(np.max(vf))
        return (vf - mx) - math.log(float(np.sum(np.exp(vf - mx))))

    w_ids = tok.encode(" " + word.strip())
    if len(w_ids) < 2:
        # Single-token fallback: contextual token log-prob
        lg = _lsm(dec.prefill(tok.encode("Lily saw a")))
        return float(lg[w_ids[0]])

    scores: List[float] = []
    for carrier in ("Lily saw the", "In the story, there was a"):
        lg = _lsm(dec.prefill(tok.encode(carrier)))
        cur = w_ids[0]
        glue_lp = 0.0
        for nxt in w_ids[1:]:
            st_lp = _lsm(dec.step_token(cur))
            glue_lp += float(st_lp[nxt])
            cur = nxt
        scores.append(glue_lp / float(len(w_ids) - 1))
    return float(np.mean(scores))


def compute_sentence_max_word_surprise(
    model: BigBabyTalkModel,
    params: Dict[str, np.ndarray],
    sentence: str,
    candidate_words: Sequence[str],
    *,
    surprise_threshold_nats: float = 7.4,
) -> str:
    """Introspect `Big-Lily`'s own per-word NLL spike across `sentence` to guess which candidate word is broken!"""
    tok = model.tokenizer
    dec = BpeSelKVCacheDecoder(params, max_seq=model.spec.L, dtype=np.float32)

    def _lsm(v: np.ndarray) -> np.ndarray:
        vf = np.asarray(v, dtype=np.float64)
        mx = float(np.max(vf))
        return (vf - mx) - math.log(float(np.sum(np.exp(vf - mx))))

    prefix_text = "Once upon a time, "
    full_str = prefix_text + sentence
    best_word = "none"
    best_nll = -1.0

    for cw in candidate_words:
        if cw == "none":
            continue
        idx_char = full_str.find(cw, len(prefix_text))
        if idx_char < 0:
            continue
        left_ctx = full_str[:idx_char].rstrip(" ")
        w_toks = tok.encode((" " if idx_char > len(prefix_text) else "") + cw)
        if not w_toks:
            continue
        lg = _lsm(dec.prefill(tok.encode(left_ctx)))
        nll_sum = -float(lg[w_toks[0]])
        cur = w_toks[0]
        for nxt in w_toks[1:]:
            st_lp = _lsm(dec.step_token(cur))
            nll_sum += -float(st_lp[nxt])
            cur = nxt
        # Max subword NLL catches both lexical chimera spikes and grammar/semantic shocks:
        mean_nll = nll_sum / float(len(w_toks))
        if mean_nll > best_nll:
            best_nll = mean_nll
            best_word = cw

    if best_nll < surprise_threshold_nats and "none" in candidate_words:
        return "none"
    return best_word


def format_word_real_prompt(word: str) -> str:
    return f'Word Check: Look carefully at the word "{word}". Question: Is "{word}" a real English word?\nAnswer:'


def format_word_meaning_prompt(word: str) -> str:
    return f'Vocabulary Builder: Explain what the real English word "{word}" means.\nMeaning:'


def format_sentence_error_prompt(ep: SentenceErrorEpisode) -> str:
    opts = ", ".join(ep.candidate_words)
    header = f"{ep.context_passage}\n" if ep.context_passage else ""
    return (
        f"{header}Sentence Check: {ep.sentence}\n"
        f"Choices: {opts}\n"
        f"Question: Which word is an error in the sentence (or none)?\nError:"
    )


def evaluate_lexicon_and_sentence_critic(
    model: BigBabyTalkModel,
    params: Dict[str, np.ndarray],
    eval_pairs: Sequence[LexicalDecisionPair],
    eval_sents: Sequence[SentenceErrorEpisode],
) -> Dict[str, Any]:
    """Evaluate BOTH latent internal surprise AND explicit verbal judgment on `A15` held-out words & sentences."""
    # 1. Animal 10: Real vs. Jabberwocky Word (`yes` / `no`)
    word_prompts: List[str] = []
    word_golds: List[str] = []
    latent_pair_wins = 0
    cohesion_diffs: List[float] = []
    real_cohesions: List[float] = []
    fake_cohesions: List[float] = []

    for p in eval_pairs:
        word_prompts.append(format_word_real_prompt(p.real_word))
        word_golds.append("yes")
        word_prompts.append(format_word_real_prompt(p.fake_word))
        word_golds.append("no")

        lp_r = compute_word_internal_cohesion_logprob(model, params, p.real_word)
        lp_f = compute_word_internal_cohesion_logprob(model, params, p.fake_word)
        real_cohesions.append(lp_r)
        fake_cohesions.append(lp_f)
        cohesion_diffs.append(lp_r - lp_f)
        if lp_r > lp_f:
            latent_pair_wins += 1

    # Calibrate optimal single threshold on cohesion values for point accuracy:
    med_thresh = float(np.median(real_cohesions + fake_cohesions))
    latent_point_hits = sum(1 for v in real_cohesions if v >= med_thresh) + sum(1 for v in fake_cohesions if v < med_thresh)
    verbal_word_acc = score_candidate_answers(model, params, word_prompts, ("yes", "no"), word_golds)["accuracy"]

    # 2. Animal 11: Find Error in Sentence
    sent_verbal_hits = 0
    sent_latent_hits = 0
    by_cat: Dict[str, List[int]] = {}
    sample_judgments: List[Dict[str, str]] = []

    for idx, ep in enumerate(eval_sents):
        p_str = format_sentence_error_prompt(ep)
        v_pred = score_candidate_answers(model, params, [p_str], ep.candidate_words, [ep.error_word])["predictions"][0]
        l_pred = compute_sentence_max_word_surprise(model, params, ep.sentence, ep.candidate_words)
        hit_v = int(v_pred == ep.error_word)
        hit_l = int(l_pred == ep.error_word)
        sent_verbal_hits += hit_v
        sent_latent_hits += hit_l
        by_cat.setdefault(ep.category, []).append(hit_v)
        if idx < 6 or (ep.category in ("semantic", "grammar") and len(sample_judgments) < 8):
            sample_judgments.append({
                "category": ep.category,
                "sentence": ep.sentence,
                "pred_error": v_pred,
                "gold_error": ep.error_word,
                "gold_fix": ep.fix_word,
            })

    return {
        "animal10_lexical_decision_A15": {
            "verbal_yes_no_accuracy": round(verbal_word_acc, 4),
            "latent_subword_cohesion_2AFC_accuracy": round(latent_pair_wins / float(max(1, len(eval_pairs))), 4),
            "latent_subword_cohesion_threshold_accuracy": round(latent_point_hits / float(max(1, 2 * len(eval_pairs))), 4),
            "mean_real_cohesion_logprob": round(float(np.mean(real_cohesions)), 3),
            "mean_fake_cohesion_logprob": round(float(np.mean(fake_cohesions)), 3),
            "mean_cohesion_advantage_nats": round(float(np.mean(cohesion_diffs)), 3),
        },
        "animal11_sentence_error_A15": {
            "verbal_error_detection_accuracy": round(sent_verbal_hits / float(max(1, len(eval_sents))), 4),
            "latent_max_surprise_accuracy": round(sent_latent_hits / float(max(1, len(eval_sents))), 4),
            "by_category_accuracy": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_cat.items())},
            "sample_judgments": sample_judgments,
        },
    }


def run_metacognitive_big_lily_study(
    *,
    big_lily_bundle: Path = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_104m_L512"),
    out_bundle: Path = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_local_lexicon_critic"),
    out_json: Path = REPO_ROOT / "runs" / "menagerie" / "big_lily_lexicon_critic.json",
    self_taught_steps: int = 35,
    critic_steps: int = 75,
    minibatch_size: int = 12,
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
) -> Dict[str, Any]:
    """Push `104.18M` `Big-Lily` locally via Self-Surprise Introspection + Vocabulary & Sentence-Error Critic!"""
    t0 = time.time()
    tok = ByteBPETokenizer.load_from_bigbabytalk_meta(big_lily_bundle / "bpe.json")
    manifest = json.loads((big_lily_bundle / "manifest.json").read_text(encoding="utf-8"))
    g = manifest["upscale_receipt"]["big_geometry"]
    spec = SelBpeSpec(
        name="big_lily_104m_L512",
        L=int(g["L"]),
        DM=int(g["DM"]),
        NH=int(g["NH"]),
        DK=int(g["DK"]),
        DH=int(g["DH"]),
        NL=int(g["NL"]),
        V=4096,
        batch=minibatch_size,
    )
    with np.load(big_lily_bundle / "big_lily_104m_L512.npz", allow_pickle=False) as z:
        init_params = {k[3:]: np.asarray(z[k], dtype=np.float32) for k in z.files if k.startswith("p::")}
    model = BigBabyTalkModel(
        label="big_lily_104m_L512",
        arch="bpe_sel",
        spec=spec,
        params=init_params,
        tokenizer=tok,
        npz_path=big_lily_bundle / "big_lily_104m_L512.npz",
    )

    train_pairs = build_subword_deranged_lexicon_pairs(tok, TRAIN_LEXICON_WITH_GLOSS, seed=2026)
    eval_pairs = build_subword_deranged_lexicon_pairs(tok, HELDOUT_A15_LEXICON_WITH_GLOSS, seed=2027)
    shortcut_audit = audit_lexicon_shortcuts(eval_pairs)

    train_sents = build_sentence_error_dataset(train_pairs, split="train")
    eval_sents = build_sentence_error_dataset(eval_pairs, split="eval_A15")

    # 1. Step-0 Introspection Gap Audit (Latent Internal Flinch vs. Verbal Self-Report!):
    print("=== [Phase 1/3] Auditing Step-0 Latent Internal Flinch vs. Verbal Report on 104.18M Big-Lily ===", flush=True)
    step0_eval = evaluate_lexicon_and_sentence_critic(model, init_params, eval_pairs, eval_sents)
    step0_id = evaluate_weight_baked_self_identity(model, init_params, init_params)["lily_identity_accuracy"]
    s0_w = step0_eval["animal10_lexical_decision_A15"]
    s0_s = step0_eval["animal11_sentence_error_A15"]
    print(
        f"  [Step-0 Introspection Gap]\n"
        f"    * Animal 10 (Real vs Jabberwocky Words, A15): Verbal={s0_w['verbal_yes_no_accuracy']*100:.1f}% vs. "
        f"Latent Subword Flinch 2AFC={s0_w['latent_subword_cohesion_2AFC_accuracy']*100:.1f}% "
        f"(+{s0_w['mean_cohesion_advantage_nats']:.2f} nats real>fake!)\n"
        f"    * Animal 11 (Find Error in Sentence, A15)   : Verbal={s0_s['verbal_error_detection_accuracy']*100:.1f}% vs. "
        f"Latent Token-Surprise={s0_s['latent_max_surprise_accuracy']*100:.1f}%",
        flush=True,
    )

    fast_sel = build_named_sel_ablation("dream_bpe.sel", "dream_anchor_off").source

    # 2. Phase 2 — Pure Self-Taught Introspection (`ZERO` human yes/no labels!!):
    # `Big-Lily` inspects `train_pairs` words WITHOUT labels, labels the higher-cohesion half `"yes"` and
    # lower-cohesion half `"no"` purely from her OWN internal subword NLL flinch, and distills into verbal `Answer:`!
    print("=== [Phase 2/3] Pure Self-Taught Introspection (0 Human Dictionary Labels -> Dream Self-Distillation!) ===", flush=True)
    unlabelled_words = [p.real_word for p in train_pairs] + [p.fake_word for p in train_pairs]
    random.Random(3001).shuffle(unlabelled_words)
    scored_unlabelled = [(w, compute_word_internal_cohesion_logprob(model, init_params, w)) for w in unlabelled_words]
    med_self = float(np.median([sc for _, sc in scored_unlabelled]))

    self_taught_rows: List[Tuple[List[int], List[int]]] = []
    for w, sc in scored_unlabelled:
        pseudo_ans = "yes" if sc >= med_self else "no"
        for _ in range(4):
            self_taught_rows.append((tok.encode(format_word_real_prompt(w)), tok.encode(" " + pseudo_ans)))
    self_taught_rows.extend(build_self_identity_sft_rows(tok, "Lily", num_rows=32, seed=3002))
    random.Random(3003).shuffle(self_taught_rows)

    st_batch, st_alpha = pack_fast_zero_ref_sft_batch(spec, tok.pad_token_id, [], self_taught_rows)
    st_runner = Sel2MetalDreamBpeRunner(
        spec, init_params, backend=backend, beta=0.0, alpha_sft=st_alpha, seed=3010, sel_source=fast_sel
    )
    st_runner.step_batch(st_batch, lr=1.2e-4, steps=self_taught_steps, minibatch_size=minibatch_size)
    self_taught_eval = evaluate_lexicon_and_sentence_critic(model, st_runner.params, eval_pairs, eval_sents[:12])
    st_word_acc = self_taught_eval["animal10_lexical_decision_A15"]["verbal_yes_no_accuracy"]
    print(
        f"  [Pure Self-Taught Result (0 Human Labels!)] A15 Unseen Verbal Word Accuracy: "
        f"{s0_w['verbal_yes_no_accuracy']*100:.1f}% -> {st_word_acc*100:.1f}%!",
        flush=True,
    )

    # 3. Phase 3 — Full Metacognitive Lexicon Builder + Sentence Error Detector & Repairer (`Animals 10 & 11`):
    print(f"=== [Phase 3/3] Training Full Metacognitive Vocabulary & Sentence-Error Critic ({critic_steps} Metal steps) ===", flush=True)
    critic_rows: List[Tuple[List[int], List[int]]] = []
    for p in train_pairs:
        for _ in range(4):
            critic_rows.append((tok.encode(format_word_real_prompt(p.real_word)), tok.encode(f" yes. It means {p.gloss}.")))
            critic_rows.append((tok.encode(format_word_real_prompt(p.fake_word)), tok.encode(" no. That is a made-up word.")))
        for _ in range(2):
            critic_rows.append((tok.encode(format_word_meaning_prompt(p.real_word)), tok.encode(f" {p.real_word.capitalize()} means {p.gloss}.")))

    for ep in train_sents:
        target_str = " none | Fix: sentence is correct." if ep.error_word == "none" else f" {ep.error_word} | Fix: {ep.fix_word}."
        for _ in range(5):
            critic_rows.append((tok.encode(format_sentence_error_prompt(ep)), tok.encode(target_str)))

    critic_rows.extend(build_self_identity_sft_rows(tok, "Lily", num_rows=48, seed=3020))
    random.Random(3021).shuffle(critic_rows)

    cr_batch, cr_alpha = pack_fast_zero_ref_sft_batch(spec, tok.pad_token_id, [], critic_rows)
    cr_runner = Sel2MetalDreamBpeRunner(
        spec, st_runner.params, backend=backend, beta=0.0, alpha_sft=cr_alpha, seed=3030, sel_source=fast_sel
    )
    c1 = max(1, (critic_steps * 2) // 3)
    c2 = max(1, critic_steps - c1)
    cr_runner.step_batch(cr_batch, lr=1.3e-4, steps=c1, minibatch_size=minibatch_size)
    cr_runner.step_batch(cr_batch, lr=5.5e-5, steps=c2, minibatch_size=minibatch_size)
    final_params = cr_runner.params

    post_eval = evaluate_lexicon_and_sentence_critic(model, final_params, eval_pairs, eval_sents)
    post_id = evaluate_weight_baked_self_identity(model, final_params, final_params)["lily_identity_accuracy"]

    # Sample active vocabulary definitions generated by `104.18M` `Big-Lily`:
    dec_f = BpeSelKVCacheDecoder(final_params, max_seq=spec.L, dtype=np.float32)
    sample_defs: List[Dict[str, str]] = []
    for p in list(train_pairs[:2]) + list(eval_pairs[:3]):
        lg = dec_f.prefill(tok.encode(format_word_meaning_prompt(p.real_word)))
        g_ids: List[int] = []
        for _ in range(24):
            nxt = int(np.argmax(lg))
            g_ids.append(nxt)
            if "." in tok.decode([nxt]) or "\n" in tok.decode([nxt]) or dec_f.pos >= spec.L - 2:
                break
            lg = dec_f.step_token(nxt)
        sample_defs.append({
            "word": p.real_word,
            "seen_in_train": "yes" if p in train_pairs else "A15_unseen",
            "lily_definition": tok.decode(g_ids).split("\n", 1)[0].strip(),
        })

    # Save isolated local checkpoint bundle (does NOT touch Colab's `big_lily_104m_L512` folder!):
    out_bundle.mkdir(parents=True, exist_ok=True)
    np.savez(out_bundle / "big_lily_lexicon_critic.npz", **{f"p::{k}": v for k, v in sorted(final_params.items())})
    (out_bundle / "bpe.json").write_bytes((big_lily_bundle / "bpe.json").read_bytes())

    pw = post_eval["animal10_lexical_decision_A15"]
    ps = post_eval["animal11_sentence_error_A15"]
    report = {
        "shortcut_audit_A15_words": shortcut_audit,
        "step0_introspection_gap": {
            "self_name_accuracy": round(step0_id, 4),
            "word_verbal_yes_no_A15": s0_w["verbal_yes_no_accuracy"],
            "word_latent_subword_flinch_2AFC_A15": s0_w["latent_subword_cohesion_2AFC_accuracy"],
            "word_latent_subword_flinch_threshold_A15": s0_w["latent_subword_cohesion_threshold_accuracy"],
            "mean_real_minus_fake_cohesion_nats": s0_w["mean_cohesion_advantage_nats"],
            "sentence_verbal_error_A15": s0_s["verbal_error_detection_accuracy"],
            "sentence_latent_surprise_A15": s0_s["latent_max_surprise_accuracy"],
        },
        "pure_self_taught_zero_labels": {
            "self_taught_word_verbal_yes_no_A15": st_word_acc,
            "pseudo_label_train_agreement_with_truth": round(
                sum(
                    1
                    for p in train_pairs
                    for w, g_ans in ((p.real_word, "yes"), (p.fake_word, "no"))
                    if ("yes" if compute_word_internal_cohesion_logprob(model, init_params, w) >= med_self else "no") == g_ans
                )
                / float(2 * len(train_pairs)),
                4,
            ),
        },
        "post_metacognitive_critic_A15": {
            "self_name_accuracy": round(post_id, 4),
            "word_verbal_yes_no_A15": pw["verbal_yes_no_accuracy"],
            "word_latent_subword_flinch_2AFC_A15": pw["latent_subword_cohesion_2AFC_accuracy"],
            "sentence_verbal_error_A15": ps["verbal_error_detection_accuracy"],
            "sentence_by_category_A15": ps["by_category_accuracy"],
            "sample_sentence_judgments_A15": ps["sample_judgments"],
            "sample_vocabulary_definitions": sample_defs,
        },
        "wall_sec": round(time.time() - t0, 2),
    }
    (out_bundle / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"  [Final Metacognitive Big-Lily (104.18M) on Unseen A15 Holdout]\n"
        f"    * Self-Name ('My name is Lily.'): {step0_id*100:.0f}% -> {post_id*100:.0f}%\n"
        f"    * Animal 10 (Real vs Jabberwocky Word, BoW=50%): Step0={s0_w['verbal_yes_no_accuracy']*100:.1f}% -> "
        f"Self-Taught (0 labels!)={st_word_acc*100:.1f}% -> Full Critic={pw['verbal_yes_no_accuracy']*100:.1f}%\n"
        f"    * Animal 11 (Find Error in Sentence, 20% floor): Step0={s0_s['verbal_error_detection_accuracy']*100:.1f}% -> "
        f"Full Critic={ps['verbal_error_detection_accuracy']*100:.1f}% | By mode={ps['by_category_accuracy']}",
        flush=True,
    )
    return report
