"""Encapsulated English Dictionary Wrapper for `emergent_inference`.

Centralizes system dictionary lookups (`/usr/share/dict/words`, `/usr/share/dict/web2`,
`/usr/share/dict/connectives`) together with modern supplemental words (`"goodbye"`,
`"okay"`, `"hello"`, etc.) and delegates to `bigbabytalk.dictionary` when available.
"""
from __future__ import annotations

from pathlib import Path
from typing import FrozenSet, Iterable, Set, Tuple

SUPPLEMENTAL_DICTIONARY_WORDS: Tuple[str, ...] = (
    "goodbye", "goodbyes", "goodnight", "goodnights", "hello", "hellos", "hi", "hey",
    "bye", "byes", "okay", "ok", "yeah", "yep", "nope", "yay", "hooray", "whoops",
    "oops", "aha", "hmm", "mhm", "uh", "um", "online", "offline", "website", "websites",
    "webpage", "webpages", "email", "emails", "feedback", "dataset", "datasets",
    "chatbot", "chatbots", "app", "apps", "laptop", "laptops", "smartphone", "smartphones",
    "internet", "wifi", "math", "maths", "mom", "moms", "dad", "dads", "grandma",
    "grandmas", "grandpa", "grandpas", "kiddo", "kids", "pizza", "pizzas", "pasta",
    "taco", "tacos", "veggie", "veggies", "fridge", "tv", "undo", "redo", "login",
    "logout", "signup", "setup", "setups", "update", "updates", "updated", "updating",
    "upgrade", "upgrades", "upgraded", "reset", "resets", "resetting", "replay", "replays",
    "multiplayer", "scoreboard", "scoreboards", "leaderboard", "leaderboards", "playoff",
    "playoffs", "rematch", "tiebreaker", "checkmate", "stalemate", "castling", "enpassant",
    "weekend", "weekends", "bedtime", "storytime", "playtime", "daytime", "nighttime",
    "lunchtime", "dinnertime", "teammate", "teammates", "classmate", "classmates",
    "playmate", "playmates", "roommate", "roommates", "backyard", "treehouse", "boathouse",
    "lighthouse", "clocktower", "campsite", "campfire", "backpack", "backpacks",
    "notebook", "notebooks", "storybook", "storybooks", "crossword", "crosswords",
    "flashcard", "flashcards", "bookmark", "bookmarks",
)

_LOCAL_CACHE: FrozenSet[str] | None = None
_RUNTIME_EXTRAS: Set[str] = set(SUPPLEMENTAL_DICTIONARY_WORDS)


def add_dictionary_words(words: Iterable[str]) -> None:
    global _LOCAL_CACHE
    for raw in words:
        w = str(raw or "").strip().lower()
        if w:
            _RUNTIME_EXTRAS.add(w)
    _LOCAL_CACHE = None
    try:
        from bigbabytalk.dictionary import add_dictionary_words as _bbt_add
        _bbt_add(words)
    except Exception:
        pass


def get_known_english_words(fallback_words: Iterable[str] = ()) -> Set[str]:
    """Return lowercase known English words from the encapsulated dictionary + supplemental words."""
    global _LOCAL_CACHE
    try:
        from bigbabytalk.dictionary import get_english_dictionary
        base = set(get_english_dictionary().all_lowercase_words(fallback_words=fallback_words))
        base.update(_RUNTIME_EXTRAS)
        return base
    except Exception:
        pass

    if _LOCAL_CACHE is None:
        words: Set[str] = set(_RUNTIME_EXTRAS)
        for cand in (
            Path("/usr/share/dict/words"),
            Path("/usr/share/dict/web2"),
            Path("/usr/dict/words"),
            Path("/usr/share/dict/connectives"),
        ):
            if cand.is_file():
                try:
                    for ln in cand.read_text(encoding="utf-8", errors="ignore").splitlines():
                        w = ln.strip().lower()
                        if w:
                            words.add(w)
                except Exception:
                    pass
        _LOCAL_CACHE = frozenset(words)
    out = set(_LOCAL_CACHE)
    out.update(str(w).strip().lower() for w in fallback_words if str(w).strip())
    return out
