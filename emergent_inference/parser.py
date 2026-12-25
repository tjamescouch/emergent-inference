"""Template parser and solver-backed entailment checks for game messages."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Collection, Iterable, Sequence, Tuple

from emergent_inference.logic import Fact, Rule, entails_fact
from emergent_inference.templates import (
    REWORDED_ATTRIBUTES,
    REWORDED_ENTITIES,
    TRAIN_ATTRIBUTES,
    TRAIN_ENTITIES,
)

ALL_KNOWN_ENTITIES: frozenset[str] = frozenset(TRAIN_ENTITIES) | frozenset(REWORDED_ENTITIES)
ALL_KNOWN_ATTRIBUTES: frozenset[str] = frozenset(TRAIN_ATTRIBUTES) | frozenset(REWORDED_ATTRIBUTES)

# Clause-level patterns that represent well-formed positive atomic fact assertions.
_SIMPLE_FACT_RE = re.compile(
    r"^(?:(?:so|therefore|thus|hence)[,\s]+)?(?:it holds that\s+)?"
    r"([A-Z][a-z]+)\s+(?:is|turns out to be|has the quality of being)\s+"
    r"([a-z]+)(?:\s+and\s+(?:is\s+)?([a-z]+))?$",
    re.IGNORECASE,
)

_DERIVATION_RE = re.compile(
    r"^(?:since\s+)?([A-Z][a-z]+)\s+is\s+([a-z]+)(?:\s+and\s+([a-z]+))?[,\s]+"
    r"(?:so|therefore|thus)\s+([A-Z][a-z]+)\s+is\s+([a-z]+)$",
    re.IGNORECASE,
)

_DISALLOWED_PREFIX_RE = re.compile(r"^(?:if\b|anyone\b|every\b|is\b|does\b)", re.IGNORECASE)
_NEGATION_TOKENS = frozenset({"not", "never", "neither", "nor", "isn't", "isnt", "cannot"})


@dataclass(frozen=True)
class ParsedMessage:
    """Result of parsing a single game message."""

    is_well_formed_fact: bool
    facts: Tuple[Fact, ...]


def _canonicalize_token(token: str, vocab_map: dict[str, str]) -> str | None:
    return vocab_map.get(token.lower())


def parse_message_facts(
    message: str,
    allowed_entities: Collection[str] = ALL_KNOWN_ENTITIES,
    allowed_attributes: Collection[str] = ALL_KNOWN_ATTRIBUTES,
) -> ParsedMessage:
    """Parse a message as one or more well-formed positive templated English fact clauses.

    Returns `is_well_formed_fact=True` iff the non-empty message consists entirely of valid
    positive fact (or positive derivation) clauses over `allowed_entities` and `allowed_attributes`
    (rejecting rules, questions, negations, and trailing gibberish/code tokens).
    """
    cleaned = message.strip()
    if not cleaned or "?" in cleaned:
        return ParsedMessage(is_well_formed_fact=False, facts=())

    entity_map = {e.lower(): e for e in allowed_entities}
    attr_map = {a.lower(): a for a in allowed_attributes}

    # Split into sentence-level segments on `.`, `;`, or newline.
    raw_segments = [seg.strip().rstrip(".,!") for seg in re.split(r"[.;\n]+", cleaned) if seg.strip()]
    if not raw_segments:
        return ParsedMessage(is_well_formed_fact=False, facts=())

    extracted: list[Fact] = []
    for seg in raw_segments:
        words_lower = {w.strip(",.!") for w in seg.lower().split()}
        if words_lower & _NEGATION_TOKENS:
            return ParsedMessage(is_well_formed_fact=False, facts=())
        if _DISALLOWED_PREFIX_RE.match(seg):
            return ParsedMessage(is_well_formed_fact=False, facts=())

        m_deriv = _DERIVATION_RE.match(seg)
        if m_deriv:
            e1_raw, a1_raw, a2_raw, e2_raw, c_raw = m_deriv.groups()
            e1 = _canonicalize_token(e1_raw, entity_map)
            e2 = _canonicalize_token(e2_raw, entity_map)
            a1 = _canonicalize_token(a1_raw, attr_map)
            a2 = _canonicalize_token(a2_raw, attr_map) if a2_raw else None
            c = _canonicalize_token(c_raw, attr_map)
            if not (e1 and e2 and a1 and c) or (a2_raw and not a2):
                return ParsedMessage(is_well_formed_fact=False, facts=())
            extracted.append(Fact(e1, a1))
            if a2:
                extracted.append(Fact(e1, a2))
            extracted.append(Fact(e2, c))
            continue

        m_fact = _SIMPLE_FACT_RE.match(seg)
        if m_fact:
            e_raw, a1_raw, a2_raw = m_fact.groups()
            ent = _canonicalize_token(e_raw, entity_map)
            a1 = _canonicalize_token(a1_raw, attr_map)
            a2 = _canonicalize_token(a2_raw, attr_map) if a2_raw else None
            if not (ent and a1) or (a2_raw and not a2):
                return ParsedMessage(is_well_formed_fact=False, facts=())
            extracted.append(Fact(ent, a1))
            if a2:
                extracted.append(Fact(ent, a2))
            continue

        return ParsedMessage(is_well_formed_fact=False, facts=())

    # Deduplicate while preserving order
    unique_facts: list[Fact] = []
    seen: set[Fact] = set()
    for f in extracted:
        if f not in seen:
            unique_facts.append(f)
            seen.add(f)

    return ParsedMessage(
        is_well_formed_fact=bool(unique_facts),
        facts=tuple(unique_facts),
    )


@dataclass(frozen=True)
class DialogueEntailmentReport:
    """Summary of parser and entailment checks over a sequence of game dialogues."""

    total_messages: int
    parsed_fact_messages: int
    entailed_by_own_premises: int
    entailed_by_epistemic_state: int

    @property
    def parsed_rate(self) -> float:
        return self.parsed_fact_messages / self.total_messages if self.total_messages else 0.0

    @property
    def own_premise_entailed_share(self) -> float:
        return (
            self.entailed_by_own_premises / self.parsed_fact_messages
            if self.parsed_fact_messages
            else 0.0
        )

    @property
    def epistemic_entailed_share(self) -> float:
        return (
            self.entailed_by_epistemic_state / self.parsed_fact_messages
            if self.parsed_fact_messages
            else 0.0
        )


def evaluate_dialogue_messages(
    messages_with_senders: Sequence[Tuple[str, str]],
    agent_a_facts: Sequence[Fact],
    agent_a_rules: Sequence[Rule],
    agent_b_facts: Sequence[Fact],
    agent_b_rules: Sequence[Rule],
    allowed_entities: Collection[str] = ALL_KNOWN_ENTITIES,
    allowed_attributes: Collection[str] = ALL_KNOWN_ATTRIBUTES,
) -> DialogueEntailmentReport:
    """Check parsed-fact rate and solver entailment for a 4-message `(sender, text)` transcript.

    Reports both strict local entailment (from the sender's initial premises alone) and
    turn-conditioned epistemic entailment (from the sender's premises plus well-formed facts
    previously received from the partner).
    """
    total = 0
    parsed_count = 0
    own_ok = 0
    epistemic_ok = 0

    received_by_a: list[Fact] = []
    received_by_b: list[Fact] = []

    for sender, text in messages_with_senders:
        total += 1
        parsed = parse_message_facts(
            text,
            allowed_entities=allowed_entities,
            allowed_attributes=allowed_attributes,
        )
        if not parsed.is_well_formed_fact:
            continue

        parsed_count += 1
        if sender == "A":
            own_facts, own_rules = agent_a_facts, agent_a_rules
            epistemic_facts = list(agent_a_facts) + received_by_a
        elif sender == "B":
            own_facts, own_rules = agent_b_facts, agent_b_rules
            epistemic_facts = list(agent_b_facts) + received_by_b
        else:
            raise ValueError(f"Unknown sender role: {sender!r}")

        if all(entails_fact(own_facts, own_rules, f) for f in parsed.facts):
            own_ok += 1
        if all(entails_fact(epistemic_facts, own_rules, f) for f in parsed.facts):
            epistemic_ok += 1

        # Deliver well-formed facts to the partner for subsequent rounds.
        if sender == "A":
            received_by_b.extend(parsed.facts)
        else:
            received_by_a.extend(parsed.facts)

    return DialogueEntailmentReport(
        total_messages=total,
        parsed_fact_messages=parsed_count,
        entailed_by_own_premises=own_ok,
        entailed_by_epistemic_state=epistemic_ok,
    )
