"""Disjoint vocabularies and surface-form templates for training and reworded sets."""

from __future__ import annotations

from typing import Literal, Sequence

from emergent_inference.logic import Fact, ProofStep, Rule

TemplateFamily = Literal["train", "reworded"]

# 32 short names for training / in-distribution / deeper sets
TRAIN_ENTITIES: tuple[str, ...] = (
    "Ann", "Ben", "Cara", "Dan", "Eva", "Finn", "Gail", "Hank",
    "Ivy", "Jack", "Kate", "Leo", "Mia", "Noah", "Olga", "Paul",
    "Quinn", "Rose", "Sam", "Tara", "Uma", "Vance", "Will", "Zoe",
    "Beth", "Cole", "Dawn", "Eli", "Faye", "Gus", "Hope", "Ian",
)

# 56 single-word adjectives for training / in-distribution / deeper sets
TRAIN_ATTRIBUTES: tuple[str, ...] = (
    "tall", "kind", "brave", "calm", "wise", "bold", "fair", "keen",
    "neat", "warm", "brisk", "proud", "polite", "clever", "gentle", "honest",
    "loyal", "nimble", "patient", "quiet", "sharp", "steady", "strong", "swift",
    "bright", "careful", "cheerful", "eager", "friendly", "graceful", "humble", "lively",
    "modest", "noble", "earnest", "joyful", "lucky", "merry", "tidy", "witty",
    "active", "capable", "direct", "firm", "frank", "glad", "grand", "hardy",
    "helpful", "mellow", "open", "plain", "prompt", "ready", "sound", " sturdy".strip(),
)

# 32 strictly disjoint entity names for the Reworded evaluation set
REWORDED_ENTITIES: tuple[str, ...] = (
    "Alice", "Arthur", "Clara", "David", "Elena", "Felix", "Grace", "Henry",
    "Irene", "Julian", "Laura", "Marcus", "Nadia", "Oscar", "Petra", "Roman",
    "Simon", "Tessa", "Victor", "Wendy", "Adrian", "Bianca", "Cedric", "Diana",
    "Edward", "Flora", "Gavin", "hazel".capitalize(), "Isaac", "Julia", "Kevin", "Lydia",
)

# 56 strictly disjoint single-word adjectives for the Reworded evaluation set
REWORDED_ATTRIBUTES: tuple[str, ...] = (
    "agile", "alert", "candid", "courteous", "curious", "daring", "devout", "diligent",
    "eloquent", "frugal", "gallant", "generous", "jovial", "lucid", "mindful", "poised",
    "prudent", "radiant", "resolute", "serene", "sincere", "stoic", "subtle", "tactful",
    "thrifty", "upright", "valiant", "vibrant", "vigilant", "zealous", "astute", "benign",
    "civic", "cordial", "deft", "discrete", "fluent", "focused", "grounded", "intrepid",
    "judicious", "composed", "measured", "observant", "placid", "polished", "rational", "refined",
    "reliant", "seasoned", "spirited", "stalwart", "steadfast", "temperate", "thorough", "tranquil",
)


def get_vocabulary(family: TemplateFamily) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(entities, attributes)` for the given template family."""
    if family == "train":
        return TRAIN_ENTITIES, TRAIN_ATTRIBUTES
    if family == "reworded":
        return REWORDED_ENTITIES, REWORDED_ATTRIBUTES
    raise ValueError(f"Unknown template family: {family!r}")


def render_fact(fact: Fact, family: TemplateFamily = "train", variant: int = 0) -> str:
    """Render an atomic fact in templated English."""
    if family == "train":
        return f"{fact.entity} is {fact.attr}."
    if family == "reworded":
        templates = (
            f"It holds that {fact.entity} is {fact.attr}.",
            f"{fact.entity} has the quality of being {fact.attr}.",
            f"{fact.entity} turns out to be {fact.attr}.",
        )
        return templates[variant % len(templates)]
    raise ValueError(f"Unknown template family: {family!r}")


def render_rule(rule: Rule, family: TemplateFamily = "train", variant: int = 0) -> str:
    """Render a unary or binary Horn rule in templated English."""
    ants = rule.antecedents
    if family == "train":
        if len(ants) == 1:
            return f"If someone is {ants[0]}, they are {rule.consequent}."
        if len(ants) == 2:
            return f"If someone is {ants[0]} and {ants[1]}, they are {rule.consequent}."
        joined = ", ".join(ants[:-1]) + f" and {ants[-1]}"
        return f"If someone is {joined}, they are {rule.consequent}."
    if family == "reworded":
        if len(ants) == 1:
            templates = (
                f"Anyone who is {ants[0]} must also be {rule.consequent}.",
                f"Every person that is {ants[0]} is {rule.consequent}.",
            )
            return templates[variant % len(templates)]
        if len(ants) == 2:
            templates = (
                f"Anyone who is both {ants[0]} and {ants[1]} must also be {rule.consequent}.",
                f"Every person that is {ants[0]} as well as {ants[1]} is {rule.consequent}.",
            )
            return templates[variant % len(templates)]
        joined = ", ".join(ants[:-1]) + f" as well as {ants[-1]}"
        return f"Anyone who is {joined} must also be {rule.consequent}."
    raise ValueError(f"Unknown template family: {family!r}")


def render_query(query: Fact, family: TemplateFamily = "train") -> str:
    """Render a binary yes/no query in templated English."""
    if family == "train":
        return f"Is {query.entity} {query.attr}?"
    if family == "reworded":
        return f"Does it follow that {query.entity} is {query.attr}?"
    raise ValueError(f"Unknown template family: {family!r}")


def render_derivation_trace(
    query: Fact,
    entailed: bool,
    proof_steps: Sequence[ProofStep],
    entity_closure_steps: Sequence[ProofStep],
    base_entity_facts: Sequence[Fact],
) -> str:
    """Render the solver's forward-chaining derivation in templated English (for S-trace).

    Both `yes` and `no` traces execute forward-chaining from `query.entity`'s premises first
    before concluding whether `query` holds, preventing first-token label leakage.
    """
    clauses: list[str] = []
    steps_to_show = proof_steps if entailed else entity_closure_steps

    if steps_to_show:
        for step in steps_to_show:
            if len(step.premises) == 2:
                p1, p2 = step.premises
                clauses.append(
                    f"{query.entity} is {p1.attr} and {p2.attr}, "
                    f"so {query.entity} is {step.conclusion.attr}."
                )
            elif len(step.premises) == 1:
                p1 = step.premises[0]
                clauses.append(
                    f"{query.entity} is {p1.attr}, so {query.entity} is {step.conclusion.attr}."
                )
    elif base_entity_facts:
        for bf in base_entity_facts[:2]:
            clauses.append(f"{bf.entity} is {bf.attr}.")

    if not entailed:
        clauses.append(f"{query.entity} is not {query.attr}.")

    return " ".join(clauses)
