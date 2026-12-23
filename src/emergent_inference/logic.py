"""Horn-clause data structures and exact forward-chaining solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True, order=True)
class Fact:
    """Unary ground atom `attr(entity)` (e.g., Ann is tall)."""

    entity: str
    attr: str


@dataclass(frozen=True, order=True)
class Rule:
    """Universally quantified positive Horn rule: forall x, (& antecedents(x)) -> consequent(x)."""

    antecedents: Tuple[str, ...]
    consequent: str

    def __post_init__(self) -> None:
        if not self.antecedents:
            raise ValueError("Rule must have at least one antecedent.")


@dataclass(frozen=True)
class ProofStep:
    """One ground Modus Ponens firing."""

    conclusion: Fact
    rule: Rule
    premises: Tuple[Fact, ...]


@dataclass(frozen=True)
class SolverResult:
    """Forward-chaining result under the Closed World Assumption."""

    entailed: bool
    depth: Optional[int]
    rule_applications: Optional[int]
    closure: FrozenSet[Fact]
    proof_steps: Tuple[ProofStep, ...]


def forward_chain(
    facts: Iterable[Fact],
    rules: Sequence[Rule],
    query: Optional[Fact] = None,
) -> SolverResult:
    """Compute deductive closure, minimal proof depth, and minimal proof trace for `query`.

    Under Closed World Assumption, `entailed` is True iff `query` is in the least Herbrand model.
    `depth` is the minimal number of rule applications needed to derive `query` (0 if given as a
    base fact, None if not entailed).
    """
    base_facts = frozenset(facts)
    known: set[Fact] = set(base_facts)

    # Track minimal-depth derivation pointer and minimal DAG rule-set for each derived fact.
    fact_height: dict[Fact, int] = {f: 0 for f in base_facts}
    fact_steps: dict[Fact, Tuple[ProofStep, ...]] = {f: () for f in base_facts}

    entities = sorted({f.entity for f in base_facts} | ({query.entity} if query else set()))

    changed = True
    while changed:
        changed = False
        for entity in entities:
            for rule in rules:
                ant_facts = tuple(Fact(entity, a) for a in rule.antecedents)
                if not all(af in known for af in ant_facts):
                    continue
                concl = Fact(entity, rule.consequent)
                # Merge minimal proof DAGs of antecedents in topological order.
                merged: List[ProofStep] = []
                seen_concls: set[Fact] = set()
                for af in ant_facts:
                    for st in fact_steps[af]:
                        if st.conclusion not in seen_concls:
                            merged.append(st)
                            seen_concls.add(st.conclusion)
                if concl in seen_concls:
                    continue
                step = ProofStep(conclusion=concl, rule=rule, premises=ant_facts)
                candidate_steps = tuple(merged + [step])
                candidate_height = 1 + max(fact_height[af] for af in ant_facts)

                if concl not in known or len(candidate_steps) < len(fact_steps[concl]):
                    known.add(concl)
                    fact_steps[concl] = candidate_steps
                    fact_height[concl] = candidate_height
                    changed = True

    closure = frozenset(known)
    if query is None:
        return SolverResult(
            entailed=False,
            depth=None,
            rule_applications=None,
            closure=closure,
            proof_steps=(),
        )

    if query not in closure:
        return SolverResult(
            entailed=False,
            depth=None,
            rule_applications=None,
            closure=closure,
            proof_steps=(),
        )

    steps = fact_steps[query]
    return SolverResult(
        entailed=True,
        depth=len(steps),
        rule_applications=len(steps),
        closure=closure,
        proof_steps=steps,
    )


def entails_fact(
    facts: Iterable[Fact],
    rules: Sequence[Rule],
    candidate: Fact,
) -> bool:
    """Return True iff `candidate` follows deductively from `(facts, rules)`."""
    return forward_chain(facts, rules, query=candidate).entailed
