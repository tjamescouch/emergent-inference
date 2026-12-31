"""Seeded two-chain Horn problem generator (v2) and exact-50%-floor splitter.

Generator v2 closes both the in-game word-lookup shortcut and the solo dangling-antecedent shortcut:
  1. Each half holds the rules of BOTH candidate chains (`1..k` in first half, `k+1..depth` in second).
  2. Each half's fair coin picks which chain its facts support on `query_entity`.
  3. The unsupported chain in each half is a near miss: one needed fact at a pre-drawn slot is
     reassigned to a distractor entity, keeping the attribute word in the text without binding to
     `query_entity`.
  4. Each half includes at least one distractor rule that fires for `query_entity` and one that
     nearly fires for `query_entity`.

`generate_problem_v1` is retained strictly as a planted-defect reference so `tests/test_shortcuts.py`
verifies the shortcut battery catches v1 (~100%) and passes v2 (50% +/- 3%).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import re
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from emergent_inference.config import DEFAULT_CONFIG
from emergent_inference.logic import Fact, Rule, forward_chain
from emergent_inference.templates import (
    TemplateFamily,
    get_vocabulary,
    render_derivation_trace,
    render_fact,
    render_query,
    render_rule,
)

TokenCounter = Callable[[str], int]


def approximate_bpe_token_count(text: str) -> int:
    """Conservative pure-Python fallback token counter (words + punctuation)."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def load_gpt2_token_counter(local_tokenizer_dir: Optional[Path] = None) -> TokenCounter:
    """Load exact GPT-2 BPE token counter from local cache directory if present."""
    candidates = []
    if local_tokenizer_dir is not None:
        candidates.append(local_tokenizer_dir)
    repo_cache = Path(__file__).resolve().parents[1] / ".hf_cache" / "gpt2_tokenizer"
    candidates.append(repo_cache)
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    for hub_dir in ("models--gpt2", "models--openai-community--gpt2"):
        snap_root = hf_hub / hub_dir / "snapshots"
        if snap_root.is_dir():
            candidates.extend(sorted(snap_root.glob("*")))

    for path in candidates:
        if path.exists() and (path / "tokenizer.json").exists():
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(path / "tokenizer.json"))
            return lambda s: len(tok.encode(s).ids)

    raise FileNotFoundError(
        "Local GPT-2 tokenizer cache not found at .hf_cache/gpt2_tokenizer. "
        "Run `python scripts/fetch_phase1_assets.py` first or pass an explicit token_counter."
    )


@dataclass(frozen=True)
class HalfTheory:
    """Structured and rendered premises held by one agent."""

    facts: Tuple[Fact, ...]
    rules: Tuple[Rule, ...]
    sentences: Tuple[str, ...]

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


@dataclass(frozen=True)
class SplitProblem:
    """A split two-chain Horn problem with verified 50% single-agent Bayes floor."""

    problem_id: str
    seed: int
    depth: int
    template_family: TemplateFamily
    query: Fact
    query_text: str
    label: Literal["yes", "no"]
    proof_depth: Optional[int]
    first_holder: Literal["A", "B"]
    c_first: Literal[1, 2]
    c_second: Literal[1, 2]
    intermediate_fact: Fact
    agent_a: HalfTheory
    agent_b: HalfTheory
    all_sentences: Tuple[str, ...]
    derivation_text: str
    agent_a_tokens: int
    agent_b_tokens: int
    unsupported_intermediate_fact: Optional[Fact] = None
    break_slot_first: int = 0
    break_slot_second: int = 0
    # Number of backward-chaining rule steps from `query` required to expose the first-half break
    # on a `no` problem (`depth - max(1, break_slot_first)` + 1): ranges from `depth - k + 1` to `depth`.
    no_lookback_steps_needed: Optional[int] = None
    generator_version: str = "v2"

    @property
    def all_premises_text(self) -> str:
        return " ".join(self.all_sentences)

    @property
    def all_facts(self) -> Tuple[Fact, ...]:
        return self.agent_a.facts + self.agent_b.facts

    @property
    def all_rules(self) -> Tuple[Rule, ...]:
        return self.agent_a.rules + self.agent_b.rules

    @property
    def first_half(self) -> HalfTheory:
        return self.agent_a if self.first_holder == "A" else self.agent_b

    @property
    def second_half(self) -> HalfTheory:
        return self.agent_b if self.first_holder == "A" else self.agent_a

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "generator_version": self.generator_version,
            "seed": self.seed,
            "depth": self.depth,
            "template_family": self.template_family,
            "query": asdict(self.query),
            "query_text": self.query_text,
            "label": self.label,
            "proof_depth": self.proof_depth,
            "first_holder": self.first_holder,
            "c_first": self.c_first,
            "c_second": self.c_second,
            "intermediate_fact": asdict(self.intermediate_fact),
            "unsupported_intermediate_fact": (
                asdict(self.unsupported_intermediate_fact)
                if self.unsupported_intermediate_fact is not None
                else None
            ),
            "break_slot_first": self.break_slot_first,
            "break_slot_second": self.break_slot_second,
            "no_lookback_steps_needed": self.no_lookback_steps_needed,
            "agent_a_facts": [asdict(f) for f in self.agent_a.facts],
            "agent_a_rules": [asdict(r) for r in self.agent_a.rules],
            "agent_a_sentences": list(self.agent_a.sentences),
            "agent_b_facts": [asdict(f) for f in self.agent_b.facts],
            "agent_b_rules": [asdict(r) for r in self.agent_b.rules],
            "agent_b_sentences": list(self.agent_b.sentences),
            "all_sentences": list(self.all_sentences),
            "derivation_text": self.derivation_text,
            "agent_a_tokens": self.agent_a_tokens,
            "agent_b_tokens": self.agent_b_tokens,
        }

    @classmethod
    def from_json_dict(cls, d: Dict[str, Any]) -> "SplitProblem":
        unsup = d.get("unsupported_intermediate_fact")
        return cls(
            problem_id=d["problem_id"],
            generator_version=d.get("generator_version", "v2"),
            seed=int(d["seed"]),
            depth=int(d["depth"]),
            template_family=d["template_family"],
            query=Fact(**d["query"]),
            query_text=d["query_text"],
            label=d["label"],
            proof_depth=d["proof_depth"],
            first_holder=d["first_holder"],
            c_first=d["c_first"],
            c_second=d["c_second"],
            intermediate_fact=Fact(**d["intermediate_fact"]),
            unsupported_intermediate_fact=Fact(**unsup) if unsup is not None else None,
            break_slot_first=int(d.get("break_slot_first", 0)),
            break_slot_second=int(d.get("break_slot_second", 0)),
            no_lookback_steps_needed=d.get("no_lookback_steps_needed"),
            agent_a=HalfTheory(
                facts=tuple(Fact(**f) for f in d["agent_a_facts"]),
                rules=tuple(
                    Rule(tuple(r["antecedents"]), r["consequent"]) for r in d["agent_a_rules"]
                ),
                sentences=tuple(d["agent_a_sentences"]),
            ),
            agent_b=HalfTheory(
                facts=tuple(Fact(**f) for f in d["agent_b_facts"]),
                rules=tuple(
                    Rule(tuple(r["antecedents"]), r["consequent"]) for r in d["agent_b_rules"]
                ),
                sentences=tuple(d["agent_b_sentences"]),
            ),
            all_sentences=tuple(d["all_sentences"]),
            derivation_text=d["derivation_text"],
            agent_a_tokens=int(d["agent_a_tokens"]),
            agent_b_tokens=int(d["agent_b_tokens"]),
        )


def _permute_with_indices(items: Sequence[Any], indices: Sequence[int]) -> Tuple[Any, ...]:
    return tuple(items[i] for i in indices)


def _build_v2_half_distractors(
    query_entity: str,
    distractor_entities: Sequence[str],
    distractor_attrs: Sequence[str],
    num_extra_rules: int,
    max_extra_facts: int,
    rng: random.Random,
) -> Tuple[List[Fact], List[Fact], List[Rule]]:
    """Build query-entity firing/near-firing distractors plus extra padding distractors.

    Returns `(mandatory_facts, extra_facts_pool, all_distractor_rules)` where:
      - Triple 0 (`(d0, d1) -> d2`): FIRES for `query_entity` (`Fact(query_entity, d0)` and `d1`).
      - Triple 1 (`(d3, d4) -> d5`): NEARLY FIRES for `query_entity` (`Fact(query_entity, d3)` and
        `Fact(other_entity, d4)`).
      - Triples `2 .. 1 + num_extra_rules`: acyclic background rules over remaining triples.
    """
    max_triples = len(distractor_attrs) // 3
    total_rules = 2 + num_extra_rules
    if total_rules > max_triples:
        raise ValueError(
            f"Need {total_rules} distractor triples, only {max_triples} available in {len(distractor_attrs)} attrs."
        )

    rules: List[Rule] = []
    for r_idx in range(total_rules):
        base = 3 * r_idx
        rules.append(
            Rule(
                (distractor_attrs[base], distractor_attrs[base + 1]),
                distractor_attrs[base + 2],
            )
        )

    near_miss_entity = rng.choice(list(distractor_entities))
    mandatory_facts: List[Fact] = [
        # Firing distractor for query_entity
        Fact(query_entity, distractor_attrs[0]),
        Fact(query_entity, distractor_attrs[1]),
        # Near-firing distractor for query_entity
        Fact(query_entity, distractor_attrs[3]),
        Fact(near_miss_entity, distractor_attrs[4]),
    ]

    # Extra distractor facts on distractor entities (disjoint from mandatory_facts)
    extra_attr_pool = distractor_attrs[6:]
    candidate_pairs = [(e, a) for e in distractor_entities for a in extra_attr_pool]
    rng.shuffle(candidate_pairs)
    extra_facts = [Fact(ent, attr) for ent, attr in candidate_pairs[:max_extra_facts]]

    return mandatory_facts, extra_facts, rules


def generate_problem(
    seed: int,
    depth: int,
    template_family: TemplateFamily = "train",
    token_counter: Optional[TokenCounter] = None,
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
    force_chain_choices: Optional[Tuple[Literal[1, 2], Literal[1, 2]]] = None,
) -> SplitProblem:
    """Deterministically generate one Generator v2 two-chain split Horn problem at `depth` in {1..5}."""
    if not (1 <= depth <= 5):
        raise ValueError(f"Supported depths are 1..5, got {depth}.")

    counter = token_counter if token_counter is not None else load_gpt2_token_counter()
    rng = random.Random(f"emergent-inference:v2:{template_family}:d{depth}:s{seed}")

    entities_vocab, attrs_vocab = get_vocabulary(template_family)
    entities = list(entities_vocab)
    attrs = list(attrs_vocab)
    rng.shuffle(entities)
    rng.shuffle(attrs)

    query_entity = entities[0]
    distractor_entities = entities[1:9]

    # Disjoint attribute allocation:
    # - 1 query_attr
    # - 2 * depth attributes per chain (depth backbone + depth side attributes) -> max 21 at depth 5
    # - Remaining (>= 35 attrs) split across first-half and second-half distractor pools
    cursor = 0
    query_attr = attrs[cursor]
    cursor += 1

    chain_backbone: dict[int, list[str]] = {}
    chain_side: dict[int, list[str]] = {}
    for c in (1, 2):
        chain_backbone[c] = attrs[cursor : cursor + depth] + [query_attr]
        cursor += depth
        chain_side[c] = attrs[cursor : cursor + depth]
        cursor += depth

    remaining = attrs[cursor:]
    mid_rem = len(remaining) // 2
    dist_attrs_first = remaining[:mid_rem]
    dist_attrs_second = remaining[mid_rem:]

    # Split point k: first half has rules 1..k of BOTH chains; second half has rules k+1..depth of BOTH chains.
    k = 0 if depth == 1 else (depth + 1) // 2

    # Shared chain rules in each half (ALWAYS includes BOTH chain 1 and chain 2!)
    first_chain_rules: List[Rule] = []
    second_chain_rules: List[Rule] = []
    for c in (1, 2):
        bb = chain_backbone[c]
        sd = chain_side[c]
        for step_idx in range(1, k + 1):
            first_chain_rules.append(Rule((bb[step_idx - 1], sd[step_idx - 1]), bb[step_idx]))
        for step_idx in range(k + 1, depth + 1):
            second_chain_rules.append(Rule((bb[step_idx - 1], sd[step_idx - 1]), bb[step_idx]))

    # Needed fact attribute slots per chain in each half:
    # - First half: slot 0 is base backbone attr `bb[0]`; slot `s` (1..k) is side attr `sd[s - 1]`.
    # - Second half: slot `s` (0..depth-k-1) is side attr `sd[k + s]`.
    first_needed_attrs: dict[int, list[str]] = {
        c: [chain_backbone[c][0]] + [chain_side[c][s - 1] for s in range(1, k + 1)]
        for c in (1, 2)
    }
    second_needed_attrs: dict[int, list[str]] = {
        c: [chain_side[c][k + s] for s in range(depth - k)]
        for c in (1, 2)
    }

    # Draw break slots and replacement entities BEFORE the chain coins so mirror symmetry is exact.
    break_slot_first = rng.randrange(k + 1)
    break_entity_first = rng.choice(distractor_entities[:4])
    break_slot_second = rng.randrange(depth - k)
    break_entity_second = rng.choice(distractor_entities[4:])

    # Build query-entity firing + near-firing distractors and padding pools
    extra_r_first = min(3, (len(dist_attrs_first) // 3) - 2)
    extra_r_second = min(3, (len(dist_attrs_second) // 3) - 2)
    mand_f1, extra_f1_pool, dist_r1 = _build_v2_half_distractors(
        query_entity, distractor_entities[:4], dist_attrs_first, extra_r_first, 12, rng
    )
    mand_f2, extra_f2_pool, dist_r2 = _build_v2_half_distractors(
        query_entity, distractor_entities[4:], dist_attrs_second, extra_r_second, 12, rng
    )

    first_rules_all = first_chain_rules + dist_r1
    second_rules_all = second_chain_rules + dist_r2

    first_fact_variants = [rng.randrange(6) for _ in range(48)]
    first_rule_variants = [rng.randrange(6) for _ in range(48)]
    second_fact_variants = [rng.randrange(6) for _ in range(48)]
    second_rule_variants = [rng.randrange(6) for _ in range(48)]

    def make_chain_facts_for_half(
        needed_by_chain: dict[int, list[str]],
        supported_chain: int,
        break_slot: int,
        break_ent: str,
    ) -> List[Fact]:
        # Emit chain 1 slots then chain 2 slots at fixed positions prior to random sentence shuffle.
        out_facts: List[Fact] = []
        for c in (1, 2):
            for slot_idx, attr in enumerate(needed_by_chain[c]):
                if c == supported_chain or slot_idx != break_slot:
                    out_facts.append(Fact(query_entity, attr))
                else:
                    out_facts.append(Fact(break_ent, attr))
        return out_facts

    def assemble_half_v2(
        needed_by_chain: dict[int, list[str]],
        break_slot: int,
        break_ent: str,
        mand_facts: list[Fact],
        extra_pool: list[Fact],
        all_rules: list[Rule],
        f_vars: list[int],
        r_vars: list[int],
        n_extra: int,
    ) -> dict[int, tuple[list[Fact], list[Rule], list[str]]]:
        cands: dict[int, tuple[list[Fact], list[Rule], list[str]]] = {}
        for c in (1, 2):
            ch_facts = make_chain_facts_for_half(needed_by_chain, c, break_slot, break_ent)
            facts_c = ch_facts + mand_facts + extra_pool[:n_extra]
            sents_c = [
                render_fact(f, family=template_family, variant=f_vars[i])
                for i, f in enumerate(facts_c)
            ] + [
                render_rule(r, family=template_family, variant=r_vars[j])
                for j, r in enumerate(all_rules)
            ]
            cands[c] = (facts_c, list(all_rules), sents_c)
        return cands

    target_floor = min_premise_tokens + 4
    n_extra_1 = 2
    while n_extra_1 <= len(extra_f1_pool):
        first_cands = assemble_half_v2(
            first_needed_attrs,
            break_slot_first,
            break_entity_first,
            mand_f1,
            extra_f1_pool,
            first_rules_all,
            first_fact_variants,
            first_rule_variants,
            n_extra_1,
        )
        if min(counter(" ".join(first_cands[1][2])), counter(" ".join(first_cands[2][2]))) >= target_floor:
            break
        n_extra_1 += 1
    else:
        raise RuntimeError("Could not reach min_premise_tokens for first half in v2.")

    n_extra_2 = 2
    while n_extra_2 <= len(extra_f2_pool):
        second_cands = assemble_half_v2(
            second_needed_attrs,
            break_slot_second,
            break_entity_second,
            mand_f2,
            extra_f2_pool,
            second_rules_all,
            second_fact_variants,
            second_rule_variants,
            n_extra_2,
        )
        if min(counter(" ".join(second_cands[1][2])), counter(" ".join(second_cands[2][2]))) >= target_floor:
            break
        n_extra_2 += 1
    else:
        raise RuntimeError("Could not reach min_premise_tokens for second half in v2.")

    perm_first = list(range(len(first_cands[1][2])))
    rng.shuffle(perm_first)
    perm_second = list(range(len(second_cands[1][2])))
    rng.shuffle(perm_second)
    perm_all = list(range(len(perm_first) + len(perm_second)))
    rng.shuffle(perm_all)

    first_holder: Literal["A", "B"] = "A" if rng.choice((True, False)) else "B"

    coin_first: Literal[1, 2] = 1 if rng.choice((1, 2)) == 1 else 2
    coin_second: Literal[1, 2] = 1 if rng.choice((1, 2)) == 1 else 2
    c_first, c_second = force_chain_choices if force_chain_choices is not None else (coin_first, coin_second)

    first_facts, first_rules, first_sents_raw = first_cands[c_first]
    second_facts, second_rules, second_sents_raw = second_cands[c_second]

    first_half = HalfTheory(
        facts=tuple(first_facts),
        rules=tuple(first_rules),
        sentences=_permute_with_indices(first_sents_raw, perm_first),
    )
    second_half = HalfTheory(
        facts=tuple(second_facts),
        rules=tuple(second_rules),
        sentences=_permute_with_indices(second_sents_raw, perm_second),
    )

    if first_holder == "A":
        agent_a, agent_b = first_half, second_half
    else:
        agent_a, agent_b = second_half, first_half

    all_sentences = _permute_with_indices(
        list(agent_a.sentences) + list(agent_b.sentences),
        perm_all,
    )

    query = Fact(query_entity, query_attr)
    query_text = render_query(query, family=template_family)
    supported_mid = Fact(query_entity, chain_backbone[c_first][k])
    other_c = 2 if c_first == 1 else 1
    unsupported_mid = Fact(query_entity, chain_backbone[other_c][k])

    # Solver assertions (v2 invariants):
    # 1. Supported intermediate IS derivable from first half alone (in k steps); unsupported is NOT.
    res_sup_mid = forward_chain(first_half.facts, first_half.rules, query=supported_mid)
    res_unsup_mid = forward_chain(first_half.facts, first_half.rules, query=unsupported_mid)
    if not res_sup_mid.entailed or res_sup_mid.depth != k:
        raise AssertionError(
            f"v2 invariant violated: supported intermediate not derived in {k} steps (got {res_sup_mid})."
        )
    if res_unsup_mid.entailed:
        raise AssertionError("v2 invariant violated: unsupported intermediate was derivable in first half.")

    # 2. Neither half alone entails the query.
    if forward_chain(agent_a.facts, agent_a.rules, query=query).entailed:
        raise AssertionError("Split invariant violated: Agent A half alone entailed query.")
    if forward_chain(agent_b.facts, agent_b.rules, query=query).entailed:
        raise AssertionError("Split invariant violated: Agent B half alone entailed query.")

    # 3. Combined theory has exact proof depth `depth` iff c_first == c_second.
    all_facts = agent_a.facts + agent_b.facts
    all_rules = agent_a.rules + agent_b.rules
    res_all = forward_chain(all_facts, all_rules, query=query)
    expected_yes = c_first == c_second
    if res_all.entailed != expected_yes:
        raise AssertionError(
            f"Solver mismatch: expected entailed={expected_yes}, got {res_all.entailed}."
        )
    if expected_yes and res_all.depth != depth:
        raise AssertionError(f"Expected proof depth {depth}, got {res_all.depth}.")

    # Build S-trace derivation (<= 48 tokens at training depths 1..3):
    # Traces the supported chain forward from `query_entity`'s base fact.
    res_mid_all = forward_chain(all_facts, all_rules, query=supported_mid)
    derivation_text = render_derivation_trace(
        query=query,
        entailed=res_all.entailed,
        proof_steps=res_all.proof_steps,
        entity_closure_steps=res_mid_all.proof_steps,
        base_entity_facts=[supported_mid] if k == 0 else [],
    )

    tok_a = counter(agent_a.text)
    tok_b = counter(agent_b.text)
    if tok_a < min_premise_tokens or tok_b < min_premise_tokens:
        raise AssertionError(f"Token floor violated: tok_a={tok_a}, tok_b={tok_b}")

    # On a `no` problem, chain `c_second` is intact in second half (`depth - k` steps) and broken at
    # `break_slot_first` in first half (slot 0 or 1 breaks rule 1 -> needs `depth` lookback steps;
    # slot `s >= 1` breaks rule `s` -> needs `depth - s + 1` lookback steps).
    broken_rule_step_first = 1 if break_slot_first == 0 else break_slot_first
    no_lookback_needed = None if expected_yes else (depth - broken_rule_step_first + 1)

    label: Literal["yes", "no"] = "yes" if res_all.entailed else "no"
    return SplitProblem(
        problem_id=f"v2_{template_family}_d{depth}_s{seed}_c{c_first}{c_second}",
        generator_version="v2",
        seed=seed,
        depth=depth,
        template_family=template_family,
        query=query,
        query_text=query_text,
        label=label,
        proof_depth=res_all.depth,
        first_holder=first_holder,
        c_first=c_first,
        c_second=c_second,
        intermediate_fact=supported_mid,
        unsupported_intermediate_fact=unsupported_mid,
        break_slot_first=break_slot_first,
        break_slot_second=break_slot_second,
        no_lookback_steps_needed=no_lookback_needed,
        agent_a=agent_a,
        agent_b=agent_b,
        all_sentences=all_sentences,
        derivation_text=derivation_text,
        agent_a_tokens=tok_a,
        agent_b_tokens=tok_b,
    )


def mirror_problem_for_agent(
    problem: SplitProblem,
    preserve_agent: Literal["A", "B"],
    token_counter: Optional[TokenCounter] = None,
) -> SplitProblem:
    """Return the equiprobable mirror problem with identical view for `preserve_agent` and opposite label."""
    flip: dict[int, Literal[1, 2]] = {1: 2, 2: 1}
    if preserve_agent == problem.first_holder:
        mirrored_choices = (problem.c_first, flip[problem.c_second])
    else:
        mirrored_choices = (flip[problem.c_first], problem.c_second)

    gen_fn = generate_problem_v1 if problem.generator_version == "v1" else generate_problem
    return gen_fn(
        seed=problem.seed,
        depth=problem.depth,
        template_family=problem.template_family,
        token_counter=token_counter,
        force_chain_choices=mirrored_choices,
    )


def generate_problem_v1(
    seed: int,
    depth: int,
    template_family: TemplateFamily = "train",
    token_counter: Optional[TokenCounter] = None,
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
    force_chain_choices: Optional[Tuple[Literal[1, 2], Literal[1, 2]]] = None,
) -> SplitProblem:
    """Legacy v1 generator kept strictly so `tests/test_shortcuts.py` verifies v1 fails the battery."""
    counter = token_counter if token_counter is not None else approximate_bpe_token_count
    rng = random.Random(f"emergent-inference:v1:{template_family}:d{depth}:s{seed}")

    entities_vocab, attrs_vocab = get_vocabulary(template_family)
    entities = list(entities_vocab)
    attrs = list(attrs_vocab)
    rng.shuffle(entities)
    rng.shuffle(attrs)

    query_entity = entities[0]
    distractor_entities = entities[1:8]
    cursor = 0
    query_attr = attrs[cursor]
    cursor += 1

    chain_backbone: dict[int, list[str]] = {}
    chain_side: dict[int, list[str]] = {}
    for c in (1, 2):
        chain_backbone[c] = attrs[cursor : cursor + depth] + [query_attr]
        cursor += depth
        chain_side[c] = attrs[cursor : cursor + depth]
        cursor += depth

    remaining = attrs[cursor:]
    mid_rem = len(remaining) // 2
    dist_attrs_first = remaining[:mid_rem]
    dist_attrs_second = remaining[mid_rem:]
    k = 0 if depth == 1 else (depth + 1) // 2

    active_first_facts: dict[int, list[Fact]] = {}
    active_first_rules: dict[int, list[Rule]] = {}
    active_second_facts: dict[int, list[Fact]] = {}
    active_second_rules: dict[int, list[Rule]] = {}

    for c in (1, 2):
        bb, sd = chain_backbone[c], chain_side[c]
        ff = [Fact(query_entity, bb[0])]
        fr: list[Rule] = []
        for s_idx in range(1, k + 1):
            ff.append(Fact(query_entity, sd[s_idx - 1]))
            fr.append(Rule((bb[s_idx - 1], sd[s_idx - 1]), bb[s_idx]))
        active_first_facts[c], active_first_rules[c] = ff, fr

        sf, sr = [], []
        for s_idx in range(k + 1, depth + 1):
            sf.append(Fact(query_entity, sd[s_idx - 1]))
            sr.append(Rule((bb[s_idx - 1], sd[s_idx - 1]), bb[s_idx]))
        active_second_facts[c], active_second_rules[c] = sf, sr

    def _v1_dist(d_ents: Sequence[str], d_attrs: Sequence[str]) -> Tuple[List[Fact], List[Rule]]:
        n_r = min(5, len(d_attrs) // 3)
        rs = [Rule((d_attrs[3 * i], d_attrs[3 * i + 1]), d_attrs[3 * i + 2]) for i in range(n_r)]
        pairs = [(e, a) for e in d_ents for a in d_attrs]
        rng.shuffle(pairs)
        return [Fact(e, a) for e, a in pairs[:8]], rs

    df1, dr1 = _v1_dist(distractor_entities[:4], dist_attrs_first)
    df2, dr2 = _v1_dist(distractor_entities[3:], dist_attrs_second)

    first_holder: Literal["A", "B"] = "A" if rng.choice((True, False)) else "B"
    coin1: Literal[1, 2] = 1 if rng.choice((1, 2)) == 1 else 2
    coin2: Literal[1, 2] = 1 if rng.choice((1, 2)) == 1 else 2
    c_first, c_second = force_chain_choices if force_chain_choices is not None else (coin1, coin2)

    f1 = active_first_facts[c_first] + df1
    r1 = active_first_rules[c_first] + dr1
    s1 = [render_fact(f, family=template_family) for f in f1] + [
        render_rule(r, family=template_family) for r in r1
    ]
    f2 = active_second_facts[c_second] + df2
    r2 = active_second_rules[c_second] + dr2
    s2 = [render_fact(f, family=template_family) for f in f2] + [
        render_rule(r, family=template_family) for r in r2
    ]

    h1 = HalfTheory(facts=tuple(f1), rules=tuple(r1), sentences=tuple(s1))
    h2 = HalfTheory(facts=tuple(f2), rules=tuple(r2), sentences=tuple(s2))
    agent_a, agent_b = (h1, h2) if first_holder == "A" else (h2, h1)
    query = Fact(query_entity, query_attr)
    res_all = forward_chain(agent_a.facts + agent_b.facts, agent_a.rules + agent_b.rules, query=query)
    label: Literal["yes", "no"] = "yes" if res_all.entailed else "no"

    return SplitProblem(
        problem_id=f"v1_{template_family}_d{depth}_s{seed}_c{c_first}{c_second}",
        generator_version="v1",
        seed=seed,
        depth=depth,
        template_family=template_family,
        query=query,
        query_text=render_query(query, family=template_family),
        label=label,
        proof_depth=res_all.depth,
        first_holder=first_holder,
        c_first=c_first,
        c_second=c_second,
        intermediate_fact=Fact(query_entity, chain_backbone[c_first][k]),
        agent_a=agent_a,
        agent_b=agent_b,
        all_sentences=agent_a.sentences + agent_b.sentences,
        derivation_text="",
        agent_a_tokens=max(min_premise_tokens, counter(agent_a.text)),
        agent_b_tokens=max(min_premise_tokens, counter(agent_b.text)),
    )


def write_problems_jsonl(problems: Iterable[SplitProblem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p.to_json_dict(), sort_keys=True) + "\n")


def read_problems_jsonl(path: Path) -> List[SplitProblem]:
    with path.open("r", encoding="utf-8") as f:
        return [SplitProblem.from_json_dict(json.loads(line)) for line in f if line.strip()]
