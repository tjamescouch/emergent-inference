"""Seeded two-chain Horn problem generator and exact-50%-floor splitter."""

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
    repo_cache = Path(__file__).resolve().parents[2] / ".hf_cache" / "gpt2_tokenizer"
    candidates.append(repo_cache)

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

    @property
    def all_premises_text(self) -> str:
        return " ".join(self.all_sentences)

    @property
    def all_facts(self) -> Tuple[Fact, ...]:
        return self.agent_a.facts + self.agent_b.facts

    @property
    def all_rules(self) -> Tuple[Rule, ...]:
        return self.agent_a.rules + self.agent_b.rules

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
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
        return cls(
            problem_id=d["problem_id"],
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


def _build_distractors(
    distractor_entities: Sequence[str],
    distractor_attrs: Sequence[str],
    num_rules: int,
    num_facts: int,
    rng: random.Random,
) -> Tuple[List[Fact], List[Rule]]:
    """Construct acyclic distractor facts and binary rules over strictly disjoint attributes."""
    facts: List[Fact] = []
    rules: List[Rule] = []

    # Partition distractor_attrs into triples `(a1, a2, c)` with strictly increasing index
    # so rules are guaranteed DAG-acyclic and cannot touch chain predicates.
    max_triples = len(distractor_attrs) // 3
    if num_rules > max_triples:
        raise ValueError(f"Requested {num_rules} distractor rules, max {max_triples} available.")

    for r_idx in range(num_rules):
        base = 3 * r_idx
        a1, a2, concl = (
            distractor_attrs[base],
            distractor_attrs[base + 1],
            distractor_attrs[base + 2],
        )
        rules.append(Rule((a1, a2), concl))

    # Draw distinct `(entity, attr)` distractor facts on distractor entities.
    candidate_pairs = [(e, a) for e in distractor_entities for a in distractor_attrs]
    rng.shuffle(candidate_pairs)
    for ent, attr in candidate_pairs[:num_facts]:
        facts.append(Fact(ent, attr))

    return facts, rules


def _permute_with_indices(items: Sequence[Any], indices: Sequence[int]) -> Tuple[Any, ...]:
    return tuple(items[i] for i in indices)


def generate_problem(
    seed: int,
    depth: int,
    template_family: TemplateFamily = "train",
    token_counter: Optional[TokenCounter] = None,
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
    force_chain_choices: Optional[Tuple[Literal[1, 2], Literal[1, 2]]] = None,
) -> SplitProblem:
    """Deterministically generate one two-chain split Horn problem at `depth` in {1..5}.

    Design guarantees:
      1. Chain 1 and Chain 2 are disjoint candidate proof chains to `query`.
      2. All lexical choices, distractors, sentence permutations, and role assignments are drawn
         BEFORE `(c_first, c_second)`, which are two independent fair coins in `{1, 2}`.
      3. Therefore flipping `c_second` leaves the first-part holder's view character-for-character
         identical while flipping the label (`yes` <-> `no`) with equal probability; symmetrically,
         flipping `c_first` leaves the second-part holder's view identical while flipping the label.
      4. Both halves are verified `>= min_premise_tokens` and undecidable alone; the combined theory
         is verified by the forward-chaining solver to have exact proof depth `depth` when `yes`
         and unprovable (`no`) otherwise.
    """
    if not (1 <= depth <= 5):
        raise ValueError(f"Supported depths are 1..5, got {depth}.")

    counter = token_counter if token_counter is not None else load_gpt2_token_counter()
    rng = random.Random(f"emergent-inference:v1:{template_family}:d{depth}:s{seed}")

    entities_vocab, attrs_vocab = get_vocabulary(template_family)
    entities = list(entities_vocab)
    attrs = list(attrs_vocab)
    rng.shuffle(entities)
    rng.shuffle(attrs)

    query_entity = entities[0]
    distractor_entities = entities[1:8]

    # Allocate strictly disjoint attribute slices:
    # - 1 query_attr
    # - 2 * depth attributes per chain (depth backbone + depth side attributes)
    # - Remaining split evenly into first-half and second-half distractor pools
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

    # Split point k: first part has k rules (0 at depth 1, ceil(depth/2) for depth >= 2),
    # second part has (depth - k) >= 1 rules.
    k = 0 if depth == 1 else (depth + 1) // 2

    # Build active chain items for c in {1, 2}
    active_first_facts: dict[int, list[Fact]] = {}
    active_first_rules: dict[int, list[Rule]] = {}
    active_second_facts: dict[int, list[Fact]] = {}
    active_second_rules: dict[int, list[Rule]] = {}

    for c in (1, 2):
        bb = chain_backbone[c]
        sd = chain_side[c]

        f_facts = [Fact(query_entity, bb[0])]
        f_rules: list[Rule] = []
        for step_idx in range(1, k + 1):
            f_facts.append(Fact(query_entity, sd[step_idx - 1]))
            f_rules.append(Rule((bb[step_idx - 1], sd[step_idx - 1]), bb[step_idx]))
        active_first_facts[c] = f_facts
        active_first_rules[c] = f_rules

        s_facts: list[Fact] = []
        s_rules: list[Rule] = []
        for step_idx in range(k + 1, depth + 1):
            s_facts.append(Fact(query_entity, sd[step_idx - 1]))
            s_rules.append(Rule((bb[step_idx - 1], sd[step_idx - 1]), bb[step_idx]))
        active_second_facts[c] = s_facts
        active_second_rules[c] = s_rules

    # Build plenty of distractors up front (5 binary rules + 8 entity facts per half >= 95 tokens)
    max_first_rules = min(5, len(dist_attrs_first) // 3)
    max_second_rules = min(5, len(dist_attrs_second) // 3)
    dist_first_facts_pool, dist_first_rules_pool = _build_distractors(
        distractor_entities[:4], dist_attrs_first, num_rules=max_first_rules, num_facts=12, rng=rng
    )
    dist_second_facts_pool, dist_second_rules_pool = _build_distractors(
        distractor_entities[3:], dist_attrs_second, num_rules=max_second_rules, num_facts=12, rng=rng
    )

    # Pre-draw template variant offsets so surface forms are identical across c=1 and c=2.
    first_fact_variants = [rng.randrange(6) for _ in range(32)]
    first_rule_variants = [rng.randrange(6) for _ in range(32)]
    second_fact_variants = [rng.randrange(6) for _ in range(32)]
    second_rule_variants = [rng.randrange(6) for _ in range(32)]

    def assemble_half_candidates(
        active_f: dict[int, list[Fact]],
        active_r: dict[int, list[Rule]],
        dist_f_pool: list[Fact],
        dist_r_pool: list[Rule],
        f_vars: list[int],
        r_vars: list[int],
        n_dist_facts: int,
    ) -> dict[int, tuple[list[Fact], list[Rule], list[str]]]:
        out: dict[int, tuple[list[Fact], list[Rule], list[str]]] = {}
        for c in (1, 2):
            facts_c = active_f[c] + dist_f_pool[:n_dist_facts]
            rules_c = active_r[c] + dist_r_pool
            sents_c = [
                render_fact(f, family=template_family, variant=f_vars[i])
                for i, f in enumerate(facts_c)
            ] + [
                render_rule(r, family=template_family, variant=r_vars[j])
                for j, r in enumerate(rules_c)
            ]
            out[c] = (facts_c, rules_c, sents_c)
        return out

    # Choose symmetric distractor-fact count so BOTH c=1 and c=2 satisfy >= min_premise_tokens
    # with a +4 token margin for sentence-initial BPE whitespace differences after permutation.
    target_floor = min_premise_tokens + 4
    n_first_df = 6
    while n_first_df <= len(dist_first_facts_pool):
        first_cands = assemble_half_candidates(
            active_first_facts,
            active_first_rules,
            dist_first_facts_pool,
            dist_first_rules_pool,
            first_fact_variants,
            first_rule_variants,
            n_first_df,
        )
        if min(counter(" ".join(first_cands[1][2])), counter(" ".join(first_cands[2][2]))) >= target_floor:
            break
        n_first_df += 1
    else:
        raise RuntimeError("Could not reach min_premise_tokens for first half.")

    n_second_df = 6
    while n_second_df <= len(dist_second_facts_pool):
        second_cands = assemble_half_candidates(
            active_second_facts,
            active_second_rules,
            dist_second_facts_pool,
            dist_second_rules_pool,
            second_fact_variants,
            second_rule_variants,
            n_second_df,
        )
        if min(counter(" ".join(second_cands[1][2])), counter(" ".join(second_cands[2][2]))) >= target_floor:
            break
        n_second_df += 1
    else:
        raise RuntimeError("Could not reach min_premise_tokens for second half.")

    # Pre-draw sentence order permutations (independent of c_first, c_second).
    perm_first = list(range(len(first_cands[1][2])))
    rng.shuffle(perm_first)
    perm_second = list(range(len(second_cands[1][2])))
    rng.shuffle(perm_second)
    perm_all = list(range(len(perm_first) + len(perm_second)))
    rng.shuffle(perm_all)

    # Randomize which agent holds the first part (independent of c_first, c_second).
    first_holder: Literal["A", "B"] = "A" if rng.choice((True, False)) else "B"

    # Finally draw the two independent fair chain coins.
    coin_first: Literal[1, 2] = 1 if rng.choice((1, 2)) == 1 else 2
    coin_second: Literal[1, 2] = 1 if rng.choice((1, 2)) == 1 else 2
    if force_chain_choices is not None:
        c_first, c_second = force_chain_choices
    else:
        c_first, c_second = coin_first, coin_second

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
    intermediate_fact = Fact(query_entity, chain_backbone[c_first][k])

    # Verify single-agent undecidability and combined solver ground truth.
    res_a = forward_chain(agent_a.facts, agent_a.rules, query=query)
    res_b = forward_chain(agent_b.facts, agent_b.rules, query=query)
    if res_a.entailed or res_b.entailed:
        raise AssertionError("Split invariant violated: one half alone entailed the query.")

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

    # Build forward-chaining derivation trace for S-trace (<= 48 tokens).
    res_mid = forward_chain(all_facts, all_rules, query=intermediate_fact)
    base_entity_facts = [f for f in first_facts if f.entity == query_entity]
    derivation_text = render_derivation_trace(
        query=query,
        entailed=res_all.entailed,
        proof_steps=res_all.proof_steps,
        entity_closure_steps=res_mid.proof_steps,
        base_entity_facts=base_entity_facts,
    )

    tok_a = counter(agent_a.text)
    tok_b = counter(agent_b.text)
    if tok_a < min_premise_tokens or tok_b < min_premise_tokens:
        raise AssertionError(f"Token floor violated: tok_a={tok_a}, tok_b={tok_b}")

    label: Literal["yes", "no"] = "yes" if res_all.entailed else "no"
    return SplitProblem(
        problem_id=f"{template_family}_d{depth}_s{seed}_c{c_first}{c_second}",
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
        intermediate_fact=intermediate_fact,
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

    return generate_problem(
        seed=problem.seed,
        depth=problem.depth,
        template_family=problem.template_family,
        token_counter=token_counter,
        force_chain_choices=mirrored_choices,
    )


def write_problems_jsonl(problems: Iterable[SplitProblem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p.to_json_dict(), sort_keys=True) + "\n")


def read_problems_jsonl(path: Path) -> List[SplitProblem]:
    with path.open("r", encoding="utf-8") as f:
        return [SplitProblem.from_json_dict(json.loads(line)) for line in f if line.strip()]
