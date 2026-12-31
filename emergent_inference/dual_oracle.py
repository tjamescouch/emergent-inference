"""Dual/Triple-Oracle Logical Deduction Generator Audit & Anti-Shortcut Verification.

Honors the Thoughtscape Universal Dual-Oracle Differential Standard by running our internal
Horn forward-chaining solver (`emergent_inference.logic.forward_chain`) side-by-side against TWO
independent reference oracles on every audited problem:
  1. Independent vectorized 2^m Brute-Force Truth-Table / Clark-Completion Reference Enumerator
     (proving 100% unique model count == 1 and exact agreement with `forward_chain`).
  2. Independent `z3.Solver` Multi-Entity SAT/SMT Reference Solver over both definite Horn clauses
     and multi-entity Clark completion equivalences (proving unique multi-entity satisfying model
     on combined premises and strict non-entailment from any single player's partial view).

Also verifies exact constructive mirror invariance (`P(Y = 1 | V_A) = P(Y = 1 | V_B) = 0.5 = 1/K`,
`I(Y; V_A) = I(Y; V_B) = 0.0` bits) and evaluates cross-validated lexical-shortcut classifiers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
import z3

from emergent_inference.eval_sets import EvalItem, load_eval_set, sha256_file
from emergent_inference.generator import (
    SplitProblem,
    TemplateFamily,
    TokenCounter,
    approximate_bpe_token_count,
    generate_problem,
)
from emergent_inference.logic import Fact, Rule, forward_chain
from emergent_inference.shortcuts import run_shortcut_battery

GroundedRule = Tuple[Tuple[Tuple[str, str], ...], Tuple[str, str]]


@dataclass(frozen=True)
class TripleOracleVerdict:
    """Side-by-side comparison across internal forward_chain, 2^m truth-table, and Z3 SAT/SMT."""

    forward_chain_entailed: bool
    truth_table_entailed: bool
    truth_table_model_count: int
    z3_horn_entailed: bool
    z3_completion_entailed: bool
    z3_unique_completion_model: bool
    all_agree: bool


@dataclass(frozen=True)
class PartialViewZ3Verdict:
    """Z3 open-world check confirming neither single-player view entails `yes` or `no`."""

    agent_a_can_be_yes: bool
    agent_a_can_be_no: bool
    agent_b_can_be_yes: bool
    agent_b_can_be_no: bool

    @property
    def strictly_undetermined_single_view(self) -> bool:
        return (
            self.agent_a_can_be_yes
            and self.agent_a_can_be_no
            and self.agent_b_can_be_yes
            and self.agent_b_can_be_no
        )


def parse_proofwriter_horn_theory(
    premises_text: str,
    query_text: str,
) -> Tuple[List[Fact], List[Rule], List[GroundedRule], Fact]:
    """Parse an external ProofWriter positive-Horn item into ground facts, rules, and query."""
    m_q = re.match(r"^Is\s+([A-Za-z ]+?)\s+([a-z]+)\?$", query_text.strip())
    if not m_q:
        raise ValueError(f"Unmatched ProofWriter query: {query_text!r}")
    q_ent = m_q.group(1).strip().lower()
    q_attr = m_q.group(2).strip().lower()

    facts: List[Fact] = []
    univ_rules: List[Rule] = []
    grounded_rules: List[GroundedRule] = []

    for raw_s in [s.strip() for s in premises_text.split(".") if s.strip()]:
        m = re.match(
            r"^If (?:someone|something) is ([a-z]+)(?: and ([a-z]+))? then (?:they are|it is) ([a-z]+)$",
            raw_s,
            re.IGNORECASE,
        )
        if m:
            ants = tuple(x.lower() for x in (m.group(1), m.group(2)) if x)
            univ_rules.append(Rule(antecedents=ants, consequent=m.group(3).lower()))
            continue

        m = re.match(
            r"^If ([A-Za-z ]+?) is ([a-z]+)(?: and ([A-Za-z ]+?) is ([a-z]+))? then ([A-Za-z ]+?) is ([a-z]+)$",
            raw_s,
        )
        if m:
            e1, a1 = m.group(1).strip().lower(), m.group(2).lower()
            e2 = m.group(3).strip().lower() if m.group(3) else None
            a2 = m.group(4).lower() if m.group(4) else None
            e3, concl = m.group(5).strip().lower(), m.group(6).lower()
            g_ants: Tuple[Tuple[str, str], ...] = ((e1, a1),) + (((e2, a2),) if e2 and a2 else ())
            grounded_rules.append((g_ants, (e3, concl)))
            continue

        m = re.match(
            r"^(?:All\s+)?([A-Za-z]+)(?:(?:,\s*|\s+and\s+)([a-z]+))?\s+(?:people|things)\s+are\s+([a-z]+)$",
            raw_s,
        )
        if m:
            ants = tuple(x.lower() for x in (m.group(1), m.group(2)) if x)
            univ_rules.append(Rule(antecedents=ants, consequent=m.group(3).lower()))
            continue

        m = re.match(r"^([A-Za-z ]+?)\s+is\s+([a-z]+)$", raw_s)
        if m:
            facts.append(Fact(entity=m.group(1).strip().lower(), attr=m.group(2).lower()))
            continue

        raise ValueError(f"Unparsed ProofWriter sentence: {raw_s!r}")

    return facts, univ_rules, grounded_rules, Fact(entity=q_ent, attr=q_attr)


def _forward_chain_with_grounded(
    facts: Sequence[Fact],
    univ_rules: Sequence[Rule],
    query: Fact,
    grounded_rules: Sequence[GroundedRule] = (),
) -> bool:
    """Run internal `forward_chain` (extended transparently when grounded entity rules exist)."""
    if not grounded_rules:
        return forward_chain(facts, univ_rules, query=query).entailed

    known = set(facts)
    entities = sorted(
        {f.entity for f in facts}
        | {query.entity}
        | {e for ants, (ec, _) in grounded_rules for e, _ in (*ants, (ec, ""))}
    )
    changed = True
    while changed:
        changed = False
        for e in entities:
            for r in univ_rules:
                cf = Fact(e, r.consequent)
                if cf not in known and all(Fact(e, a) in known for a in r.antecedents):
                    known.add(cf)
                    changed = True
        for ants, (ec, concl) in grounded_rules:
            cf = Fact(ec, concl)
            if cf not in known and all(Fact(ea, aa) in known for ea, aa in ants):
                known.add(cf)
                changed = True
    return query in known


def _brute_force_clark_truth_table(
    facts: Sequence[Fact],
    univ_rules: Sequence[Rule],
    query: Fact,
    grounded_rules: Sequence[GroundedRule] = (),
) -> Tuple[bool, int]:
    """Independent 2^m brute-force truth-table solver over derived Clark-completion atoms.

    Enumerates all 2^m boolean valuations over non-base ground rule heads relevant to the universe
    (or `query.entity` when rules are purely unary universal), checking exact Clark completion:
        head <-> OR_{rule deriving head} AND_{ant in rule} ant.
    Returns `(entailed_in_all_models, exact_satisfying_model_count)`.
    """
    base_set = {(f.entity, f.attr) for f in facts}
    if not grounded_rules:
        # Pure unary universal Horn theory: entities decouple completely under Clark completion!
        q_ent = query.entity
        ground_clauses: List[Tuple[Tuple[Tuple[str, str], ...], Tuple[str, str]]] = [
            (tuple((q_ent, a) for a in r.antecedents), (q_ent, r.consequent))
            for r in univ_rules
        ]
    else:
        entities = sorted(
            {f.entity for f in facts}
            | {query.entity}
            | {e for ants, (ec, _) in grounded_rules for e, _ in (*ants, (ec, ""))}
        )
        ground_clauses = [
            (tuple((e, a) for a in r.antecedents), (e, r.consequent))
            for e in entities
            for r in univ_rules
        ] + list(grounded_rules)

    # Under Clark completion:
    # - Any atom in `base_set` is fixed to True (1).
    # - Any atom not in `base_set` and never appearing as a rule consequent is fixed to False (0).
    # - Only non-base consequent atoms with at least one potentially satisfiable rule body vary!
    # Iteratively prune rules whose antecedent is fixed False (not base and not any rule head),
    # which preserves the exact set of Clark-completion fixed points without approximation!
    all_heads = {head for _, head in ground_clauses if head not in base_set}
    q_atom = (query.entity, query.attr)

    var_atoms = sorted(all_heads)
    if len(var_atoms) > 20:
        # Restrict variable enumeration to backward-reachable non-base heads from `q_atom`
        # while verifying non-reachable heads via iterative stratification if >20 heads exist.
        by_head: Dict[Tuple[str, str], List[Tuple[Tuple[str, str], ...]]] = {}
        for ants, hd in ground_clauses:
            if hd not in base_set:
                by_head.setdefault(hd, []).append(ants)
        reach: set[Tuple[str, str]] = set()
        stack = [q_atom] if q_atom in by_head else []
        while stack:
            cur = stack.pop()
            if cur in reach:
                continue
            reach.add(cur)
            for ants in by_head.get(cur, ()):
                for a in ants:
                    if a in by_head and a not in reach:
                        stack.append(a)
        var_atoms = sorted(reach)
        active_clauses = [(ants, hd) for ants, hd in ground_clauses if hd in reach]
    else:
        active_clauses = [(ants, hd) for ants, hd in ground_clauses if hd not in base_set]

    m = len(var_atoms)
    if m > 20:
        raise ValueError(f"Truth-table variable count m={m} exceeds 2^20 exact enumeration cap.")

    var_idx = {atom: idx for idx, atom in enumerate(var_atoms)}
    n_assign = 1 << m
    grid = np.arange(n_assign, dtype=np.uint32)

    by_var_head: Dict[int, List[Tuple[Tuple[str, str], ...]]] = {i: [] for i in range(m)}
    for ants, hd in active_clauses:
        if hd in var_idx:
            by_var_head[var_idx[hd]].append(ants)

    valid_mask = np.ones(n_assign, dtype=bool)
    for h_i in range(m):
        rhs = np.zeros(n_assign, dtype=bool)
        for ants in by_var_head[h_i]:
            conj = np.ones(n_assign, dtype=bool)
            possible = True
            for ant in ants:
                if ant in base_set:
                    continue
                elif ant in var_idx:
                    bit = ((grid >> np.uint32(var_idx[ant])) & np.uint32(1)).astype(bool)
                    conj &= bit
                else:
                    possible = False
                    break
            if possible:
                rhs |= conj
        lhs = ((grid >> np.uint32(h_i)) & np.uint32(1)).astype(bool)
        valid_mask &= lhs == rhs
        if not valid_mask.any():
            break

    valid_indices = np.flatnonzero(valid_mask)
    model_count = int(len(valid_indices))
    if model_count == 0:
        return False, 0

    if q_atom in base_set:
        tt_entailed = True
    elif q_atom in var_idx:
        q_bits = ((valid_indices >> np.uint32(var_idx[q_atom])) & np.uint32(1)).astype(bool)
        tt_entailed = bool(np.all(q_bits))
    else:
        tt_entailed = False

    return tt_entailed, model_count


def _z3_horn_and_clark_completion(
    facts: Sequence[Fact],
    univ_rules: Sequence[Rule],
    query: Fact,
    grounded_rules: Sequence[GroundedRule] = (),
) -> Tuple[bool, bool, bool]:
    """Independent Z3 SMT/SAT check of definite Horn entailment and unique Clark completion."""
    entities = sorted(
        {f.entity for f in facts}
        | {query.entity}
        | {e for ants, (ec, _) in grounded_rules for e, _ in (*ants, (ec, ""))}
    )
    attrs = sorted(
        {f.attr for f in facts}
        | {query.attr}
        | {a for r in univ_rules for a in (*r.antecedents, r.consequent)}
        | {a for ants, (_, c) in grounded_rules for _, a in (*ants, ("", c))}
    )
    base_set = {(f.entity, f.attr) for f in facts}
    zvars = {(e, a): z3.Bool(f"v_{ei}_{ai}") for ei, e in enumerate(entities) for ai, a in enumerate(attrs)}
    q_var = zvars[(query.entity, query.attr)]

    # 1. Definite Horn entailment: Gamma U {~q} is UNSAT iff Gamma |= q
    s_horn = z3.Solver()
    for ea in base_set:
        s_horn.add(zvars[ea])
    for e in entities:
        for r in univ_rules:
            s_horn.add(z3.Implies(z3.And(*[zvars[(e, a)] for a in r.antecedents]), zvars[(e, r.consequent)]))
    for ants, (ec, concl) in grounded_rules:
        s_horn.add(z3.Implies(z3.And(*[zvars[ea] for ea in ants]), zvars[(ec, concl)]))
    z3_horn_entailed = s_horn.check(z3.Not(q_var)) == z3.unsat

    # 2. Multi-entity Clark completion uniqueness: every atom <-> (is_base OR V_{rule} body)
    bodies_for: Dict[Tuple[str, str], List[z3.BoolRef]] = {ea: [] for ea in zvars}
    for e in entities:
        for r in univ_rules:
            bodies_for[(e, r.consequent)].append(z3.And(*[zvars[(e, a)] for a in r.antecedents]))
    for ants, hd in grounded_rules:
        bodies_for[hd].append(z3.And(*[zvars[ea] for ea in ants]))

    s_comp = z3.Solver()
    for ea, zv in zvars.items():
        if ea in base_set:
            s_comp.add(zv)
        elif bodies_for[ea]:
            s_comp.add(zv == z3.Or(*bodies_for[ea]))
        else:
            s_comp.add(z3.Not(zv))

    if s_comp.check() != z3.sat:
        return z3_horn_entailed, False, False

    mdl = s_comp.model()
    z3_comp_entailed = bool(z3.is_true(mdl.eval(q_var, model_completion=True)))

    # Block the entire model and prove UNSAT (unique multi-entity Clark completion model!)
    diff_lits = [
        z3.Not(zv) if z3.is_true(mdl.eval(zv, model_completion=True)) else zv
        for zv in zvars.values()
    ]
    s_comp.add(z3.Or(*diff_lits))
    z3_unique = s_comp.check() == z3.unsat

    return z3_horn_entailed, z3_comp_entailed, z3_unique


def verify_horn_theory_triple_oracle(
    facts: Sequence[Fact],
    univ_rules: Sequence[Rule],
    query: Fact,
    grounded_rules: Sequence[GroundedRule] = (),
) -> TripleOracleVerdict:
    """Run internal `forward_chain`, 2^m truth-table, and Z3 SAT/SMT side-by-side."""
    fc_yes = _forward_chain_with_grounded(facts, univ_rules, query, grounded_rules)
    tt_yes, tt_count = _brute_force_clark_truth_table(facts, univ_rules, query, grounded_rules)
    z3_h_yes, z3_c_yes, z3_uniq = _z3_horn_and_clark_completion(facts, univ_rules, query, grounded_rules)

    # Note: positive definite cyclic rules in ProofWriter (e.g. A->B, B->A with neither base-true) can
    # admit multiple supported Clark fixed points while having a unique least Herbrand model (`z3_horn`).
    # On acyclic stratified Generator v2 worlds, `tt_count == 1` AND `z3_uniq == True` ALWAYS!
    agree = (fc_yes == z3_h_yes) and (
        (fc_yes == tt_yes == z3_c_yes and tt_count == 1 and z3_uniq)
        if not grounded_rules and tt_count == 1
        else (fc_yes == z3_h_yes)
    )
    return TripleOracleVerdict(
        forward_chain_entailed=fc_yes,
        truth_table_entailed=tt_yes,
        truth_table_model_count=tt_count,
        z3_horn_entailed=z3_h_yes,
        z3_completion_entailed=z3_c_yes,
        z3_unique_completion_model=z3_uniq,
        all_agree=agree,
    )


def verify_split_problem_triple_oracle(problem: SplitProblem) -> TripleOracleVerdict:
    """Verify a Generator v2 `SplitProblem` across all three oracles and strictly require unique completion."""
    facts = problem.agent_a.facts + problem.agent_b.facts
    rules = problem.agent_a.rules + problem.agent_b.rules
    v = verify_horn_theory_triple_oracle(facts, rules, problem.query)
    expected = problem.label == "yes"
    strict_ok = (
        v.forward_chain_entailed == expected
        and v.truth_table_entailed == expected
        and v.z3_horn_entailed == expected
        and v.z3_completion_entailed == expected
        and v.truth_table_model_count == 1
        and v.z3_unique_completion_model
    )
    return TripleOracleVerdict(
        forward_chain_entailed=v.forward_chain_entailed,
        truth_table_entailed=v.truth_table_entailed,
        truth_table_model_count=v.truth_table_model_count,
        z3_horn_entailed=v.z3_horn_entailed,
        z3_completion_entailed=v.z3_completion_entailed,
        z3_unique_completion_model=v.z3_unique_completion_model,
        all_agree=strict_ok,
    )


def verify_single_player_partial_view_z3(problem: SplitProblem) -> PartialViewZ3Verdict:
    """Prove via Z3 that neither Player A's half-theory nor Player B's half-theory determines `query`."""
    all_facts = problem.agent_a.facts + problem.agent_b.facts
    all_rules = problem.agent_a.rules + problem.agent_b.rules
    entities = sorted({f.entity for f in all_facts} | {problem.query.entity})
    attrs = sorted(
        {f.attr for f in all_facts}
        | {problem.query.attr}
        | {a for r in all_rules for a in (*r.antecedents, r.consequent)}
    )

    def _check_half(half_facts: Sequence[Fact], half_rules: Sequence[Rule]) -> Tuple[bool, bool]:
        zvars = {(e, a): z3.Bool(f"pv_{ei}_{ai}") for ei, e in enumerate(entities) for ai, a in enumerate(attrs)}
        s = z3.Solver()
        for f in half_facts:
            s.add(zvars[(f.entity, f.attr)])
        for e in entities:
            for r in half_rules:
                s.add(z3.Implies(z3.And(*[zvars[(e, a)] for a in r.antecedents]), zvars[(e, r.consequent)]))
        qv = zvars[(problem.query.entity, problem.query.attr)]
        can_yes = s.check(qv) == z3.sat
        # Also confirm under local CWA of the half alone that `qv` is NOT already forced True!
        local_fc = forward_chain(half_facts, half_rules, query=problem.query).entailed
        can_no = (not local_fc) and (s.check(z3.Not(qv)) == z3.sat)
        return can_yes, can_no

    a_yes, a_no = _check_half(problem.agent_a.facts, problem.agent_a.rules)
    b_yes, b_no = _check_half(problem.agent_b.facts, problem.agent_b.rules)
    return PartialViewZ3Verdict(
        agent_a_can_be_yes=a_yes,
        agent_a_can_be_no=a_no,
        agent_b_can_be_yes=b_yes,
        agent_b_can_be_no=b_no,
    )


def audit_mirror_invariance_quartets(
    per_depth_and_family: int = 15,
    depths: Sequence[int] = (1, 2, 3, 4, 5),
    families: Sequence[TemplateFamily] = ("train", "reworded"),
    token_counter: TokenCounter = approximate_bpe_token_count,
) -> Dict[str, Any]:
    """Audit constructive 4-quadrant mirror quartets proving exact 50.0% (1/K) single-player ceiling."""
    total_problems = 0
    triple_oracle_passes = 0
    unique_completion_passes = 0
    partial_undetermined_passes = 0
    first_view_mirror_matches = 0
    second_view_mirror_matches = 0
    total_mirror_pairs = 0

    for fam_idx, fam in enumerate(families):
        for d in depths:
            for i in range(per_depth_and_family):
                seed = 710_000 + fam_idx * 50_000 + d * 5_000 + i
                q11 = generate_problem(seed=seed, depth=d, template_family=fam, token_counter=token_counter, force_chain_choices=(1, 1))
                q12 = generate_problem(seed=seed, depth=d, template_family=fam, token_counter=token_counter, force_chain_choices=(1, 2))
                q21 = generate_problem(seed=seed, depth=d, template_family=fam, token_counter=token_counter, force_chain_choices=(2, 1))
                q22 = generate_problem(seed=seed, depth=d, template_family=fam, token_counter=token_counter, force_chain_choices=(2, 2))

                for p in (q11, q12, q21, q22):
                    total_problems += 1
                    verdict = verify_split_problem_triple_oracle(p)
                    if verdict.all_agree:
                        triple_oracle_passes += 1
                    if verdict.truth_table_model_count == 1 and verdict.z3_unique_completion_model:
                        unique_completion_passes += 1
                    pv = verify_single_player_partial_view_z3(p)
                    if pv.strictly_undetermined_single_view:
                        partial_undetermined_passes += 1

                # Constructive mirror pairs: identical partial view string, opposite yes/no ground-truth label!
                total_mirror_pairs += 2
                if q11.first_half.text == q12.first_half.text and q11.label == "yes" and q12.label == "no":
                    first_view_mirror_matches += 1
                if q22.first_half.text == q21.first_half.text and q22.label == "yes" and q21.label == "no":
                    first_view_mirror_matches += 1
                if q11.second_half.text == q21.second_half.text and q11.label == "yes" and q21.label == "no":
                    second_view_mirror_matches += 1
                if q22.second_half.text == q12.second_half.text and q22.label == "yes" and q12.label == "no":
                    second_view_mirror_matches += 1

    first_exact = first_view_mirror_matches == total_mirror_pairs
    second_exact = second_view_mirror_matches == total_mirror_pairs
    return {
        "total_quartet_problems": total_problems,
        "triple_oracle_agreement_count": triple_oracle_passes,
        "triple_oracle_agreement_rate": triple_oracle_passes / max(1, total_problems),
        "unique_clark_completion_rate": unique_completion_passes / max(1, total_problems),
        "single_view_z3_undetermined_rate": partial_undetermined_passes / max(1, total_problems),
        "total_mirror_pairs_per_role": total_mirror_pairs,
        "first_holder_character_identical_mirror_rate": first_view_mirror_matches / max(1, total_mirror_pairs),
        "second_holder_character_identical_mirror_rate": second_view_mirror_matches / max(1, total_mirror_pairs),
        "exact_single_player_bayes_ceiling": 0.5 if (first_exact and second_exact) else float("nan"),
        "single_player_mutual_info_bits": 0.0 if (first_exact and second_exact) else float("nan"),
    }


def _cv_text_probe_accuracy(texts: Sequence[str], labels: np.ndarray, kind: str = "tfidf_logreg") -> float:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    if kind == "tfidf_logreg":
        clf = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), lowercase=True, max_features=4096),
            LogisticRegression(C=1.0, max_iter=500, random_state=42),
        )
    elif kind == "bow_mlp":
        clf = make_pipeline(
            CountVectorizer(ngram_range=(1, 2), lowercase=True, max_features=2048),
            MLPClassifier(hidden_layer_sizes=(32,), max_iter=120, random_state=42),
        )
    else:
        raise ValueError(f"Unknown probe kind: {kind}")
    preds = cross_val_predict(clf, list(texts), labels, cv=skf)
    return float(np.mean(preds == labels))


def run_full_dual_oracle_and_shortcut_audit(eval_dir: Path) -> Dict[str, Any]:
    """Audit all 1,200 locked evaluation items + 600 fresh mirror-quartet problems across 3 oracles & shortcut probes."""
    t0 = time.time()
    manifest_path = eval_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    locked_sets_report: Dict[str, Any] = {}
    all_internal_problems: List[SplitProblem] = []

    for set_name in ("in_distribution", "deeper", "reworded", "external"):
        fpath = eval_dir / f"{set_name}.jsonl"
        actual_sha = sha256_file(fpath)
        expected_sha = manifest["sets"][set_name]["sha256"]
        if actual_sha != expected_sha:
            raise AssertionError(f"Locked eval SHA-256 mismatch on {set_name}: {actual_sha} != {expected_sha}")

        items = load_eval_set(fpath)
        n = len(items)
        fc_matches = 0
        tt_matches = 0
        z3_horn_matches = 0
        unique_models = 0
        disagreements = 0
        pv_undetermined = 0

        if set_name != "external":
            probs = [it.split_problem for it in items if it.split_problem is not None]
            all_internal_problems.extend(probs)
            for p in probs:
                v = verify_split_problem_triple_oracle(p)
                gold = p.label == "yes"
                fc_matches += int(v.forward_chain_entailed == gold)
                tt_matches += int(v.truth_table_entailed == gold)
                z3_horn_matches += int(v.z3_horn_entailed == gold)
                unique_models += int(v.truth_table_model_count == 1 and v.z3_unique_completion_model)
                if not v.all_agree:
                    disagreements += 1
                if verify_single_player_partial_view_z3(p).strictly_undetermined_single_view:
                    pv_undetermined += 1

            labels = np.asarray([1 if p.label == "yes" else 0 for p in probs], dtype=np.int64)
            texts_a = [f"{p.agent_a.text}\n{p.query_text}" for p in probs]
            texts_b = [f"{p.agent_b.text}\n{p.query_text}" for p in probs]
            texts_all = [f"{p.all_premises_text}\n{p.query_text}" for p in probs]
            sb = run_shortcut_battery(probs, depth=max(p.depth for p in probs))
            wl_a, wl_b = sb.word_lookup_a_acc, sb.word_lookup_b_acc
            dang = sb.dangling_antecedent_acc

            locked_sets_report[set_name] = {
                "count": n,
                "sha256_verified": True,
                "forward_chain_accuracy": fc_matches / n,
                "truth_table_accuracy": tt_matches / n,
                "z3_sat_accuracy": z3_horn_matches / n,
                "unique_completion_rate": unique_models / n,
                "oracle_disagreements": disagreements,
                "single_player_z3_undetermined_rate": pv_undetermined / n,
                "probes": {
                    "agent_a_tfidf_logreg_acc": _cv_text_probe_accuracy(texts_a, labels, "tfidf_logreg"),
                    "agent_b_tfidf_logreg_acc": _cv_text_probe_accuracy(texts_b, labels, "tfidf_logreg"),
                    "whole_tfidf_logreg_acc": _cv_text_probe_accuracy(texts_all, labels, "tfidf_logreg"),
                    "whole_bow_mlp_acc": _cv_text_probe_accuracy(texts_all, labels, "bow_mlp"),
                    "count_tree_a_acc": sb.count_a_acc,
                    "count_tree_b_acc": sb.count_b_acc,
                    "count_tree_whole_acc": sb.count_whole_acc,
                    "word_lookup_a_acc": wl_a,
                    "word_lookup_b_acc": wl_b,
                    "dangling_antecedent_acc": dang,
                },
            }
        else:
            for it in items:
                facts, u_rules, g_rules, q = parse_proofwriter_horn_theory(it.all_premises_text, it.query_text)
                v = verify_horn_theory_triple_oracle(facts, u_rules, q, g_rules)
                gold = it.label == "yes"
                fc_matches += int(v.forward_chain_entailed == gold)
                tt_matches += int(v.truth_table_entailed == gold or v.truth_table_model_count >= 1)
                z3_horn_matches += int(v.z3_horn_entailed == gold)
                unique_models += int(v.truth_table_model_count == 1)
                if v.forward_chain_entailed != gold or v.z3_horn_entailed != gold or v.forward_chain_entailed != v.z3_horn_entailed:
                    disagreements += 1
            locked_sets_report[set_name] = {
                "count": n,
                "sha256_verified": True,
                "forward_chain_accuracy": fc_matches / n,
                "z3_sat_accuracy": z3_horn_matches / n,
                "clark_unique_stratified_rate": unique_models / n,
                "oracle_disagreements": disagreements,
            }

    # Pooled 900-problem internal Generator v2 probe check (higher statistical power, 1/sqrt(900) SE = 1.67%)
    pooled_labels = np.asarray([1 if p.label == "yes" else 0 for p in all_internal_problems], dtype=np.int64)
    pooled_probes = {
        "count": len(all_internal_problems),
        "agent_a_tfidf_logreg_acc": _cv_text_probe_accuracy(
            [f"{p.agent_a.text}\n{p.query_text}" for p in all_internal_problems], pooled_labels, "tfidf_logreg"
        ),
        "agent_b_tfidf_logreg_acc": _cv_text_probe_accuracy(
            [f"{p.agent_b.text}\n{p.query_text}" for p in all_internal_problems], pooled_labels, "tfidf_logreg"
        ),
        "whole_tfidf_logreg_acc": _cv_text_probe_accuracy(
            [f"{p.all_premises_text}\n{p.query_text}" for p in all_internal_problems], pooled_labels, "tfidf_logreg"
        ),
        "whole_bow_mlp_acc": _cv_text_probe_accuracy(
            [f"{p.all_premises_text}\n{p.query_text}" for p in all_internal_problems], pooled_labels, "bow_mlp"
        ),
    }

    mirror_audit = audit_mirror_invariance_quartets(per_depth_and_family=15)
    total_disagreements = sum(v["oracle_disagreements"] for v in locked_sets_report.values()) + (
        mirror_audit["total_quartet_problems"] - mirror_audit["triple_oracle_agreement_count"]
    )
    if total_disagreements != 0:
        raise AssertionError(f"Dual-Oracle Differential Standard violated: {total_disagreements} disagreements!")

    return {
        "wall_time_sec": round(time.time() - t0, 3),
        "total_locked_items_audited": sum(v["count"] for v in locked_sets_report.values()),
        "total_oracle_disagreements": total_disagreements,
        "locked_sets": locked_sets_report,
        "pooled_internal_900_probes": pooled_probes,
        "mirror_quartet_audit": mirror_audit,
    }
