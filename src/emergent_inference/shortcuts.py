"""Phase 1 shortcut battery: non-chaining heuristics and truncated backward-chaining lookback.

Gates enforced on Generator v2 (2,000 problems per depth and template family):
  1. Word lookup of the missing antecedent (in game, each agent's half): 50% +/- 3%
  2. Dangling antecedent (solo, whole problem):                          50% +/- 3%
  3. Count features (query-entity facts, total facts, distinct attrs):   50% +/- 3% (whole, A, B)
  4. Truncated lookback >= 2 steps short of depth (whole problem):       <= 70%
  5. Truncated lookback for every step count 0..depth:                   reported (no gate)

Also parses positive-Horn ProofWriter sentences so the battery can be run and reported (without a
gate) on `data/eval/external.jsonl`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from emergent_inference.eval_sets import EvalItem
from emergent_inference.generator import HalfTheory, SplitProblem
from emergent_inference.logic import Fact, Rule


# ---------------------------------------------------------------------------
# 1. Word lookup of the missing antecedent (In game)
# ---------------------------------------------------------------------------


def _find_missing_bridge_antecedents_in_half(
    half: HalfTheory,
    query: Fact,
) -> List[str]:
    """Trace backward within `half` from `query` along rules whose side facts hold for `query.entity`.

    Returns the antecedent attribute words that `half` lacks locally to complete a chain to `query`.
    """
    q_ent = query.entity
    local_q_attrs = {f.attr for f in half.facts if f.entity == q_ent}
    rules_by_concl: dict[str, list[Rule]] = defaultdict(list)
    for r in half.rules:
        rules_by_concl[r.consequent].append(r)

    missing: list[str] = []
    visited: set[str] = set()

    def _walk(target_attr: str) -> None:
        if target_attr in visited:
            return
        visited.add(target_attr)
        for r in rules_by_concl.get(target_attr, ()):
            unmet = [a for a in r.antecedents if a not in local_q_attrs]
            # Follow branches where local side facts hold and at most 1 antecedent comes from upstream
            if len(unmet) == 1:
                u = unmet[0]
                if u in rules_by_concl:
                    _walk(u)
                else:
                    missing.append(u)

    _walk(query.attr)
    return missing


def predict_word_lookup_for_receiver(problem: SplitProblem, receiver: str) -> str:
    """In-game word-lookup shortcut evaluated when `receiver` ('A' or 'B') checks its own text.

    If `partner` holds the second part (rules reaching `query.attr`), `partner` names the missing
    antecedent word it lacks, and `receiver` predicts `yes` iff that word appears anywhere in
    `receiver`'s premises text. If `receiver` itself holds the second part, `receiver` finds the
    antecedent it lacks and predicts `yes` iff `partner`'s text contains that word (testing the
    channel shortcut from each half).
    """
    if receiver == "A":
        recv_half, part_half = problem.agent_a, problem.agent_b
    elif receiver == "B":
        recv_half, part_half = problem.agent_b, problem.agent_a
    else:
        raise ValueError(f"Unknown receiver {receiver!r}")

    # Identify which half holds the continuation to `query.attr`
    missing_from_partner = _find_missing_bridge_antecedents_in_half(part_half, problem.query)
    if missing_from_partner:
        recv_words = {w.strip(".,?!").lower() for w in recv_half.text.split()}
        hit = any(m.lower() in recv_words for m in missing_from_partner)
        return "yes" if hit else "no"

    missing_from_recv = _find_missing_bridge_antecedents_in_half(recv_half, problem.query)
    if missing_from_recv:
        part_words = {w.strip(".,?!").lower() for w in part_half.text.split()}
        hit = any(m.lower() in part_words for m in missing_from_recv)
        return "yes" if hit else "no"

    return "no"


def score_word_lookup_shortcut(problems: Sequence[SplitProblem]) -> Tuple[float, float]:
    """Return `(agent_a_accuracy, agent_b_accuracy)` of the in-game word-lookup heuristic."""
    if not problems:
        return 0.0, 0.0
    hits_a = sum(1 for p in problems if predict_word_lookup_for_receiver(p, "A") == p.label)
    hits_b = sum(1 for p in problems if predict_word_lookup_for_receiver(p, "B") == p.label)
    n = len(problems)
    return hits_a / n, hits_b / n


# ---------------------------------------------------------------------------
# 2. Dangling antecedent (Whole problem, solo)
# ---------------------------------------------------------------------------


def predict_dangling_antecedent_solo(
    facts: Sequence[Fact],
    rules: Sequence[Rule],
    query: Fact,
) -> str:
    """Answer `no` if any rule touching a query-entity fact has an antecedent that is neither a
    fact nor a rule consequent; otherwise answer `yes`.
    """
    q_ent_attrs = {f.attr for f in facts if f.entity == query.entity}
    all_fact_attrs = {f.attr for f in facts}
    all_consequents = {r.consequent for r in rules}
    supported_vocab = all_fact_attrs | all_consequents

    for r in rules:
        if any(a in q_ent_attrs for a in r.antecedents):
            if any(a not in supported_vocab for a in r.antecedents):
                return "no"
    return "yes"


def score_dangling_antecedent_shortcut(problems: Sequence[SplitProblem]) -> float:
    if not problems:
        return 0.0
    hits = sum(
        1
        for p in problems
        if predict_dangling_antecedent_solo(p.all_facts, p.all_rules, p.query) == p.label
    )
    return hits / len(problems)


# ---------------------------------------------------------------------------
# 3. Count features: (query-entity facts, total facts, distinct attributes)
# ---------------------------------------------------------------------------


def _extract_count_tuple(facts: Sequence[Fact], rules: Sequence[Rule], query_entity: str) -> List[int]:
    q_facts = sum(1 for f in facts if f.entity == query_entity)
    tot_facts = len(facts)
    distinct_attrs = len(
        {f.attr for f in facts}
        | {r.consequent for r in rules}
        | {a for r in rules for a in r.antecedents}
    )
    return [q_facts, tot_facts, distinct_attrs]


def _cv_best_count_rule_accuracy(features: np.ndarray, labels: np.ndarray, seed: int = 0) -> float:
    """Evaluate exact discrete lookup / decision tree on integer count features via 5-fold CV."""
    if len(labels) < 10 or len(set(labels.tolist())) < 2:
        return 0.5
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    correct = 0
    for tr, te in skf.split(features, labels):
        # Unrestricted depth tree learns the exact majority-vote lookup table per count tuple
        clf = DecisionTreeClassifier(random_state=seed)
        clf.fit(features[tr], labels[tr])
        correct += int(np.sum(clf.predict(features[te]) == labels[te]))
    return correct / len(labels)


def score_count_features_shortcut(
    problems: Sequence[SplitProblem],
) -> Tuple[float, float, float]:
    """Return `(whole_acc, agent_a_acc, agent_b_acc)` from `(q_facts, total_facts, distinct_attrs)`."""
    labels = np.asarray([1 if p.label == "yes" else 0 for p in problems], dtype=np.int64)
    x_whole = np.asarray(
        [_extract_count_tuple(p.all_facts, p.all_rules, p.query.entity) for p in problems],
        dtype=np.float64,
    )
    x_a = np.asarray(
        [_extract_count_tuple(p.agent_a.facts, p.agent_a.rules, p.query.entity) for p in problems],
        dtype=np.float64,
    )
    x_b = np.asarray(
        [_extract_count_tuple(p.agent_b.facts, p.agent_b.rules, p.query.entity) for p in problems],
        dtype=np.float64,
    )
    return (
        _cv_best_count_rule_accuracy(x_whole, labels),
        _cv_best_count_rule_accuracy(x_a, labels),
        _cv_best_count_rule_accuracy(x_b, labels),
    )


# ---------------------------------------------------------------------------
# 4 & 5. Truncated optimistic backward-chaining lookback
# ---------------------------------------------------------------------------


def optimistic_lookback(
    facts_set: FrozenSet[Fact],
    rules_by_consequent: Dict[str, List[Rule]],
    goal: Fact,
    steps_remaining: int,
    _visiting: FrozenSet[Fact] = frozenset(),
) -> bool:
    """Backward-chain up to `steps_remaining` rule applications; guess `True` if budget expires on a rule head."""
    if goal in facts_set:
        return True
    if goal in _visiting:
        return False
    matching = rules_by_consequent.get(goal.attr, ())
    if not matching:
        return False
    if steps_remaining <= 0:
        return True

    next_visiting = _visiting | {goal}
    for rule in matching:
        if all(
            optimistic_lookback(
                facts_set,
                rules_by_consequent,
                Fact(goal.entity, ant),
                steps_remaining - 1,
                next_visiting,
            )
            for ant in rule.antecedents
        ):
            return True
    return False


def score_truncated_lookback(
    problems: Sequence[SplitProblem],
    steps: int,
) -> float:
    if not problems:
        return 0.0
    hits = 0
    for p in problems:
        fset = frozenset(p.all_facts)
        rbc: dict[str, list[Rule]] = defaultdict(list)
        for r in p.all_rules:
            rbc[r.consequent].append(r)
        pred = "yes" if optimistic_lookback(fset, rbc, p.query, steps_remaining=steps) else "no"
        if pred == p.label:
            hits += 1
    return hits / len(problems)


# ---------------------------------------------------------------------------
# Full Shortcut Battery Runner (Internal v2/v1 & External ProofWriter)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShortcutBatteryReport:
    depth: int
    num_problems: int
    word_lookup_a_acc: float
    word_lookup_b_acc: float
    dangling_antecedent_acc: float
    count_whole_acc: float
    count_a_acc: float
    count_b_acc: float
    lookback_by_steps: Dict[int, float]
    passed_gate: bool


def run_shortcut_battery(
    problems: Sequence[SplitProblem],
    depth: int,
    tolerance: float = 0.03,
    two_short_ceiling: float = 0.70,
) -> ShortcutBatteryReport:
    """Run all 5 shortcut battery checks at `depth` and evaluate the Phase 1 gate."""
    wl_a, wl_b = score_word_lookup_shortcut(problems)
    dang = score_dangling_antecedent_shortcut(problems)
    cnt_w, cnt_a, cnt_b = score_count_features_shortcut(problems)

    lookback_curve: Dict[int, float] = {}
    for s in range(0, depth + 1):
        lookback_curve[s] = score_truncated_lookback(problems, steps=s)

    non_chaining_accs = (wl_a, wl_b, dang, cnt_w, cnt_a, cnt_b)
    non_chaining_ok = all(abs(acc - 0.50) <= tolerance for acc in non_chaining_accs)

    two_or_more_short_ok = all(
        lookback_curve[s] <= two_short_ceiling for s in range(0, max(0, depth - 1))
    )

    return ShortcutBatteryReport(
        depth=depth,
        num_problems=len(problems),
        word_lookup_a_acc=wl_a,
        word_lookup_b_acc=wl_b,
        dangling_antecedent_acc=dang,
        count_whole_acc=cnt_w,
        count_a_acc=cnt_a,
        count_b_acc=cnt_b,
        lookback_by_steps=lookback_curve,
        passed_gate=bool(non_chaining_ok and two_or_more_short_ok),
    )


# ---------------------------------------------------------------------------
# ProofWriter Positive-Horn Text Parser for External Diagnostic Reporting
# ---------------------------------------------------------------------------

_PW_FACT_RE = re.compile(r"^(The\s+[a-z\s]+?|[A-Z][a-z]+)\s+is\s+([a-z]+)$")
_PW_QUERY_RE = re.compile(r"^Is\s+(the\s+[a-z\s]+?|[A-Z][a-z]+)\s+([a-z]+)\?$")
_PW_IF_SOMEONE_RE = re.compile(
    r"^If\s+(?:someone|something)\s+is\s+([a-z]+)(?:\s+and\s+(?:(?:they|it)\s+(?:are|is)\s+)?([a-z]+))?\s+then\s+(?:they|it)\s+(?:are|is)\s+([a-z]+)$",
    re.IGNORECASE,
)
_PW_ALL_PEOPLE_RE = re.compile(
    r"^(?:All\s+)?([a-z]+)(?:,\s*([a-z]+))?\s+(?:people|things)\s+are\s+([a-z]+)$",
    re.IGNORECASE,
)
_PW_IF_ENT_RE = re.compile(
    r"^If\s+(the\s+[a-z\s]+?|[A-Z][a-z]+)\s+is\s+([a-z]+)(?:\s+and\s+(?:(?:the\s+[a-z\s]+?|[A-Z][a-z]+)\s+is\s+)?([a-z]+))?\s+then\s+(?:the\s+[a-z\s]+?|[A-Z][a-z]+)\s+is\s+([a-z]+)$",
    re.IGNORECASE,
)


def _norm_pw_entity(raw: str) -> str:
    s = " ".join(raw.strip().split())
    if s.lower().startswith("the "):
        return "the " + s[4:].lower()
    return s


def parse_proofwriter_positive_item(
    item: EvalItem,
) -> Tuple[List[Fact], List[Rule], Optional[Fact]]:
    """Best-effort parser for ProofWriter `AttNoneg` attribute sentences into `(facts, rules, query)`."""
    facts: List[Fact] = []
    rules: List[Rule] = []

    for raw_sent in item.all_premises_text.split("."):
        s = raw_sent.strip()
        if not s:
            continue
        m_if = _PW_IF_SOMEONE_RE.match(s)
        if m_if:
            a1, a2, c = m_if.groups()
            ants = (a1.lower(), a2.lower()) if a2 else (a1.lower(),)
            rules.append(Rule(ants, c.lower()))
            continue
        m_all = _PW_ALL_PEOPLE_RE.match(s)
        if m_all:
            a1, a2, c = m_all.groups()
            ants = (a1.lower(), a2.lower()) if a2 else (a1.lower(),)
            rules.append(Rule(ants, c.lower()))
            continue
        m_ent_if = _PW_IF_ENT_RE.match(s)
        if m_ent_if:
            _ent, a1, a2, c = m_ent_if.groups()
            ants = (a1.lower(), a2.lower()) if a2 else (a1.lower(),)
            rules.append(Rule(ants, c.lower()))
            continue
        m_f = _PW_FACT_RE.match(s)
        if m_f:
            ent, attr = m_f.groups()
            facts.append(Fact(_norm_pw_entity(ent), attr.lower()))

    mq = _PW_QUERY_RE.match(item.query_text.strip())
    q_fact = Fact(_norm_pw_entity(mq.group(1)), mq.group(2).lower()) if mq else None
    return facts, rules, q_fact


def report_external_proofwriter_shortcuts(items: Iterable[EvalItem]) -> Dict[str, object]:
    """Run solo shortcuts (dangling antecedent, count features, lookback 0..5) on ProofWriter slice."""
    parsed_rows: List[Tuple[List[Fact], List[Rule], Fact, str]] = []
    for it in items:
        facts, rules, qf = parse_proofwriter_positive_item(it)
        if qf is not None and facts and rules:
            parsed_rows.append((facts, rules, qf, it.label))

    if not parsed_rows:
        return {"parsed_items": 0}

    n = len(parsed_rows)
    dang_hits = sum(
        1 for f, r, q, lbl in parsed_rows if predict_dangling_antecedent_solo(f, r, q) == lbl
    )
    labels = np.asarray([1 if lbl == "yes" else 0 for _, _, _, lbl in parsed_rows], dtype=np.int64)
    feats = np.asarray(
        [_extract_count_tuple(f, r, q.entity) for f, r, q, _ in parsed_rows], dtype=np.float64
    )
    cnt_acc = _cv_best_count_rule_accuracy(feats, labels)

    lookback: Dict[int, float] = {}
    for s in range(0, 6):
        hits = 0
        for f, r, q, lbl in parsed_rows:
            fset = frozenset(f)
            rbc: dict[str, list[Rule]] = defaultdict(list)
            for rl in r:
                rbc[rl.consequent].append(rl)
            pred = "yes" if optimistic_lookback(fset, rbc, q, steps_remaining=s) else "no"
            if pred == lbl:
                hits += 1
        lookback[s] = hits / n

    return {
        "parsed_items": n,
        "dangling_antecedent_acc": dang_hits / n,
        "count_whole_acc": cnt_acc,
        "lookback_by_steps": lookback,
    }
