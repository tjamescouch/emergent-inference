"""Bag-of-words + surface-length artefact detector on whole problems and single halves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from emergent_inference.config import DEFAULT_CONFIG
from emergent_inference.generator import SplitProblem


@dataclass(frozen=True)
class ArtefactCheckResult:
    """Cross-validated accuracy of BoW + length/count classifier across problem views."""

    num_problems: int
    whole_problem_acc: float
    agent_a_acc: float
    agent_b_acc: float
    max_deviation_from_chance: float
    passed: bool


def _evaluate_view_cv(
    texts: Sequence[str],
    premise_counts: Sequence[int],
    token_counts: Sequence[int],
    labels: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> float:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    correct = 0
    total = 0

    for train_idx, test_idx in skf.split(texts, labels):
        vec = CountVectorizer(ngram_range=(1, 2), lowercase=True, min_df=2)
        x_tr_bow = vec.fit_transform([texts[i] for i in train_idx])
        x_te_bow = vec.transform([texts[i] for i in test_idx])

        def _meta_features(indices: np.ndarray) -> np.ndarray:
            rows = []
            for i in indices:
                t = texts[i]
                rows.append([
                    len(t),
                    len(t.split()),
                    premise_counts[i],
                    token_counts[i],
                ])
            return np.asarray(rows, dtype=np.float64)

        scaler = StandardScaler()
        x_tr_meta = scaler.fit_transform(_meta_features(train_idx))
        x_te_meta = scaler.transform(_meta_features(test_idx))

        x_tr = sparse.hstack([x_tr_bow, sparse.csr_matrix(x_tr_meta)])
        x_te = sparse.hstack([x_te_bow, sparse.csr_matrix(x_te_meta)])

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(x_tr, labels[train_idx])
        preds = clf.predict(x_te)
        correct += int(np.sum(preds == labels[test_idx]))
        total += len(test_idx)

    return correct / total


def run_bow_artefact_check(
    problems: Sequence[SplitProblem],
    max_deviation: float = DEFAULT_CONFIG.max_bow_artefact_deviation,
    seed: int = 0,
) -> ArtefactCheckResult:
    """Train BoW (1-2 gram) + length/premise-count classifiers on whole, A-only, and B-only views."""
    labels = np.asarray([1 if p.label == "yes" else 0 for p in problems], dtype=np.int64)

    whole_texts = [f"{p.all_premises_text} {p.query_text}" for p in problems]
    whole_counts = [len(p.all_sentences) for p in problems]
    whole_tokens = [p.agent_a_tokens + p.agent_b_tokens for p in problems]

    a_texts = [f"{p.agent_a.text} {p.query_text}" for p in problems]
    a_counts = [len(p.agent_a.sentences) for p in problems]
    a_tokens = [p.agent_a_tokens for p in problems]

    b_texts = [f"{p.agent_b.text} {p.query_text}" for p in problems]
    b_counts = [len(p.agent_b.sentences) for p in problems]
    b_tokens = [p.agent_b_tokens for p in problems]

    whole_acc = _evaluate_view_cv(whole_texts, whole_counts, whole_tokens, labels, seed=seed)
    a_acc = _evaluate_view_cv(a_texts, a_counts, a_tokens, labels, seed=seed)
    b_acc = _evaluate_view_cv(b_texts, b_counts, b_tokens, labels, seed=seed)

    max_dev = max(abs(whole_acc - 0.5), abs(a_acc - 0.5), abs(b_acc - 0.5))
    return ArtefactCheckResult(
        num_problems=len(problems),
        whole_problem_acc=whole_acc,
        agent_a_acc=a_acc,
        agent_b_acc=b_acc,
        max_deviation_from_chance=max_dev,
        passed=(max_dev <= max_deviation),
    )
