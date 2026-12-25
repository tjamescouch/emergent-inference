"""Deterministic generation, SHA-256 hashing, and verification of the four locked evaluation sets."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Sequence

from emergent_inference.generator import (
    SplitProblem,
    TokenCounter,
    generate_problem,
    load_gpt2_token_counter,
)

# Strictly reserved seed namespaces (>= 1_000_000) so training episodes (< 1_000_000) never overlap.
TRAIN_SEED_CEILING = 1_000_000
EVAL_SEED_BASES = {
    "in_distribution": 1_000_000,
    "deeper": 2_000_000,
    "reworded": 3_000_000,
    "external": 4_000_000,
}

_PW_DECLARATIVE_IS_RE = re.compile(r"^(The\s+[a-z][a-z\s]*?|[A-Z][a-z]+)\s+is\s+([a-z]+)\.?$")


def declarative_to_yes_no_question(statement: str) -> str:
    """Convert ProofWriter declarative statement ('Anne is kind.' / 'The cat is nice.') to 'Is ...?'."""
    s = statement.strip()
    if s.endswith("?"):
        return s
    m = _PW_DECLARATIVE_IS_RE.match(s)
    if m:
        subj, adj = m.groups()
        if subj.startswith("The "):
            subj = "the " + subj[4:]
        return f"Is {subj} {adj}?"
    s_no_dot = s.rstrip(".")
    return f"Does it follow that {s_no_dot}?"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class EvalItem:
    """Unified solo evaluation record across internal and external sets."""

    problem_id: str
    set_name: str
    depth: int
    all_premises_text: str
    query_text: str
    label: str  # "yes" or "no"
    split_problem: SplitProblem | None = None


def _generate_balanced_internal_set(
    set_name: str,
    depths: Sequence[int],
    per_depth: int,
    template_family: str,
    token_counter: TokenCounter,
) -> List[Dict[str, Any]]:
    if per_depth % 2 != 0:
        raise ValueError("per_depth must be even for exact 50/50 yes/no balance.")

    base_seed = EVAL_SEED_BASES[set_name]
    records: List[Dict[str, Any]] = []
    half = per_depth // 2
    # Cycle cleanly across both yes patterns (1,1), (2,2) and both no patterns (1,2), (2,1)
    yes_patterns = ((1, 1), (2, 2))
    no_patterns = ((1, 2), (2, 1))

    for d in depths:
        depth_items: List[SplitProblem] = []
        for i in range(half):
            seed_yes = base_seed + d * 10_000 + 2 * i
            seed_no = base_seed + d * 10_000 + 2 * i + 1
            depth_items.append(
                generate_problem(
                    seed=seed_yes,
                    depth=d,
                    template_family=template_family,  # type: ignore[arg-type]
                    token_counter=token_counter,
                    force_chain_choices=yes_patterns[i % 2],  # type: ignore[arg-type]
                )
            )
            depth_items.append(
                generate_problem(
                    seed=seed_no,
                    depth=d,
                    template_family=template_family,  # type: ignore[arg-type]
                    token_counter=token_counter,
                    force_chain_choices=no_patterns[i % 2],  # type: ignore[arg-type]
                )
            )

        rng = random.Random(f"eval-order:{set_name}:d{d}")
        rng.shuffle(depth_items)
        for prob in depth_items:
            rec = prob.to_json_dict()
            rec["set_name"] = set_name
            rec["all_premises_text"] = prob.all_premises_text
            records.append(rec)

    return records


def _build_external_proofwriter_set(
    cache_jsonl: Path,
    total_count: int = 300,
) -> List[Dict[str, Any]]:
    """Build balanced positive-Horn CWA evaluation set from ProofWriter AttNoneg test theories.

    Pairs each `yes` (provable, QDep >= 1) query with a `no` (unprovable under CWA) query from the
    EXACT SAME theory so theory length, premise count, and vocabulary are identical across labels.
    """
    if not cache_jsonl.exists():
        raise FileNotFoundError(
            f"External ProofWriter cache missing at {cache_jsonl}. "
            "Run `python scripts/fetch_phase1_assets.py` first."
        )
    if total_count % 2 != 0:
        raise ValueError("total_count must be even.")

    by_theory: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"yes": [], "no": []}
    )
    with cache_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            by_theory[row["theory"]][row["label"]].append(row)

    # Group eligible paired theories by max positive QDep so depths 1..5 are well represented
    paired_by_depth: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    rng = random.Random(EVAL_SEED_BASES["external"])

    for theory in sorted(by_theory.keys()):
        bucket = by_theory[theory]
        if not bucket["yes"] or not bucket["no"]:
            continue
        yes_candidates = sorted(
            bucket["yes"], key=lambda r: (r["QDep"] or 0, r["id"], r["source_index"])
        )
        no_candidates = sorted(bucket["no"], key=lambda r: (r["id"], r["source_index"]))
        y_row = yes_candidates[rng.randrange(len(yes_candidates))]
        n_row = no_candidates[rng.randrange(len(no_candidates))]
        dep = int(y_row["QDep"] or 1)
        paired_by_depth[dep].append((y_row, n_row))

    for dep in paired_by_depth:
        rng.shuffle(paired_by_depth[dep])

    needed_pairs = total_count // 2
    available_depths = sorted(paired_by_depth.keys())
    if not available_depths:
        raise RuntimeError("No paired positive-Horn ProofWriter theories found in cache.")

    selected_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    # Round-robin across depths (1, 2, 3, 4, 5) for balanced proof-depth coverage
    depth_cursors = {d: 0 for d in available_depths}
    while len(selected_pairs) < needed_pairs:
        progressed = False
        for d in available_depths:
            cur = depth_cursors[d]
            if cur < len(paired_by_depth[d]):
                selected_pairs.append(paired_by_depth[d][cur])
                depth_cursors[d] = cur + 1
                progressed = True
                if len(selected_pairs) == needed_pairs:
                    break
        if not progressed:
            break

    if len(selected_pairs) < needed_pairs:
        raise RuntimeError(
            f"Only found {len(selected_pairs)} paired ProofWriter theories, needed {needed_pairs}."
        )

    records: List[Dict[str, Any]] = []
    for y_row, n_row in selected_pairs:
        dep = int(y_row["QDep"] or 1)
        for row in (y_row, n_row):
            records.append({
                "problem_id": f"proofwriter_{row['id']}_{row['source_index']}",
                "set_name": "external",
                "source": "tasksource/proofwriter:AttNoneg-CWA",
                "config": row["config"],
                "depth": int(row["QDep"]) if row["QDep"] is not None else dep,
                "all_premises_text": row["theory"],
                "original_question": row["question"],
                "query_text": declarative_to_yes_no_question(row["question"]),
                "label": row["label"],
            })

    rng.shuffle(records)
    return records


def generate_all_eval_sets(
    eval_dir: Path,
    external_cache_jsonl: Path,
    per_set_count: int = 300,
    token_counter: TokenCounter | None = None,
    preserve_existing_external: bool = True,
) -> Dict[str, Any]:
    """Generate all four locked evaluation sets and write `manifest.json` with SHA-256 hashes."""
    counter = token_counter if token_counter is not None else load_gpt2_token_counter()
    eval_dir.mkdir(parents=True, exist_ok=True)

    external_path = eval_dir / "external.jsonl"
    if preserve_existing_external and external_path.exists():
        external_rows = [
            json.loads(line)
            for line in external_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        external_rows = _build_external_proofwriter_set(
            cache_jsonl=external_cache_jsonl,
            total_count=per_set_count,
        )

    specs = {
        "in_distribution": _generate_balanced_internal_set(
            set_name="in_distribution",
            depths=(1, 2, 3),
            per_depth=per_set_count // 3,
            template_family="train",
            token_counter=counter,
        ),
        "deeper": _generate_balanced_internal_set(
            set_name="deeper",
            depths=(4, 5),
            per_depth=per_set_count // 2,
            template_family="train",
            token_counter=counter,
        ),
        "reworded": _generate_balanced_internal_set(
            set_name="reworded",
            depths=(1, 2, 3),
            per_depth=per_set_count // 3,
            template_family="reworded",
            token_counter=counter,
        ),
        "external": external_rows,
    }

    manifest: Dict[str, Any] = {"generator_version": "v2", "sets": {}}
    for name, rows in specs.items():
        out_path = eval_dir / f"{name}.jsonl"
        if not (name == "external" and preserve_existing_external and out_path.exists()):
            with out_path.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, sort_keys=True) + "\n")

        yes_count = sum(1 for r in rows if r["label"] == "yes")
        depth_counts: dict[str, int] = defaultdict(int)
        for r in rows:
            depth_counts[str(r["depth"])] += 1

        manifest["sets"][name] = {
            "file": f"{name}.jsonl",
            "count": len(rows),
            "yes_count": yes_count,
            "yes_rate": yes_count / len(rows),
            "depth_counts": dict(sorted(depth_counts.items())),
            "sha256": sha256_file(out_path),
        }

    # Record exact lookback reference curve on the regenerated `deeper` set
    from emergent_inference.shortcuts import score_truncated_lookback

    deeper_probs = [SplitProblem.from_json_dict(r) for r in specs["deeper"]]
    manifest["deeper_lookback_reference"] = {
        str(s): round(score_truncated_lookback(deeper_probs, steps=s), 4) for s in range(0, 6)
    }

    manifest_path = eval_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    return manifest


def load_eval_set(path: Path) -> List[EvalItem]:
    items: List[EvalItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            sp = SplitProblem.from_json_dict(d) if "agent_a_sentences" in d else None
            items.append(
                EvalItem(
                    problem_id=d["problem_id"],
                    set_name=d["set_name"],
                    depth=int(d["depth"]),
                    all_premises_text=d["all_premises_text"],
                    query_text=d["query_text"],
                    label=d["label"],
                    split_problem=sp,
                )
            )
    return items
