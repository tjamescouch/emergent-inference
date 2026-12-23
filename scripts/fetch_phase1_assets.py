"""Extract GPT-2 tokenizer metadata and ProofWriter AttNoneg test slice (CWA semantics) into workspace."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
TOK_DIR = REPO_ROOT / ".hf_cache" / "gpt2_tokenizer"
PW_PATH = REPO_ROOT / "data" / "external_cache" / "proofwriter_attnoneg_cwa.jsonl"

TOKENIZER_FILES = (
    "config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "tokenizer_config.json",
)


def fetch_gpt2_tokenizer() -> None:
    TOK_DIR.mkdir(parents=True, exist_ok=True)
    for fname in TOKENIZER_FILES:
        if not (TOK_DIR / fname).exists():
            hf_hub_download(
                repo_id="openai-community/gpt2",
                filename=fname,
                local_dir=str(TOK_DIR),
            )
    print(f"GPT-2 tokenizer ready at {TOK_DIR}")


def extract_proofwriter_attnoneg_cwa() -> None:
    """Extract ProofWriter positive attribute Horn theories (`AttNoneg`) under CWA semantics.

    In positive Horn theories with zero negation (`AttNoneg`), no negative literal is ever entailed:
    OWA labels every provable query `True` and every unprovable query `Unknown` (`False` count == 0).
    Under ProofWriter's Closed World Assumption (Tafjord et al. 2021, Sec. 3), `True` -> `yes` and
    unprovable (`Unknown`) -> `no`.
    """
    PW_PATH.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("tasksource/proofwriter", split="test")

    attnoneg_answers: Counter[str] = Counter()
    qdep_by_label: Counter[str] = Counter()
    kept = 0
    sample_rows = []

    with PW_PATH.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(ds):
            rid = str(row.get("id", ""))
            cfg = str(row.get("config", ""))
            if not rid.startswith("AttNoneg-OWA-"):
                continue
            ans = str(row.get("answer", "")).strip()
            attnoneg_answers[ans] += 1
            theory = str(row.get("theory", "")).strip()
            question = str(row.get("question", "")).strip()
            if " not " in f" {theory.lower()} " or " not " in f" {question.lower()} ":
                continue
            if cfg not in {"depth-1", "depth-2", "depth-3", "depth-5"}:
                continue

            cwa_label = "yes" if ans == "True" else "no"
            qdep = row.get("QDep")
            # Skip depth-0 trivial fact-lookup for `True` so external tests actual rule inference (QDep >= 1)
            if cwa_label == "yes" and (qdep is None or int(qdep) < 1):
                continue

            qdep_by_label[f"{cwa_label}:d{qdep}"] += 1
            record = {
                "id": rid,
                "source_index": idx,
                "config": cfg,
                "theory": theory,
                "question": question,
                "owa_answer": ans,
                "label": cwa_label,
                "QDep": int(qdep) if qdep is not None else None,
            }
            if len(sample_rows) < 3:
                sample_rows.append(record)
            f.write(json.dumps(record, sort_keys=True) + "\n")
            kept += 1

    if attnoneg_answers.get("False", 0) != 0:
        print("Note: raw AttNoneg-OWA answer counts (before positive-only filter):", dict(attnoneg_answers))

    # Also check positive-only (no 'not' in theory or question) answer counts!
    pos_only_answers: Counter[str] = Counter()
    for row in ds:
        rid = str(row.get("id", ""))
        if not rid.startswith("AttNoneg-OWA-"):
            continue
        th = str(row.get("theory", "")).lower()
        qu = str(row.get("question", "")).lower()
        if " not " not in f" {th} " and " not " not in f" {qu} ":
            pos_only_answers[str(row.get("answer", "")).strip()] += 1
    print("Positive-only (zero 'not' in theory & question) OWA answer counts:", dict(pos_only_answers))

    print("AttNoneg raw OWA answer counts:", dict(attnoneg_answers))
    print(f"Saved {kept} AttNoneg CWA rows (QDep >= 1 for yes) to {PW_PATH}")
    print("QDep breakdown:", dict(sorted(qdep_by_label.items())))
    print("Sample extracted rows:", json.dumps(sample_rows, indent=2))


if __name__ == "__main__":
    fetch_gpt2_tokenizer()
    extract_proofwriter_attnoneg_cwa()
