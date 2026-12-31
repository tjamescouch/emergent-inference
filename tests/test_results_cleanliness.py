"""Automated repository cleanliness, pure-SEL `src/`, and `results/` link-integrity tests."""
from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_src_contains_only_pure_sel_files() -> None:
    src_root = REPO_ROOT / "src"
    assert src_root.is_dir()
    files = [p for p in src_root.rglob("*") if p.is_file() and p.name != ".DS_Store"]
    assert files, "Expected pure-SEL models in src/models/*.sel"
    non_sel = [str(p.relative_to(REPO_ROOT)) for p in files if p.suffix != ".sel"]
    assert not non_sel, f"Non-.sel files found inside src/: {non_sel}"


def test_results_directory_structure_and_all_markdown_links() -> None:
    results_root = REPO_ROOT / "results"
    expected = (
        results_root / "README.md",
        results_root / "menagerie" / "README.md",
        results_root / "twins_and_dreams" / "README.md",
        results_root / "big_lily_scaling" / "README.md",
        results_root / "deduction_sweep" / "README.md",
    )
    for p in expected:
        assert p.is_file(), f"Missing compiled results report: {p}"

    md_files = [
        REPO_ROOT / "README.md",
        *sorted((REPO_ROOT / "owl").rglob("*.md")),
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        *sorted(results_root.rglob("*.md")),
    ]
    for md_file in md_files:
        txt = md_file.read_text(encoding="utf-8")
        stripped = re.sub(r"```.*?```", "", txt, flags=re.DOTALL)
        targets = re.findall(r'(?:src|href)="([^"]+)"', stripped) + re.findall(
            r"\]\(([^)]+)\)", stripped
        )
        for raw_t in targets:
            t = raw_t.split("#", 1)[0].strip()
            if not t or t.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_file.parent / t).resolve()
            assert resolved.exists(), f"Broken relative link {raw_t!r} in {md_file} -> {resolved}"
