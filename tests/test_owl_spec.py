"""Strict `/Users/jamescouch/dev/owl/SPEC.md` compliance, zero-orphan, and TeX-above-SEL tests."""
from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
OWL_ROOT = REPO_ROOT / "owl"

ALLOWED_COMPONENT_H2 = {"## state", "## capabilities", "## interfaces", "## invariants"}
ALLOWED_BEHAVIOR_H2 = {"## flow", "## failure modes"}
ALLOWED_PRODUCT_H2 = {"## components", "## behaviors", "## constraints"}


def _extract_relative_md_links(md_path: Path) -> list[Path]:
    txt = md_path.read_text(encoding="utf-8")
    stripped = re.sub(r"```.*?```", "", txt, flags=re.DOTALL)
    raw_targets = re.findall(r"\]\(([^)]+)\)", stripped)
    resolved: list[Path] = []
    for raw in raw_targets:
        t = raw.split("#", 1)[0].strip()
        if not t or t.startswith(("http://", "https://", "mailto:")):
            continue
        p = (md_path.parent / t).resolve()
        resolved.append(p)
    return resolved


def test_owl_directory_exists_and_has_zero_orphans() -> None:
    product_md = OWL_ROOT / "product.md"
    constraints_md = OWL_ROOT / "constraints.md"
    assert product_md.is_file(), "owl/product.md is required by owl/SPEC.md"
    assert constraints_md.is_file(), "owl/constraints.md must exist"

    all_owl_md = {p.resolve() for p in OWL_ROOT.rglob("*.md")}
    assert len(all_owl_md) >= 8

    # BFS reachability starting strictly from owl/product.md
    visited: set[Path] = set()
    queue = [product_md.resolve()]
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        for target in _extract_relative_md_links(cur):
            assert target.exists(), f"Broken relative link in {cur} -> {target}"
            if target.suffix == ".md" and OWL_ROOT.resolve() in target.parents:
                if target not in visited:
                    queue.append(target)

    orphans = sorted(str(p.relative_to(REPO_ROOT)) for p in (all_owl_md - visited))
    assert not orphans, f"Orphan owl specification files unreachable from owl/product.md: {orphans}"

    # Also require owl/product.md itself to link directly to every file in owl/ per SPEC.md
    direct_from_product = {
        p for p in _extract_relative_md_links(product_md) if p in all_owl_md
    } | {product_md.resolve()}
    unlinked_from_product = sorted(str(p.relative_to(REPO_ROOT)) for p in (all_owl_md - direct_from_product))
    assert not unlinked_from_product, f"owl/product.md must link directly to every owl file: {unlinked_from_product}"


def test_owl_filenames_sections_thoughtscape_and_tex_above_sel() -> None:
    for md_path in sorted(OWL_ROOT.rglob("*.md")):
        assert re.fullmatch(r"[a-z0-9-]+\.md", md_path.name), (
            f"owl filename must be lowercase with hyphens: {md_path.name}"
        )
        lines = md_path.read_text(encoding="utf-8").splitlines()
        assert lines and lines[0].startswith("# "), f"{md_path} must start with `# name`"
        h2s = {ln.strip() for ln in lines if ln.startswith("## ")}
        rel = md_path.relative_to(OWL_ROOT)
        if rel == Path("product.md"):
            assert h2s <= ALLOWED_PRODUCT_H2, f"Unexpected H2 in product.md: {h2s - ALLOWED_PRODUCT_H2}"
            body = md_path.read_text(encoding="utf-8")
            assert "Thoughtscape" in body and "https://github.com/tjamescouch/thoughtscape" in body
        elif rel.parts[0] == "components":
            assert h2s <= ALLOWED_COMPONENT_H2, f"Unexpected H2 in {rel}: {h2s - ALLOWED_COMPONENT_H2}"
        elif rel.parts[0] == "behaviors":
            assert h2s <= ALLOWED_BEHAVIOR_H2, f"Unexpected H2 in {rel}: {h2s - ALLOWED_BEHAVIOR_H2}"

    # Verify TeX-above-SEL house rule in owl/components/signaling-objectives.md:
    # every ```sel fenced block must have a ```math fenced block immediately preceding it!
    sig_txt = (OWL_ROOT / "components" / "signaling-objectives.md").read_text(encoding="utf-8")
    fenced_blocks = re.findall(r"```(math|sel)\n(.*?)```", sig_txt, flags=re.DOTALL)
    sel_indices = [idx for idx, (lang, _) in enumerate(fenced_blocks) if lang == "sel"]
    assert len(sel_indices) >= 4, "Expected >= 4 SEL objective blocks in signaling-objectives.md"
    for s_idx in sel_indices:
        assert s_idx > 0 and fenced_blocks[s_idx - 1][0] == "math", (
            f"TeX-above-SEL violation at block {s_idx} in signaling-objectives.md"
        )
