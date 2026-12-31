# sel-ast-ablation-and-locks

repository invariant verification, syntax-tree mutation of pure `.sel` programs, and native `sel2metal` compilation validation.

## flow

1. verify `src/` contains exclusively `.sel` files ([`tests/test_results_cleanliness.py`](../../tests/test_results_cleanliness.py)).
2. verify [`owl/product.md`](../product.md) reaches every markdown file under `owl/` (`0` orphans) and every relative link across `README.md`, `owl/**/*.md`, `docs/*.md`, and `results/**/*.md` resolves on disk ([`tests/test_owl_spec.py`](../../tests/test_owl_spec.py)).
3. parse [`src/models/emergent_game.sel`](../../src/models/emergent_game.sel) and sibling `.sel` models through [`sel_mutator.py`](../../sel_mutator.py) (`SelMutator`), enumerating syntax-tree ablation sites (`drop_term`, `drop_stage`, `unrepeat`, `bypass`, `drop_constraint`) while protecting data declarations and evaluation metrics.
4. verify nested dose-response energy ladders (`energy` in `[0.0, 1.0]`) round-trip through the Selection Calculus printer/parser and compile cleanly via `sel2metal` when present.

## failure modes

- **non-`.sel` file placed in `src/`:** fails `test_src_contains_only_pure_sel_files` immediately.
- **orphan or broken link in `owl/` or `results/`:** fails `test_owl_spec.py` and `test_results_cleanliness.py`.
- **unparseable or non-canonical `.sel` rewrite:** raises `ValueError` in `SelMutator` before emitting any mutant program.
