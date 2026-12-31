"""Thin compatibility re-export of native `sel.mutator` (`tjamescouch/sel`)."""
from __future__ import annotations

import os
from pathlib import Path
import sys

try:
    import sel.mutator as _m
except ModuleNotFoundError:
    _here = Path(__file__).resolve().parent
    _sel_roots = (
        Path(os.environ["SEL_PYTHON_SRC"]) if os.environ.get("SEL_PYTHON_SRC") else None,
        _here.parent / "sel" / "src",
        _here.parent / "sel-native" / "src",
        _here.parent / "selection-calculus" / "sel" / "src",
        Path.home() / "dev" / "sel" / "src",
        Path.home() / "dev" / "selection-calculus" / "sel" / "src",
    )
    for _cand in _sel_roots:
        if _cand is not None and (_cand / "sel" / "mutator.py").is_file():
            if "sel" in sys.modules:
                del sys.modules["sel"]
            sys.path.insert(0, str(_cand))
            break
    try:
        import sel.mutator as _m
    except ModuleNotFoundError:
        for _cand in _sel_roots:
            if _cand is not None and (_cand / "sel" / "parser.py").is_file():
                if str(_cand) not in sys.path:
                    sys.path.insert(0, str(_cand))
                break
        import emergent_inference._sel_mutator_fallback as _m
        sys.modules["sel.mutator"] = _m

from sel.mutator import (  # noqa: E402,F401
    ALL_KINDS,
    BYPASSABLE,
    DEFAULT_COSTS,
    DEFAULT_KINDS,
    Mutant,
    SelMutator,
    Site,
    mutate_cmd,
)

if __name__ == "__main__":
    raise SystemExit(mutate_cmd())
