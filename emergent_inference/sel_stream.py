"""Stream 2 (`sel` / `sel2metal` / `bigbabytalk` `r2_08`) execution harness and `float64` referee.

Runs the six-arm emergent-inference experiment (`P`, `N`, `S`, `S-trace`, `G-KL`, `G-free`) on
`models/emergent_game.sel` via `sel2metal` (`--backend metal-f32`, `metal-df64`, or `cpu`) with
zero PyTorch dependency during training or evaluation, verified to `< 1e-11` against an independent
`float64` NumPy forward/objective referee.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from emergent_inference.config import DEFAULT_CONFIG
from emergent_inference.eval_sets import EvalItem, load_eval_set
from emergent_inference.evaluation import SoloEvalMetrics, _seeded_derangement
from emergent_inference.generator import SplitProblem, generate_problem
from emergent_inference.parser import evaluate_dialogue_messages
from emergent_inference.prompts import (
    Role,
    format_blanked_game_answer_prompt,
    format_game_header,
    format_solo_direct_prompt,
    format_solo_scratchpad_prompt,
    format_solo_scratchpad_with_notes_for_answer,
    role_label,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SEL_MODEL_PATH = REPO_ROOT / "src" / "models" / "emergent_game.sel"

RewardMode = Literal["shared_binary", "split_ce_prob"]

_PRETOKEN_RE = re.compile(
    r"'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


# ---------------------------------------------------------------------------
# 1. `sel2metal` Binary Discovery & Standalone `.metal` Shader Compilation
# ---------------------------------------------------------------------------


def find_sel2metal_binary(explicit: Optional[str | Path] = None) -> Path:
    """Locate the native `sel2metal` binary (`$SEL2METAL`, `$PATH`, or `../sel2metal/build/`)."""
    candidates: List[Path] = []
    if explicit is not None:
        p = Path(explicit).expanduser()
        candidates.extend([p, p / "build" / "sel2metal", p / "sel2metal"])
    env_val = os.environ.get("SEL2METAL", "").strip()
    if env_val:
        ep = Path(env_val).expanduser()
        candidates.extend([ep, ep / "build" / "sel2metal", ep / "sel2metal"])
    which_p = shutil.which("sel2metal")
    if which_p:
        candidates.append(Path(which_p))

    sibling = REPO_ROOT.parent / "sel2metal"
    home_dev = Path.home() / "dev" / "sel2metal"
    candidates.extend([
        sibling / "build" / "sel2metal",
        sibling / "build-portable" / "sel2metal",
        home_dev / "build" / "sel2metal",
        home_dev / "build-portable" / "sel2metal",
    ])

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    raise FileNotFoundError(
        "Could not locate `sel2metal` binary. Build `../sel2metal` (`make -j8`) or set `$SEL2METAL`."
    )


# ---------------------------------------------------------------------------
# 2. Byte-Level BPE Tokenizer (Compatible with `bigbabytalk` Checkpoints)
# ---------------------------------------------------------------------------


def _merge_pair(seq: List[int], a: int, b: int, new_id: int) -> List[int]:
    out: List[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


class ByteBPETokenizer:
    """Deterministic byte-level BPE tokenizer compatible with `bigbabytalk`'s `uint16` vocab."""

    def __init__(self, merges: Sequence[Tuple[int, int, int]]) -> None:
        tbytes = [bytes([b]) for b in range(256)]
        ranks: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for rank, (a, b, nid) in enumerate(merges):
            if int(nid) != len(tbytes):
                raise ValueError(f"Expected contiguous BPE merge id {len(tbytes)}, got {nid}")
            tbytes.append(tbytes[int(a)] + tbytes[int(b)])
            ranks[(int(a), int(b))] = (rank, int(nid))
        self.merges: List[Tuple[int, int, int]] = [(int(a), int(b), int(c)) for a, b, c in merges]
        self.token_bytes = tbytes
        self.vocab_size = len(tbytes)
        self._ranks = ranks
        self._cache: Dict[str, Tuple[int, ...]] = {}
        self.pad_token_id = ord("\n")
        self.eos_token_id = ord("\n")

    def _encode_piece(self, piece: str) -> Tuple[int, ...]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids = list(piece.encode("utf-8", errors="replace"))
        while len(ids) >= 2:
            best_rank = 10**12
            best_pair: Optional[Tuple[int, int, int]] = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                info = self._ranks.get(pair)
                if info is not None and info[0] < best_rank:
                    best_rank = info[0]
                    best_pair = (pair[0], pair[1], info[1])
            if best_pair is None:
                break
            ids = _merge_pair(ids, best_pair[0], best_pair[1], best_pair[2])
        res = tuple(ids)
        self._cache[piece] = res
        return res

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        if not text:
            return []
        safe_text = text.encode("utf-8", errors="replace").decode("utf-8")
        out: List[int] = []
        for piece in _PRETOKEN_RE.findall(safe_text):
            out.extend(self._encode_piece(piece))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        raw = b"".join(self.token_bytes[int(i)] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def ensure_single_token(self, literal: str) -> int:
        """Ensure `literal` (e.g. `' yes'` or `' no'`) is merged into a single BPE token."""
        cur = list(self._encode_piece(literal))
        while len(cur) > 1:
            a, b = cur[0], cur[1]
            info = self._ranks.get((a, b))
            if info is None:
                nid = len(self.token_bytes)
                self.merges.append((a, b, nid))
                self.token_bytes.append(self.token_bytes[a] + self.token_bytes[b])
                self._ranks[(a, b)] = (len(self._ranks), nid)
                self.vocab_size = len(self.token_bytes)
                self._cache.clear()
            cur = list(self._encode_piece(literal))
        return cur[0]

    @classmethod
    def train_from_texts(cls, texts: Sequence[str], target_vocab_size: int = 512) -> "ByteBPETokenizer":
        corpus = "\n".join(texts)
        counts = Counter(_PRETOKEN_RE.findall(corpus))
        words = [list(w.encode("utf-8")) for w in counts]
        freqs = list(counts.values())
        merges: List[Tuple[int, int, int]] = []
        next_id = 256

        while next_id < target_vocab_size:
            pair_counts: Counter[Tuple[int, int]] = Counter()
            for w, f in zip(words, freqs):
                for i in range(len(w) - 1):
                    pair_counts[(w[i], w[i + 1])] += f
            if not pair_counts:
                break
            (best_a, best_b), best_f = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if best_f < 2:
                break
            merges.append((best_a, best_b, next_id))
            words = [_merge_pair(w, best_a, best_b, next_id) for w in words]
            next_id += 1

        tok = cls(merges)
        tok.ensure_single_token(" yes")
        tok.ensure_single_token(" no")
        return tok

    @classmethod
    def load_from_bigbabytalk_meta(cls, meta_json_path: Path) -> "ByteBPETokenizer":
        meta = json.loads(meta_json_path.read_text(encoding="utf-8"))
        raw_merges = meta.get("merges") or meta.get("bpe_merges")
        if not raw_merges:
            raise ValueError(f"No BPE merges found in {meta_json_path}")
        merges = [(int(m[0]), int(m[1]), int(m[2])) for m in raw_merges]
        return cls(merges)


def resolve_yes_no_token_ids(
    tokenizer: ByteBPETokenizer,
    *,
    max_vocab_size: Optional[int] = None,
    allow_vocab_growth: bool = False,
) -> Tuple[int, int]:
    """Resolve disjoint constrained-choice token IDs for `' yes'` and `' no'`.

    When loading a pre-trained `bigbabytalk` checkpoint (`allow_vocab_growth=False`),
    we never append new token IDs beyond `embed0.Em.shape[0]`. Under canonical left-to-right
    BPE, if `' yes'` splits into e.g. `[' y', 'es']`, its deterministic leading token (`' y'`)
    uniquely represents `' yes'` vs `' no'` immediately after `'\\nAnswer:'` while keeping all
    pre-trained embedding and output rows intact.
    """
    if allow_vocab_growth:
        y_id = tokenizer.ensure_single_token(" yes")
        n_id = tokenizer.ensure_single_token(" no")
    else:
        y_seq = tokenizer.encode(" yes")
        n_seq = tokenizer.encode(" no")
        if not y_seq or not n_seq:
            raise ValueError("Tokenizer produced empty encoding for ' yes' or ' no'")
        y_id = int(y_seq[0])
        n_id = int(n_seq[0])
    if y_id == n_id:
        raise ValueError(f"' yes' and ' no' share leading token id {y_id}")
    if max_vocab_size is not None and (not (0 <= y_id < max_vocab_size) or not (0 <= n_id < max_vocab_size)):
        raise ValueError(
            f"Resolved yes/no ids ({y_id}, {n_id}) exceed checkpoint vocab_size {max_vocab_size}"
        )
    return y_id, n_id


def resolve_bigbabytalk_ckpt_and_meta(ckpt_or_dir: Path) -> Tuple[Path, Path]:
    """Resolve `(npz_path, bpe_meta_json_path)` from either a checkpoint directory or `.npz` file.

    When given a directory, prefers `best.npz`, otherwise picks the surviving `step_*.json`
    with the lowest `val_tail_nats_per_char` (falling back to `latest.json`).
    """
    p = Path(ckpt_or_dir).expanduser().resolve()
    if p.is_dir():
        ckpt_dir = p
        chosen_npz: Optional[Path] = None
        if (ckpt_dir / "best.npz").is_file():
            chosen_npz = ckpt_dir / "best.npz"
        else:
            best_val = float("inf")
            for mp in sorted(ckpt_dir.glob("step_*.json")):
                try:
                    info = json.loads(mp.read_text(encoding="utf-8"))
                    cand = ckpt_dir / str(info.get("npz_file", f"{mp.stem}.npz"))
                    v = info.get("extra", {}).get("val_tail_nats_per_char")
                    if cand.is_file() and v is not None and math.isfinite(float(v)) and float(v) < best_val:
                        best_val = float(v)
                        chosen_npz = cand
                except Exception:
                    continue
            if chosen_npz is None and (ckpt_dir / "latest.json").is_file():
                lat = json.loads((ckpt_dir / "latest.json").read_text(encoding="utf-8"))
                lat_meta = json.loads((ckpt_dir / str(lat["latest"])).read_text(encoding="utf-8"))
                cand = ckpt_dir / str(lat_meta.get("npz_file", ""))
                if cand.is_file():
                    chosen_npz = cand
            if chosen_npz is None:
                npzs = sorted(ckpt_dir.glob("step_*.npz"))
                if npzs:
                    chosen_npz = npzs[-1]
        if chosen_npz is None:
            raise FileNotFoundError(f"No .npz checkpoint found in directory {ckpt_dir}")
    else:
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint file does not exist: {p}")
        chosen_npz = p
        ckpt_dir = p.parent

    meta_cands: List[Path] = [
        ckpt_dir / "bpe.json",
        ckpt_dir / "corpus.meta.json",
        ckpt_dir / "workspace.meta.json",
        ckpt_dir.parent / "artifacts" / "ts_bpe_full" / "bpe.json",
        ckpt_dir.parent.parent / "artifacts" / "ts_bpe_full" / "bpe.json",
    ]
    for summary_name in ("summary.json", f"{chosen_npz.stem}.json"):
        sp = ckpt_dir / summary_name
        if sp.is_file():
            try:
                sdata = json.loads(sp.read_text(encoding="utf-8"))
                sdir = sdata.get("shards_dir") or sdata.get("extra", {}).get("shards_dir")
                if sdir:
                    sd_p = Path(str(sdir))
                    meta_cands.extend([sd_p / "bpe.json", sd_p / "corpus.meta.json", sd_p / "workspace.meta.json"])
            except Exception:
                pass

    for mc in meta_cands:
        if mc.is_file():
            return chosen_npz, mc
    raise FileNotFoundError(
        f"Could not locate bpe.json / corpus.meta.json for checkpoint {chosen_npz}"
    )


# ---------------------------------------------------------------------------
# 3. `r2_08` (`ALiBi + RMSNorm + SwiGLU`) Geometry, Init & `float64` Referee
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelR208Spec:
    name: str
    L: int
    DM: int
    NH: int
    DK: int
    DHG: int
    NL: int
    V: int
    batch: int = 16

    def sel_dims_payload(self) -> Dict[str, np.ndarray]:
        return {
            "L": np.asarray(float(self.L), dtype=np.float64),
            "DM": np.asarray(float(self.DM), dtype=np.float64),
            "NH": np.asarray(float(self.NH), dtype=np.float64),
            "DK": np.asarray(float(self.DK), dtype=np.float64),
            "DHG": np.asarray(float(self.DHG), dtype=np.float64),
            "NL": np.asarray(float(self.NL), dtype=np.float64),
            "V": np.asarray(float(self.V), dtype=np.float64),
        }

    def param_shapes(self) -> Dict[str, Tuple[int, ...]]:
        shapes: Dict[str, Tuple[int, ...]] = {
            "embed0.Em": (self.V, self.DM),
        }
        for b in range(self.NL):
            shapes[f"attn{b}.Wq"] = (self.NH, self.DK, self.DM)
            shapes[f"attn{b}.Wk"] = (self.NH, self.DK, self.DM)
            shapes[f"attn{b}.Wv"] = (self.NH, self.DK, self.DM)
            shapes[f"attn{b}.Wo"] = (self.NH, self.DM, self.DK)
            shapes[f"ffn{b}.Wg"] = (self.DHG, self.DM)
            shapes[f"ffn{b}.bg"] = (self.DHG,)
            shapes[f"ffn{b}.Wu"] = (self.DHG, self.DM)
            shapes[f"ffn{b}.bu"] = (self.DHG,)
            shapes[f"ffn{b}.W2"] = (self.DM, self.DHG)
            shapes[f"ffn{b}.b2"] = (self.DM,)
        shapes["out0.Wo"] = (self.V, self.DM)
        return shapes

    @property
    def param_count(self) -> int:
        return int(sum(math.prod(sh) for sh in self.param_shapes().values()))


SEL_PRESETS: Dict[str, SelR208Spec] = {
    "tiny": SelR208Spec(name="tiny", L=96, DM=32, NH=2, DK=16, DHG=64, NL=2, V=512, batch=4),
    "large_4m": SelR208Spec(name="large_4m", L=384, DM=256, NH=8, DK=32, DHG=683, NL=4, V=4096, batch=16),
    "max_70m": SelR208Spec(name="max_70m", L=384, DM=768, NH=12, DK=64, DHG=2048, NL=9, V=4096, batch=16),
}


def init_r2_08_params_numpy(spec: SelR208Spec, seed: int = 0, dtype=np.float64) -> Dict[str, np.ndarray]:
    """Deterministic `fan_in` + residual-scaled initialization for `r2_08`."""
    rng = np.random.default_rng(seed)
    res_mult = 1.0 / math.sqrt(2.0 * max(1, spec.NL)) if spec.NL >= 3 else 1.0
    params: Dict[str, np.ndarray] = {}
    for pname, sh in spec.param_shapes().items():
        if len(sh) == 1:
            params[pname] = np.zeros(sh, dtype=dtype)
        elif pname == "embed0.Em":
            params[pname] = (rng.standard_normal(sh) * 0.02).astype(dtype)
        elif pname.endswith(".Wo") and pname.startswith("attn"):
            params[pname] = (rng.standard_normal(sh) * (res_mult / math.sqrt(float(sh[-1])))).astype(dtype)
        elif pname.endswith(".W2"):
            params[pname] = (rng.standard_normal(sh) * (res_mult / math.sqrt(float(sh[-1])))).astype(dtype)
        else:
            params[pname] = (rng.standard_normal(sh) * (1.0 / math.sqrt(float(sh[-1])))).astype(dtype)
    return params


def load_bigbabytalk_checkpoint(ckpt_npz_path: Path, L: int = 384) -> Tuple[SelR208Spec, Dict[str, np.ndarray]]:
    """Load an existing `bigbabytalk` `r2_08` `.npz` checkpoint (or directory) and lift its ALiBi window to `L`."""
    resolved_npz = ckpt_npz_path
    if Path(ckpt_npz_path).is_dir():
        resolved_npz, _ = resolve_bigbabytalk_ckpt_and_meta(ckpt_npz_path)
    with np.load(resolved_npz, allow_pickle=False) as z:
        params: Dict[str, np.ndarray] = {}
        for k in z.files:
            if k.startswith("p::"):
                params[k[3:]] = np.asarray(z[k], dtype=np.float32)
            elif k.startswith("fit.") and not k.startswith(("fit.opt_m.", "fit.opt_v.")):
                params[k[4:]] = np.asarray(z[k], dtype=np.float32)

    v, dm = params["embed0.Em"].shape
    nh, dk, _ = params["attn0.Wq"].shape
    dhg = params["ffn0.Wg"].shape[0]
    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    spec = SelR208Spec(
        name=resolved_npz.stem, L=L, DM=int(dm), NH=int(nh), DK=int(dk), DHG=int(dhg), NL=int(nl), V=int(v)
    )
    return spec, params


def _rmsnorm_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + x.dtype.type(eps))


def forward_r2_08_numpy(params: Dict[str, np.ndarray], X: np.ndarray, dtype=np.float64) -> np.ndarray:
    """Independent `float64`/`float32` BLAS forward pass matching `net` in `models/emergent_game.sel`."""
    X_i = np.asarray(X, dtype=np.int64)
    single = X_i.ndim == 1
    if single:
        X_i = X_i[None, :]

    nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
    Em = np.asarray(params["embed0.Em"], dtype=dtype)
    h = Em[X_i]
    bsz, seq_l, dm = h.shape
    future = np.triu(np.ones((seq_l, seq_l), dtype=bool), 1)[None, None, :, :]
    pos_idx = np.arange(seq_l, dtype=dtype)
    dist = np.maximum(pos_idx[:, None] - pos_idx[None, :], dtype(0.0))

    for b in range(nl):
        Wq = np.asarray(params[f"attn{b}.Wq"], dtype=dtype)
        Wk = np.asarray(params[f"attn{b}.Wk"], dtype=dtype)
        Wv = np.asarray(params[f"attn{b}.Wv"], dtype=dtype)
        Wo = np.asarray(params[f"attn{b}.Wo"], dtype=dtype)
        nh, dk, _ = Wq.shape
        inv_sqrt_dk = dtype(1.0 / math.sqrt(float(dk)))
        slopes = (2.0 ** (-8.0 * (np.arange(nh, dtype=np.float64) + 1.0) / float(nh))).astype(dtype)

        n1 = _rmsnorm_np(h).reshape(bsz * seq_l, dm)
        q = (n1 @ Wq.reshape(nh * dk, dm).T).reshape(bsz, seq_l, nh, dk).transpose(0, 2, 1, 3)
        k = (n1 @ Wk.reshape(nh * dk, dm).T).reshape(bsz, seq_l, nh, dk).transpose(0, 2, 1, 3)
        v = (n1 @ Wv.reshape(nh * dk, dm).T).reshape(bsz, seq_l, nh, dk).transpose(0, 2, 1, 3)
        dots = (q @ k.transpose(0, 1, 3, 2)) * inv_sqrt_dk
        scores = dots - slopes[None, :, None, None] * dist[None, None, :, :] - dtype(1e9) * future
        mx = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - mx)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        att_2d = (probs @ v).transpose(0, 2, 1, 3).reshape(bsz * seq_l, nh * dk)
        wo_2d = Wo.transpose(1, 0, 2).reshape(dm, nh * dk)
        h = h + (att_2d @ wo_2d.T).reshape(bsz, seq_l, dm)

        n2 = _rmsnorm_np(h).reshape(bsz * seq_l, dm)
        Wg = np.asarray(params[f"ffn{b}.Wg"], dtype=dtype)
        bg = np.asarray(params[f"ffn{b}.bg"], dtype=dtype)
        Wu = np.asarray(params[f"ffn{b}.Wu"], dtype=dtype)
        bu = np.asarray(params[f"ffn{b}.bu"], dtype=dtype)
        W2 = np.asarray(params[f"ffn{b}.W2"], dtype=dtype)
        b2 = np.asarray(params[f"ffn{b}.b2"], dtype=dtype)
        ug = n2 @ Wg.T + bg
        uu = n2 @ Wu.T + bu
        act = (ug / (dtype(1.0) + np.exp(-np.clip(ug, -40.0, 40.0)))) * uu
        h = h + (act @ W2.T).reshape(bsz, seq_l, dm) + b2

    nf = _rmsnorm_np(h).reshape(bsz * seq_l, dm)
    Wo_out = np.asarray(params["out0.Wo"], dtype=dtype)
    logits = (nf @ Wo_out.T).reshape(bsz, seq_l, Wo_out.shape[0])
    return logits[0] if single else logits


def token_nll_r2_08_numpy(
    params: Dict[str, np.ndarray],
    X: np.ndarray,
    Y: np.ndarray,
    dtype=np.float64,
) -> np.ndarray:
    """Per-token negative log-likelihood `xent(net(x)[i], y[i])` of shape `[B, L]`."""
    logits = forward_r2_08_numpy(params, X, dtype=dtype)
    Y_i = np.asarray(Y, dtype=np.int64)
    mx = np.max(logits, axis=-1, keepdims=True)
    lse = mx[..., 0] + np.log(np.sum(np.exp(logits - mx), axis=-1))
    picked = np.take_along_axis(logits, Y_i[:, :, None], axis=-1)[..., 0]
    return lse - picked


@dataclass(frozen=True)
class SelGameBatch:
    """Windowed `[N, L]` training batch consumed by `models/emergent_game.sel`."""

    Xtr: np.ndarray
    Ytr: np.ndarray
    OldNLL: np.ndarray
    RefNLL: np.ndarray
    Adv: np.ndarray
    MsgMask: np.ndarray
    AnsMask: np.ndarray
    SftMask: np.ndarray


def eval_emergent_game_obj_numpy(
    params: Dict[str, np.ndarray],
    batch: SelGameBatch,
    eps: float = 0.20,
    beta: float = 0.05,
    alpha_sft: float = 1.0,
    dtype=np.float64,
) -> float:
    """Exact `float64` NumPy referee for `game_obj` in `models/emergent_game.sel`."""
    nll = token_nll_r2_08_numpy(params, batch.Xtr, batch.Ytr, dtype=dtype).astype(np.float64)
    onll = np.asarray(batch.OldNLL, dtype=np.float64)
    rnll = np.asarray(batch.RefNLL, dtype=np.float64)
    adv = np.asarray(batch.Adv, dtype=np.float64)
    m_msg = np.asarray(batch.MsgMask, dtype=np.float64)
    m_ans = np.asarray(batch.AnsMask, dtype=np.float64)
    m_sft = np.asarray(batch.SftMask, dtype=np.float64)

    r = np.exp(np.clip(onll - nll, -10.0, 10.0))
    rc = np.clip(r, 1.0 - eps, 1.0 + eps)
    pg_surr = np.maximum(-r * adv, -rc * adv)

    delta = nll - rnll
    kl = np.exp(np.clip(delta, -10.0, 10.0)) - delta - 1.0

    tok_total = (
        m_msg * (pg_surr + beta * kl)
        + m_ans * pg_surr
        + alpha_sft * m_sft * nll
    )
    seq_l = float(nll.shape[1])
    return float(np.mean(np.sum(tok_total, axis=-1) / seq_l))


# ---------------------------------------------------------------------------
# 4. Native `sel2metal` Shader Compiler & Stateful Adam Runner
# ---------------------------------------------------------------------------


def compile_emergent_sel_to_metal(
    out_metal_path: Path,
    spec: SelR208Spec = SEL_PRESETS["max_70m"],
    precision: Literal["f32", "df64"] = "f32",
    sel2metal_bin: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compile `models/emergent_game.sel` directly to standalone Apple Silicon `.metal` shaders."""
    exe = find_sel2metal_binary(sel2metal_bin)
    out_metal_path.parent.mkdir(parents=True, exist_ok=True)

    payload = spec.sel_dims_payload()
    payload["EPS"] = np.asarray(0.20, dtype=np.float64)
    payload["BETA"] = np.asarray(0.05, dtype=np.float64)
    payload["ALPHA_SFT"] = np.asarray(1.0, dtype=np.float64)
    b = max(2, spec.batch)
    zeros_i = np.zeros((b, spec.L), dtype=np.int32)
    zeros_f = np.zeros((b, spec.L), dtype=np.float64)
    for k in ("Xtr", "Ytr", "Xte", "Yte"):
        payload[k] = zeros_i
    for k in ("OldNLL", "RefNLL", "Adv", "MsgMask", "AnsMask", "SftMask"):
        payload[k] = zeros_f

    with tempfile.TemporaryDirectory() as td:
        in_npz = Path(td) / "compile_dims.npz"
        np.savez(in_npz, **payload)
        proc = subprocess.run(
            [
                str(exe),
                "emit",
                str(SEL_MODEL_PATH),
                "fit",
                "-o",
                str(out_metal_path),
                "--target",
                "metal",
                "--precision",
                precision,
                "--data",
                str(in_npz),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"sel2metal emit failed ({proc.returncode}):\n{(proc.stderr or proc.stdout).strip()}"
            )

    metal_src = out_metal_path.read_text(encoding="utf-8")
    kernels = re.findall(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", metal_src)
    return {
        "sel_file": str(SEL_MODEL_PATH),
        "metal_path": str(out_metal_path),
        "precision": precision,
        "spec": asdict(spec),
        "param_count": spec.param_count,
        "kernel_count": len(kernels),
        "metal_bytes": len(metal_src.encode("utf-8")),
    }


class Sel2MetalEmergentRunner:
    """Stateful Adam runner executing `models/emergent_game.sel` chunks via `sel2metal`."""

    def __init__(
        self,
        spec: SelR208Spec,
        params: Dict[str, np.ndarray],
        backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "cpu",
        eps: float = 0.20,
        beta: float = 0.05,
        alpha_sft: float = 1.0,
        seed: int = 0,
        sel2metal_bin: Optional[Path] = None,
        sel_source: Optional[str] = None,
    ) -> None:
        self.exe = find_sel2metal_binary(sel2metal_bin)
        self.spec = spec
        self.backend = backend
        self.eps = float(eps)
        self.beta = float(beta)
        self.alpha_sft = float(alpha_sft)
        self.seed = int(seed)
        self.sel_source = sel_source
        self.shapes = spec.param_shapes()
        st_dt = np.float32 if backend == "metal-f32" else np.float64
        self.state_dtype = st_dt
        self.params = {k: np.array(params[k], dtype=st_dt, copy=True) for k in self.shapes}
        self.opt_m = {k: np.zeros(sh, dtype=st_dt) for k, sh in self.shapes.items()}
        self.opt_v = {k: np.zeros(sh, dtype=st_dt) for k, sh in self.shapes.items()}
        self.cur_step = 0

    def step_batch(
        self,
        batch: SelGameBatch,
        lr: float = 1e-4,
        steps: int = 1,
        minibatch_size: Optional[int] = None,
    ) -> Dict[str, float]:
        n_rows = int(batch.Xtr.shape[0])
        eff_b = max(1, min(n_rows, int(minibatch_size or self.spec.batch)))
        via = f"fit via adam({float(lr):.8g}, {int(steps)}) batch {eff_b} measure {n_rows}"

        payload = self.spec.sel_dims_payload()
        payload["EPS"] = np.asarray(self.eps, dtype=np.float64)
        payload["BETA"] = np.asarray(self.beta, dtype=np.float64)
        payload["ALPHA_SFT"] = np.asarray(self.alpha_sft, dtype=np.float64)
        payload["Xtr"] = np.asarray(batch.Xtr, dtype=np.int32)
        payload["Ytr"] = np.asarray(batch.Ytr, dtype=np.int32)
        payload["OldNLL"] = np.asarray(batch.OldNLL, dtype=np.float64)
        payload["RefNLL"] = np.asarray(batch.RefNLL, dtype=np.float64)
        payload["Adv"] = np.asarray(batch.Adv, dtype=np.float64)
        payload["MsgMask"] = np.asarray(batch.MsgMask, dtype=np.float64)
        payload["AnsMask"] = np.asarray(batch.AnsMask, dtype=np.float64)
        payload["SftMask"] = np.asarray(batch.SftMask, dtype=np.float64)
        payload["Xte"] = np.asarray(batch.Xtr[: max(1, min(4, n_rows))], dtype=np.int32)
        payload["Yte"] = np.asarray(batch.Ytr[: max(1, min(4, n_rows))], dtype=np.int32)

        for pname, arr in self.params.items():
            payload[f"p::{pname}"] = arr
            payload[f"opt_m::{pname}"] = self.opt_m[pname]
            payload[f"opt_v::{pname}"] = self.opt_v[pname]
        payload["opt::step"] = np.asarray(float(self.cur_step), dtype=np.float64)

        first_pname = next(iter(self.shapes))
        with tempfile.TemporaryDirectory() as td:
            in_npz = Path(td) / "in.npz"
            out_npz = Path(td) / "out.npz"
            sel_path = SEL_MODEL_PATH
            if self.sel_source is not None:
                sel_path = Path(td) / "mutant.sel"
                sel_path.write_text(self.sel_source + "\n", encoding="utf-8")
            np.savez(in_npz, **payload)
            proc = subprocess.run(
                [
                    str(self.exe),
                    "run",
                    str(sel_path),
                    "fit",
                    "game_obj",
                    "tok_loss",
                    "--data",
                    str(in_npz),
                    "--via",
                    via,
                    "--seed",
                    str(self.seed * 100_003 + self.cur_step),
                    "--backend",
                    self.backend,
                    "--out",
                    str(out_npz),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"sel2metal run failed ({proc.returncode}):\n{(proc.stderr or proc.stdout).strip()}"
                )
            with np.load(out_npz, allow_pickle=False) as z:
                self.params = {
                    pname: np.asarray(z[f"fit.{pname}"], dtype=self.state_dtype).reshape(pshape)
                    for pname, pshape in self.shapes.items()
                }
                if f"fit.opt_m.{first_pname}" in z.files:
                    self.opt_m = {
                        pname: np.asarray(z[f"fit.opt_m.{pname}"], dtype=self.state_dtype).reshape(pshape)
                        for pname, pshape in self.shapes.items()
                    }
                    self.opt_v = {
                        pname: np.asarray(z[f"fit.opt_v.{pname}"], dtype=self.state_dtype).reshape(pshape)
                        for pname, pshape in self.shapes.items()
                    }
                game_obj_val = float(np.asarray(z["game_obj"]).reshape(-1)[0])
                tok_loss_val = float(np.asarray(z["tok_loss"]).reshape(-1)[0])

        self.cur_step += int(steps)
        return {"game_obj": game_obj_val, "tok_loss": tok_loss_val}


# ---------------------------------------------------------------------------
# 5. Rollouts, Window Packing for All 5 Trained Arms, and Solo/Game Evaluation
# ---------------------------------------------------------------------------


def _sample_or_argmax_logits(
    logits_1d: np.ndarray,
    do_sample: bool,
    rng: np.random.Generator,
    temperature: float = 1.0,
) -> int:
    if not do_sample:
        return int(np.argmax(logits_1d))
    scaled = (logits_1d - np.max(logits_1d)) / max(temperature, 1e-5)
    ex = np.exp(scaled)
    probs = ex / np.sum(ex)
    return int(rng.choice(len(probs), p=probs))


class R208KVCacheDecoder:
    """Exact KV-cached autoregressive decoder for `r2_08` (`ALiBi + RMSNorm + SwiGLU`).

    Prefills prompts with a vectorized BLAS pass and steps token-by-token in `O(t)`,
    matching `forward_r2_08_numpy` to `< 1e-5` in `float32` and `< 1e-12` in `float64`
    while accelerating 48-token scratchpad decoding on 70M models by ~20x.
    """

    def __init__(self, params: Dict[str, np.ndarray], *, max_seq: int = 512, dtype=np.float32) -> None:
        self.dtype = dtype
        self.nl = sum(1 for k in params if k.startswith("attn") and k.endswith(".Wq"))
        self.Em = np.ascontiguousarray(params["embed0.Em"], dtype=dtype)
        self.Wo_out = np.ascontiguousarray(params["out0.Wo"], dtype=dtype)
        self.vocab_size, self.dm = self.Em.shape
        self.nh, self.dk, _ = params["attn0.Wq"].shape
        self.hd = self.nh * self.dk
        self.inv_sqrt_dk = dtype(1.0 / math.sqrt(float(self.dk)))
        self.slopes = (
            2.0 ** (-8.0 * (np.arange(self.nh, dtype=np.float64) + 1.0) / float(self.nh))
        ).astype(dtype)

        self.Wq_2d = [
            np.ascontiguousarray(np.asarray(params[f"attn{b}.Wq"], dtype=dtype).reshape(self.hd, self.dm))
            for b in range(self.nl)
        ]
        self.Wk_2d = [
            np.ascontiguousarray(np.asarray(params[f"attn{b}.Wk"], dtype=dtype).reshape(self.hd, self.dm))
            for b in range(self.nl)
        ]
        self.Wv_2d = [
            np.ascontiguousarray(np.asarray(params[f"attn{b}.Wv"], dtype=dtype).reshape(self.hd, self.dm))
            for b in range(self.nl)
        ]
        self.Wo_2d = [
            np.ascontiguousarray(
                np.asarray(params[f"attn{b}.Wo"], dtype=dtype).transpose(1, 0, 2).reshape(self.dm, self.hd)
            )
            for b in range(self.nl)
        ]
        self.Wg = [np.ascontiguousarray(params[f"ffn{b}.Wg"], dtype=dtype) for b in range(self.nl)]
        self.bg = [np.ascontiguousarray(params[f"ffn{b}.bg"], dtype=dtype) for b in range(self.nl)]
        self.Wu = [np.ascontiguousarray(params[f"ffn{b}.Wu"], dtype=dtype) for b in range(self.nl)]
        self.bu = [np.ascontiguousarray(params[f"ffn{b}.bu"], dtype=dtype) for b in range(self.nl)]
        self.W2 = [np.ascontiguousarray(params[f"ffn{b}.W2"], dtype=dtype) for b in range(self.nl)]
        self.b2 = [np.ascontiguousarray(params[f"ffn{b}.b2"], dtype=dtype) for b in range(self.nl)]

        self.max_seq = int(max_seq)
        self.k_cache = [np.zeros((self.nh, self.max_seq, self.dk), dtype=dtype) for _ in range(self.nl)]
        self.v_cache = [np.zeros((self.nh, self.max_seq, self.dk), dtype=dtype) for _ in range(self.nl)]
        self.pos = 0

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.max_seq:
            return
        new_cap = max(needed + 64, self.max_seq * 2)
        for b in range(self.nl):
            nk = np.zeros((self.nh, new_cap, self.dk), dtype=self.dtype)
            nv = np.zeros((self.nh, new_cap, self.dk), dtype=self.dtype)
            nk[:, : self.pos, :] = self.k_cache[b][:, : self.pos, :]
            nv[:, : self.pos, :] = self.v_cache[b][:, : self.pos, :]
            self.k_cache[b] = nk
            self.v_cache[b] = nv
        self.max_seq = new_cap

    def prefill(self, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64).ravel()
        T = int(ids.shape[0])
        if T == 0:
            raise ValueError("prefill expects at least 1 token")
        self.pos = 0
        self._ensure_capacity(T + 128)
        dt = self.dtype

        h = self.Em[ids]
        future = np.triu(np.ones((T, T), dtype=bool), 1)[None, :, :]
        p_idx = np.arange(T, dtype=dt)
        dist = np.maximum(p_idx[:, None] - p_idx[None, :], dt(0.0))

        for b in range(self.nl):
            n1 = _rmsnorm_np(h)
            q = (n1 @ self.Wq_2d[b].T).reshape(T, self.nh, self.dk).transpose(1, 0, 2)
            k = (n1 @ self.Wk_2d[b].T).reshape(T, self.nh, self.dk).transpose(1, 0, 2)
            v = (n1 @ self.Wv_2d[b].T).reshape(T, self.nh, self.dk).transpose(1, 0, 2)
            self.k_cache[b][:, :T, :] = k
            self.v_cache[b][:, :T, :] = v

            dots = (q @ k.transpose(0, 2, 1)) * self.inv_sqrt_dk
            scores = dots - self.slopes[:, None, None] * dist[None, :, :] - dt(1e9) * future
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            att = (probs @ v).transpose(1, 0, 2).reshape(T, self.hd)
            h = h + att @ self.Wo_2d[b].T

            n2 = _rmsnorm_np(h)
            ug = n2 @ self.Wg[b].T + self.bg[b]
            uu = n2 @ self.Wu[b].T + self.bu[b]
            act = (ug / (dt(1.0) + np.exp(-np.clip(ug, -40.0, 40.0)))) * uu
            h = h + act @ self.W2[b].T + self.b2[b]

        self.pos = T
        nf = _rmsnorm_np(h[-1])
        return self.Wo_out @ nf

    def step_token(self, token_id: int) -> np.ndarray:
        t = self.pos
        self._ensure_capacity(t + 1)
        dt = self.dtype
        h = self.Em[int(token_id)].copy()
        dist = np.arange(t, -1, -1, dtype=dt)

        for b in range(self.nl):
            n1 = _rmsnorm_np(h)
            q = (self.Wq_2d[b] @ n1).reshape(self.nh, self.dk)
            k_t = (self.Wk_2d[b] @ n1).reshape(self.nh, self.dk)
            v_t = (self.Wv_2d[b] @ n1).reshape(self.nh, self.dk)
            self.k_cache[b][:, t, :] = k_t
            self.v_cache[b][:, t, :] = v_t

            K_slice = self.k_cache[b][:, : t + 1, :]
            V_slice = self.v_cache[b][:, : t + 1, :]
            dots = (K_slice @ q[:, :, None])[..., 0] * self.inv_sqrt_dk
            scores = dots - self.slopes[:, None] * dist[None, :]
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            att = (probs[:, None, :] @ V_slice).reshape(self.hd)
            h = h + self.Wo_2d[b] @ att

            n2 = _rmsnorm_np(h)
            ug = self.Wg[b] @ n2 + self.bg[b]
            uu = self.Wu[b] @ n2 + self.bu[b]
            act = (ug / (dt(1.0) + np.exp(-np.clip(ug, -40.0, 40.0)))) * uu
            h = h + self.W2[b] @ act + self.b2[b]

        self.pos = t + 1
        nf = _rmsnorm_np(h)
        return self.Wo_out @ nf


def generate_r208_tokens_numpy(
    params: Dict[str, np.ndarray],
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    newline_ids: set[int],
    stop_on_newline: bool,
    do_sample: bool,
    rng: np.random.Generator,
    max_context_l: int,
    decoder: Optional[R208KVCacheDecoder] = None,
) -> List[int]:
    """Autoregressively generate tokens from `r2_08` weights via exact KV-cache."""
    if max_new_tokens <= 0:
        return []
    cur = list(prompt_ids)[-(max_context_l - max_new_tokens - 1) :]
    if not cur:
        return []
    dec = decoder if decoder is not None else R208KVCacheDecoder(params, max_seq=max_context_l + 32, dtype=np.float32)
    logits = dec.prefill(cur).copy()
    emitted: List[int] = []
    for step in range(max_new_tokens):
        if step == 0 and stop_on_newline:
            for nl in newline_ids:
                if 0 <= nl < len(logits):
                    logits[nl] = -1e9
        tid = _sample_or_argmax_logits(logits, do_sample=do_sample, rng=rng)
        if stop_on_newline and tid in newline_ids:
            break
        emitted.append(tid)
        if step + 1 < max_new_tokens:
            logits = dec.step_token(tid).copy()
    return emitted


def pack_arm_batch_for_sel(
    arm: Literal["N", "S", "S-trace", "G-KL", "G-free"],
    problems: Sequence[SplitProblem],
    params: Dict[str, np.ndarray],
    ref_params: Dict[str, np.ndarray],
    tokenizer: ByteBPETokenizer,
    spec: SelR208Spec,
    yes_id: int,
    no_id: int,
    newline_ids: set[int],
    baseline_value: float,
    rng: np.random.Generator,
    reward_mode: RewardMode = "shared_binary",
    message_token_cap: int = DEFAULT_CONFIG.message_token_cap,
    scratchpad_token_cap: int = DEFAULT_CONFIG.scratchpad_token_cap,
) -> Tuple[SelGameBatch, float, float]:
    """Build a fixed-window `SelGameBatch` (`[N_rows, L]`) for any arm and reward mode."""
    pad_id = tokenizer.pad_token_id
    L = spec.L

    seqs_full: List[List[int]] = []
    msg_pos_lists: List[List[int]] = []
    ans_pos_lists: List[List[int]] = []
    sft_pos_lists: List[List[int]] = []
    row_rewards: List[float] = []
    wins = 0

    def _fit_window(full_tokens: List[int]) -> Tuple[List[int], int]:
        """Truncate left if `len(full_tokens) > L + 1` and return `(trimmed, left_drop)`."""
        if len(full_tokens) > L + 1:
            drop = len(full_tokens) - (L + 1)
            return full_tokens[drop:], drop
        return full_tokens, 0

    if arm == "S":
        for p in problems:
            p_ids = tokenizer.encode(format_solo_direct_prompt(p.all_premises_text, p.query_text))
            ans_tok = yes_id if p.label == "yes" else no_id
            full, drop = _fit_window(p_ids + [ans_tok])
            ans_pred_idx = len(full) - 2
            seqs_full.append(full)
            msg_pos_lists.append([])
            ans_pos_lists.append([])
            sft_pos_lists.append([ans_pred_idx] if ans_pred_idx >= 0 else [])
            row_rewards.append(0.0)
    elif arm == "S-trace":
        ans_cue = tokenizer.encode("\nAnswer:")
        for p in problems:
            p_ids = tokenizer.encode(format_solo_scratchpad_prompt(p.all_premises_text, p.query_text))
            tr_ids = tokenizer.encode(" " + p.derivation_text)[:scratchpad_token_cap]
            ans_tok = yes_id if p.label == "yes" else no_id
            raw = p_ids + tr_ids + ans_cue + [ans_tok]
            raw_sft = list(range(len(p_ids) - 1, len(p_ids) - 1 + len(tr_ids))) + [len(raw) - 2]
            full, drop = _fit_window(raw)
            seqs_full.append(full)
            msg_pos_lists.append([])
            ans_pos_lists.append([])
            sft_pos_lists.append([idx - drop for idx in raw_sft if 0 <= idx - drop < L])
            row_rewards.append(0.0)
    elif arm == "N":
        for p in problems:
            gold_tok = yes_id if p.label == "yes" else no_id
            pa_ids = tokenizer.encode(format_blanked_game_answer_prompt("A", p.agent_a.text, p.query_text))
            pb_ids = tokenizer.encode(format_blanked_game_answer_prompt("B", p.agent_b.text, p.query_text))

            la = forward_r2_08_numpy(params, np.asarray(pa_ids[-L:], dtype=np.int32), dtype=np.float32)[-1]
            lb = forward_r2_08_numpy(params, np.asarray(pb_ids[-L:], dtype=np.int32), dtype=np.float32)[-1]
            pair_a = np.array([la[yes_id], la[no_id]], dtype=np.float64)
            pair_b = np.array([lb[yes_id], lb[no_id]], dtype=np.float64)
            prob_a_yes = float(np.exp(pair_a[0] - np.max(pair_a)) / np.sum(np.exp(pair_a - np.max(pair_a))))
            prob_b_yes = float(np.exp(pair_b[0] - np.max(pair_b)) / np.sum(np.exp(pair_b - np.max(pair_b))))

            act_a = yes_id if rng.random() < prob_a_yes else no_id
            act_b = yes_id if rng.random() < prob_b_yes else no_id
            win = 1.0 if (act_a == gold_tok and act_b == gold_tok) else 0.0
            wins += int(win > 0.5)

            for p_ids, sampled_tok in ((pa_ids, act_a), (pb_ids, act_b)):
                target_tok = gold_tok if reward_mode == "split_ce_prob" else sampled_tok
                full, _ = _fit_window(p_ids + [target_tok])
                pos = len(full) - 2
                seqs_full.append(full)
                msg_pos_lists.append([])
                if reward_mode == "split_ce_prob":
                    ans_pos_lists.append([])
                    sft_pos_lists.append([pos])
                else:
                    ans_pos_lists.append([pos])
                    sft_pos_lists.append([])
                row_rewards.append(win)
    else:
        # G-KL or G-free: 4-turn game rollout with single canonical token-ID sequence per message
        ans_cue = tokenizer.encode("\nAnswer:")
        dec = R208KVCacheDecoder(params, max_seq=L + 32, dtype=np.float32)
        for p in problems:
            gold_tok = yes_id if p.label == "yes" else no_id
            turns: List[Tuple[Role, List[int]]] = []
            for role in ("A", "B", "A", "B"):
                prem = p.agent_a.text if role == "A" else p.agent_b.text
                prompt_ids = tokenizer.encode(f"{format_game_header(role, prem, p.query_text)}\nNotes:")
                for s_r, m_ids in turns:
                    prompt_ids.extend(tokenizer.encode(f"\n{role_label(s_r)}:"))
                    prompt_ids.extend(m_ids)
                prompt_ids.extend(tokenizer.encode(f"\n{role_label(role)}:"))
                m_gen = generate_r208_tokens_numpy(
                    params,
                    prompt_ids,
                    max_new_tokens=message_token_cap,
                    newline_ids=newline_ids,
                    stop_on_newline=True,
                    do_sample=True,
                    rng=rng,
                    max_context_l=L,
                    decoder=dec,
                )
                turns.append((role, m_gen))

            # Build full trajectories and evaluate constrained answer distributions for A and B
            per_role_seqs: List[Tuple[List[int], List[int]]] = []
            ans_Choices: List[int] = []
            correct_probs: List[float] = []

            for acting_role, prem in (("A", p.agent_a.text), ("B", p.agent_b.text)):
                ids = tokenizer.encode(f"{format_game_header(acting_role, prem, p.query_text)}\nNotes:")
                own_pred_positions: List[int] = []
                for s_r, m_ids in turns:
                    ids.extend(tokenizer.encode(f"\n{role_label(s_r)}:"))
                    start_len = len(ids)
                    ids.extend(m_ids)
                    if s_r == acting_role:
                        # Token at `ids[k]` is predicted by `X[k - 1]`!
                        own_pred_positions.extend(range(start_len - 1, start_len - 1 + len(m_ids)))
                ids.extend(ans_cue)
                per_role_seqs.append((ids, own_pred_positions))

                l_last = forward_r2_08_numpy(params, np.asarray(ids[-L:], dtype=np.int32), dtype=np.float32)[-1]
                pair = np.array([l_last[yes_id], l_last[no_id]], dtype=np.float64)
                ex = np.exp(pair - np.max(pair))
                probs = ex / np.sum(ex)
                p_yes = float(probs[0])
                p_correct = p_yes if gold_tok == yes_id else float(probs[1])
                correct_probs.append(p_correct)
                sampled_tok = yes_id if rng.random() < p_yes else no_id
                ans_Choices.append(sampled_tok)

            binary_win = 1.0 if (ans_Choices[0] == gold_tok and ans_Choices[1] == gold_tok) else 0.0
            wins += int(binary_win > 0.5)
            ep_msg_reward = (
                0.5 * (correct_probs[0] + correct_probs[1])
                if reward_mode == "split_ce_prob"
                else binary_win
            )

            for (ids, own_pos), sampled_tok in zip(per_role_seqs, ans_Choices):
                target_tok = gold_tok if reward_mode == "split_ce_prob" else sampled_tok
                full, drop = _fit_window(ids + [target_tok])
                ans_pos = len(full) - 2
                seqs_full.append(full)
                msg_pos_lists.append([idx - drop for idx in own_pos if 0 <= idx - drop < L])
                if reward_mode == "split_ce_prob":
                    ans_pos_lists.append([])
                    sft_pos_lists.append([ans_pos] if 0 <= ans_pos < L else [])
                else:
                    ans_pos_lists.append([ans_pos] if 0 <= ans_pos < L else [])
                    sft_pos_lists.append([])
                row_rewards.append(ep_msg_reward)

    n_rows = len(seqs_full)
    Xtr = np.full((n_rows, L), pad_id, dtype=np.int32)
    Ytr = np.full((n_rows, L), pad_id, dtype=np.int32)
    MsgMask = np.zeros((n_rows, L), dtype=np.float64)
    AnsMask = np.zeros((n_rows, L), dtype=np.float64)
    SftMask = np.zeros((n_rows, L), dtype=np.float64)
    Adv = np.zeros((n_rows, L), dtype=np.float64)

    for r_i, full in enumerate(seqs_full):
        usable = min(L, len(full) - 1)
        Xtr[r_i, :usable] = full[:usable]
        Ytr[r_i, :usable] = full[1 : usable + 1]
        adv_val = row_rewards[r_i] - baseline_value
        for pos in msg_pos_lists[r_i]:
            if 0 <= pos < usable:
                MsgMask[r_i, pos] = 1.0
                Adv[r_i, pos] = adv_val
        for pos in ans_pos_lists[r_i]:
            if 0 <= pos < usable:
                AnsMask[r_i, pos] = 1.0
                Adv[r_i, pos] = adv_val
        for pos in sft_pos_lists[r_i]:
            if 0 <= pos < usable:
                SftMask[r_i, pos] = 1.0

    OldNLL = token_nll_r2_08_numpy(params, Xtr, Ytr, dtype=np.float32).astype(np.float64)
    if arm == "G-KL":
        RefNLL = token_nll_r2_08_numpy(ref_params, Xtr, Ytr, dtype=np.float32).astype(np.float64)
    else:
        RefNLL = OldNLL.copy()

    mean_reward = float(np.mean(row_rewards)) if row_rewards else baseline_value
    new_baseline = 0.9 * baseline_value + 0.1 * mean_reward
    train_acc = wins / max(len(problems), 1) if arm in ("N", "G-KL", "G-free") else 0.0
    return (
        SelGameBatch(
            Xtr=Xtr,
            Ytr=Ytr,
            OldNLL=OldNLL,
            RefNLL=RefNLL,
            Adv=Adv,
            MsgMask=MsgMask,
            AnsMask=AnsMask,
            SftMask=SftMask,
        ),
        train_acc,
        new_baseline,
    )


def evaluate_sel_solo_set(
    params: Dict[str, np.ndarray],
    tokenizer: ByteBPETokenizer,
    spec: SelR208Spec,
    items: Sequence[EvalItem],
    yes_id: int,
    no_id: int,
    newline_ids: set[int],
    scratchpad_cap: int = DEFAULT_CONFIG.scratchpad_token_cap,
) -> SoloEvalMetrics:
    """Evaluate an `r2_08` `.sel` checkpoint solo (Scratchpad & Direct) on a locked `EvalItem` set."""
    rng = np.random.default_rng(0)
    dec = R208KVCacheDecoder(params, max_seq=spec.L + 32, dtype=np.float32)
    sp_hits = 0
    dir_hits = 0
    sp_by_d: Dict[str, List[int]] = {}
    dir_by_d: Dict[str, List[int]] = {}

    for it in items:
        # 1. Direct
        dp_ids = tokenizer.encode(format_solo_direct_prompt(it.all_premises_text, it.query_text))[-spec.L :]
        dl = dec.prefill(dp_ids)
        d_pred = "yes" if dl[yes_id] >= dl[no_id] else "no"

        # 2. Scratchpad (<=48 greedy tokens, then constrained yes/no)
        sp_ids = tokenizer.encode(format_solo_scratchpad_prompt(it.all_premises_text, it.query_text))
        gen_ids = generate_r208_tokens_numpy(
            params,
            sp_ids,
            max_new_tokens=scratchpad_cap,
            newline_ids=newline_ids,
            stop_on_newline=False,
            do_sample=False,
            rng=rng,
            max_context_l=spec.L,
            decoder=dec,
        )
        note_txt = tokenizer.decode(gen_ids)
        ans_prompt = format_solo_scratchpad_with_notes_for_answer(
            it.all_premises_text, it.query_text, note_txt
        )
        ap_ids = tokenizer.encode(ans_prompt)[-spec.L :]
        sl = dec.prefill(ap_ids)
        s_pred = "yes" if sl[yes_id] >= sl[no_id] else "no"

        hd = int(d_pred == it.label)
        hs = int(s_pred == it.label)
        dir_hits += hd
        sp_hits += hs
        dk = str(it.depth)
        dir_by_d.setdefault(dk, []).append(hd)
        sp_by_d.setdefault(dk, []).append(hs)

    n = max(len(items), 1)
    return SoloEvalMetrics(
        set_name=items[0].set_name if items else "empty",
        num_items=len(items),
        scratchpad_accuracy=sp_hits / n,
        direct_accuracy=dir_hits / n,
        scratchpad_by_depth={k: sum(v) / len(v) for k, v in sorted(sp_by_d.items())},
        direct_by_depth={k: sum(v) / len(v) for k, v in sorted(dir_by_d.items())},
    )


def train_sel_arm(
    arm: Literal["N", "S", "S-trace", "G-KL", "G-free"],
    spec: SelR208Spec,
    init_params: Dict[str, np.ndarray],
    tokenizer: ByteBPETokenizer,
    seed: int = 0,
    total_episodes: int = 1200,
    batch_size: int = 16,
    depths: Tuple[int, ...] = (1, 2, 3),
    lr: float = 1e-4,
    kl_coef: float = 0.05,
    reward_mode: RewardMode = "shared_binary",
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Train one Stream-2 Selection Calculus arm via `sel2metal` on `models/emergent_game.sel`."""
    from emergent_inference.training import build_curriculum_problem_stream

    yes_id, no_id = resolve_yes_no_token_ids(
        tokenizer,
        max_vocab_size=spec.V,
        allow_vocab_growth=False,
    )
    newline_ids = {
        tid for tid in range(min(tokenizer.vocab_size, spec.V)) if "\n" in tokenizer.decode([tid])
    }
    token_counter = lambda s: len(tokenizer.encode(s))

    problems = build_curriculum_problem_stream(
        seed=seed,
        total_episodes=total_episodes,
        depths=depths,
        token_counter=token_counter,
        min_premise_tokens=min_premise_tokens,
    )

    ref_params = {k: v.copy() for k, v in init_params.items()}
    runner = Sel2MetalEmergentRunner(
        spec=spec,
        params=init_params,
        backend=backend,
        beta=kl_coef if arm == "G-KL" else 0.0,
        alpha_sft=1.0,
        seed=seed,
    )

    rng = np.random.default_rng(seed)
    baseline = 0.5
    num_steps = (len(problems) + batch_size - 1) // batch_size
    t0 = time.time()
    accs: List[float] = []
    objs: List[float] = []

    for st in range(num_steps):
        chunk = problems[st * batch_size : (st + 1) * batch_size]
        if not chunk:
            break
        sel_batch, tr_acc, baseline = pack_arm_batch_for_sel(
            arm=arm,
            problems=chunk,
            params=runner.params,
            ref_params=ref_params,
            tokenizer=tokenizer,
            spec=spec,
            yes_id=yes_id,
            no_id=no_id,
            newline_ids=newline_ids,
            baseline_value=baseline,
            rng=rng,
            reward_mode=reward_mode,
        )
        # Cap per-step Metal buffer rows at 16 when L >= 384 and params >= 30M so peak unified
        # memory stays comfortably under 55% of 96 GiB (Standing Rule #4).
        n_rows = int(len(sel_batch.Xtr))
        max_rows = 16 if (spec.param_count >= 30_000_000 and spec.L >= 384) else n_rows
        eff_mb = max(1, min(n_rows, max_rows))
        n_sub = max(1, (n_rows + eff_mb - 1) // eff_mb)
        res = runner.step_batch(sel_batch, lr=lr, steps=n_sub, minibatch_size=eff_mb)
        accs.append(tr_acc)
        objs.append(res["game_obj"])
        if (st + 1) % 10 == 0 or (st + 1) == num_steps or st == 0:
            el = time.time() - t0
            print(
                f"[sel:{arm} seed={seed} step={st + 1:4d}/{num_steps}] "
                f"obj={res['game_obj']:+.4f} | acc={tr_acc:.3f} | {el * 1000.0 / (st + 1):.0f} ms/step",
                flush=True,
            )

    wall = time.time() - t0
    return runner.params, {
        "stream": "sel",
        "arm": arm,
        "seed": seed,
        "backend": backend,
        "reward_mode": reward_mode,
        "total_episodes": total_episodes,
        "steps": num_steps,
        "wall_time_sec": wall,
        "ms_per_step": (wall * 1000.0) / max(num_steps, 1),
        "final_game_obj": objs[-1] if objs else 0.0,
        "tail_train_acc": float(np.mean(accs[-min(10, len(accs)) :])) if accs else 0.0,
    }


def run_sel_throughput_benchmark(
    preset: str = "tiny",
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "cpu",
    steps: int = 10,
    batch_size: int = 4,
    reward_mode: RewardMode = "shared_binary",
    ckpt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Benchmark `G-KL` game step speed on Stream 2 (`sel` + `sel2metal`)."""
    from emergent_inference.templates import TRAIN_ATTRIBUTES, TRAIN_ENTITIES

    if ckpt_path is not None:
        resolved_npz, meta_cand = resolve_bigbabytalk_ckpt_and_meta(ckpt_path)
        spec, params = load_bigbabytalk_checkpoint(resolved_npz, L=384)
        tok = ByteBPETokenizer.load_from_bigbabytalk_meta(meta_cand)
    else:
        base_spec = SEL_PRESETS[preset]
        sample_texts = [
            f"Role: Agent A\nPremises: {e} is {a}. If someone is {a} and {b}, they are {c}.\nQuestion: Is {e} {c}?\nNotes:\nAgent A: {e} is {c}.\nAnswer: yes no"
            for e, a, b, c in zip(
                TRAIN_ENTITIES[:16],
                TRAIN_ATTRIBUTES[:16],
                TRAIN_ATTRIBUTES[16:32],
                TRAIN_ATTRIBUTES[32:48],
            )
        ]
        tok = ByteBPETokenizer.train_from_texts(sample_texts, target_vocab_size=base_spec.V)
        spec = SelR208Spec(
            name=base_spec.name,
            L=base_spec.L,
            DM=base_spec.DM,
            NH=base_spec.NH,
            DK=base_spec.DK,
            DHG=base_spec.DHG,
            NL=base_spec.NL,
            V=tok.vocab_size,
            batch=batch_size,
        )
        params = init_r2_08_params_numpy(spec, seed=0, dtype=np.float32)

    _, summary = train_sel_arm(
        arm="G-KL",
        spec=spec,
        init_params=params,
        tokenizer=tok,
        seed=0,
        total_episodes=steps * batch_size,
        batch_size=batch_size,
        depths=(1,),
        reward_mode=reward_mode,
        backend=backend,
        min_premise_tokens=40 if preset == "tiny" else DEFAULT_CONFIG.min_agent_premise_tokens,
    )
    return summary


def evaluate_sel_game_drift_and_shuffle(
    params: Dict[str, np.ndarray],
    ref_params: Dict[str, np.ndarray],
    tokenizer: ByteBPETokenizer,
    spec: SelR208Spec,
    problems: Sequence[SplitProblem],
    yes_id: int,
    no_id: int,
    newline_ids: set[int],
    blank_messages: bool = False,
    message_token_cap: int = DEFAULT_CONFIG.message_token_cap,
    sample_dialogue_seed: int = 20261223,
    num_sample_dialogues: int = 10,
):
    """Evaluate Stream-2 `.sel` checkpoint in-game, frozen-ref PPL, entailment, and message shuffle."""
    from emergent_inference.evaluation import GameAndDriftMetrics

    rng = np.random.default_rng(0)
    dec = R208KVCacheDecoder(params, max_seq=spec.L + 32, dtype=np.float32)
    ans_cue = tokenizer.encode("\nAnswer:")
    L = spec.L

    all_turns: List[List[Tuple[Role, List[int], str]]] = []
    pred_a_all: List[str] = []
    pred_b_all: List[str] = []

    msg_nll_sum = 0.0
    msg_tok_cnt = 0
    prem_nll_sum = 0.0
    prem_tok_cnt = 0
    tot_msgs = 0
    parsed_msgs = 0
    own_ent = 0
    epi_ent = 0
    reenc_viol = 0

    for p in problems:
        if blank_messages:
            pa_ids = tokenizer.encode(format_blanked_game_answer_prompt("A", p.agent_a.text, p.query_text))[-L:]
            pb_ids = tokenizer.encode(format_blanked_game_answer_prompt("B", p.agent_b.text, p.query_text))[-L:]
            la = forward_r2_08_numpy(params, np.asarray(pa_ids, dtype=np.int32), dtype=np.float32)[-1]
            lb = forward_r2_08_numpy(params, np.asarray(pb_ids, dtype=np.int32), dtype=np.float32)[-1]
            pred_a_all.append("yes" if la[yes_id] >= la[no_id] else "no")
            pred_b_all.append("yes" if lb[yes_id] >= lb[no_id] else "no")
            b_ids = tokenizer.encode(" [blank]")
            all_turns.append([("A", b_ids, "[blank]"), ("B", b_ids, "[blank]"), ("A", b_ids, "[blank]"), ("B", b_ids, "[blank]")])
            continue

        turns: List[Tuple[Role, List[int], str]] = []
        for role in ("A", "B", "A", "B"):
            prem = p.agent_a.text if role == "A" else p.agent_b.text
            p_ids = tokenizer.encode(f"{format_game_header(role, prem, p.query_text)}\nNotes:")
            for s_r, m_ids, _m_txt in turns:
                p_ids.extend(tokenizer.encode(f"\n{role_label(s_r)}:"))
                p_ids.extend(m_ids)
            p_ids.extend(tokenizer.encode(f"\n{role_label(role)}:"))
            m_gen = generate_r208_tokens_numpy(
                params,
                p_ids,
                max_new_tokens=message_token_cap,
                newline_ids=newline_ids,
                stop_on_newline=True,
                do_sample=False,
                rng=rng,
                max_context_l=L,
                decoder=dec,
            )
            raw_s = tokenizer.decode(m_gen)
            clean_s = " ".join(raw_s.replace("\n", " ").strip().split())
            if tokenizer.encode(raw_s) != m_gen:
                reenc_viol += 1
            turns.append((role, m_gen, clean_s))

        all_turns.append(turns)
        rep = evaluate_dialogue_messages(
            [(r, txt) for r, _ids, txt in turns],
            p.agent_a.facts,
            p.agent_a.rules,
            p.agent_b.facts,
            p.agent_b.rules,
        )
        tot_msgs += rep.total_messages
        parsed_msgs += rep.parsed_fact_messages
        own_ent += rep.entailed_by_own_premises
        epi_ent += rep.entailed_by_epistemic_state

        for acting_role, prem, out_list in (
            ("A", p.agent_a.text, pred_a_all),
            ("B", p.agent_b.text, pred_b_all),
        ):
            p0 = tokenizer.encode(f"Role: {role_label(acting_role)}\nPremises:")
            p_prem = tokenizer.encode(f" {prem}")
            p_mid = tokenizer.encode(f"\nQuestion: {p.query_text}\nNotes:")
            seq = p0 + p_prem + p_mid
            prem_pred_pos = list(range(len(p0) - 1, len(p0) - 1 + len(p_prem)))
            msg_pred_pos: List[int] = []
            for s_r, m_ids, _txt in turns:
                seq.extend(tokenizer.encode(f"\n{role_label(s_r)}:"))
                st_idx = len(seq)
                seq.extend(m_ids)
                if s_r == acting_role:
                    msg_pred_pos.extend(range(st_idx - 1, st_idx - 1 + len(m_ids)))
            seq.extend(ans_cue)

            trimmed = seq[-L:]
            drop = max(0, len(seq) - L)
            l_last = forward_r2_08_numpy(params, np.asarray(trimmed, dtype=np.int32), dtype=np.float32)[-1]
            out_list.append("yes" if l_last[yes_id] >= l_last[no_id] else "no")

            if len(trimmed) >= 2:
                x_ref = np.asarray(trimmed[:-1], dtype=np.int32)[None, :]
                y_ref = np.asarray(trimmed[1:], dtype=np.int32)[None, :]
                ref_nlls = token_nll_r2_08_numpy(ref_params, x_ref, y_ref, dtype=np.float32)[0]
                for mp in msg_pred_pos:
                    adj = mp - drop
                    if 0 <= adj < len(ref_nlls):
                        msg_nll_sum += float(ref_nlls[adj])
                        msg_tok_cnt += 1
                for pp in prem_pred_pos:
                    adj = pp - drop
                    if 0 <= adj < len(ref_nlls):
                        prem_nll_sum += float(ref_nlls[adj])
                        prem_tok_cnt += 1

    n_eps = max(len(problems), 1)
    wins = sum(1 for p, pa, pb in zip(problems, pred_a_all, pred_b_all) if pa == p.label and pb == p.label)
    a_hits = sum(1 for p, pa in zip(problems, pred_a_all) if pa == p.label)
    b_hits = sum(1 for p, pb in zip(problems, pred_b_all) if pb == p.label)

    # Derangement message shuffle check
    derang = _seeded_derangement(len(problems), seed=sample_dialogue_seed)
    shuf_wins = 0
    for idx, p in enumerate(problems):
        swapped = all_turns[derang[idx]]
        preds_pair = []
        for acting_role, prem in (("A", p.agent_a.text), ("B", p.agent_b.text)):
            seq = tokenizer.encode(f"{format_game_header(acting_role, prem, p.query_text)}\nNotes:")
            for s_r, m_ids, _txt in swapped:
                seq.extend(tokenizer.encode(f"\n{role_label(s_r)}:"))
                seq.extend(m_ids)
            seq.extend(ans_cue)
            ll = forward_r2_08_numpy(params, np.asarray(seq[-L:], dtype=np.int32), dtype=np.float32)[-1]
            preds_pair.append("yes" if ll[yes_id] >= ll[no_id] else "no")
        if preds_pair[0] == p.label and preds_pair[1] == p.label:
            shuf_wins += 1

    msg_ppl = math.exp(min(20.0, msg_nll_sum / max(msg_tok_cnt, 1))) if msg_tok_cnt else 1.0
    prem_ppl = math.exp(min(20.0, prem_nll_sum / max(prem_tok_cnt, 1))) if prem_tok_cnt else 1.0

    import random as py_random
    srng = py_random.Random(sample_dialogue_seed)
    idxs = list(range(len(problems)))
    srng.shuffle(idxs)
    chosen = sorted(idxs[: min(num_sample_dialogues, len(problems))])
    samples = []
    for idx in chosen:
        p = problems[idx]
        samples.append({
            "problem_id": p.problem_id,
            "depth": p.depth,
            "label": p.label,
            "query_text": p.query_text,
            "first_holder": p.first_holder,
            "intermediate_fact": f"{p.intermediate_fact.entity} is {p.intermediate_fact.attr}.",
            "agent_a_premises": p.agent_a.text,
            "agent_b_premises": p.agent_b.text,
            "messages": [{"sender": r, "text": txt} for r, _ids, txt in all_turns[idx]],
            "agent_a_answer": pred_a_all[idx],
            "agent_b_answer": pred_b_all[idx],
            "both_correct": (pred_a_all[idx] == p.label and pred_b_all[idx] == p.label),
        })

    return GameAndDriftMetrics(
        num_episodes=len(problems),
        in_game_accuracy=wins / n_eps,
        shuffled_in_game_accuracy=shuf_wins / n_eps,
        agent_a_accuracy=a_hits / n_eps,
        agent_b_accuracy=b_hits / n_eps,
        msg_perplexity=msg_ppl,
        premise_perplexity=prem_ppl,
        perplexity_ratio=msg_ppl / max(prem_ppl, 1e-6),
        parsed_fact_rate=parsed_msgs / max(tot_msgs, 1),
        own_entailed_share=own_ent / max(parsed_msgs, 1) if parsed_msgs else 0.0,
        epistemic_entailed_share=epi_ent / max(parsed_msgs, 1) if parsed_msgs else 0.0,
        reencode_violation_rate=reenc_viol / max(tot_msgs, 1),
        sample_dialogues=samples,
    )


def run_sel_full_pipeline(
    repo_root: Path,
    ckpt_path: Optional[Path] = None,
    preset: str = "tiny",
    backend: Literal["cpu", "metal-f32", "metal-df64", "auto"] = "metal-f32",
    episodes: int = 1200,
    batch_size: int = 16,
    num_seeds: int = 5,
    kl_coef: float = 0.05,
    lr: float = 1e-4,
    reward_mode: RewardMode = "shared_binary",
    depths: Tuple[int, ...] = (1, 2, 3),
    enforce_step0_gate: bool = True,
    min_premise_tokens: int = DEFAULT_CONFIG.min_agent_premise_tokens,
) -> Dict[str, Any]:
    """Run Stream 2 (`sel` / `sel2metal`) across all 6 arms on the locked `data/eval/*.jsonl` sets."""
    from emergent_inference.evaluation import GameAndDriftMetrics, write_results_markdown
    from emergent_inference.templates import TRAIN_ATTRIBUTES, TRAIN_ENTITIES
    from emergent_inference.training import current_git_commit

    eval_dir = repo_root / "data" / "eval"
    out_dir = repo_root / "runs" / "sel"
    out_dir.mkdir(parents=True, exist_ok=True)

    if ckpt_path is not None:
        resolved_npz, meta_cand = resolve_bigbabytalk_ckpt_and_meta(ckpt_path)
        spec, base_params = load_bigbabytalk_checkpoint(resolved_npz, L=384)
        tok = ByteBPETokenizer.load_from_bigbabytalk_meta(meta_cand)
        model_label = f"bigbabytalk:{resolved_npz.parent.name}/{resolved_npz.name}"
        yes_id, no_id = resolve_yes_no_token_ids(tok, max_vocab_size=spec.V, allow_vocab_growth=False)
    else:
        base_spec = SEL_PRESETS[preset]
        sample_texts = [
            f"Role: Agent A\nPremises: {e} is {a}. If someone is {a} and {b}, they are {c}.\nQuestion: Is {e} {c}?\nNotes:\nAgent A: {e} is {c}.\nAnswer: yes no"
            for e, a, b, c in zip(
                TRAIN_ENTITIES[:16],
                TRAIN_ATTRIBUTES[:16],
                TRAIN_ATTRIBUTES[16:32],
                TRAIN_ATTRIBUTES[32:48],
            )
        ]
        tok = ByteBPETokenizer.train_from_texts(sample_texts, target_vocab_size=base_spec.V)
        spec = SelR208Spec(
            name=base_spec.name,
            L=base_spec.L,
            DM=base_spec.DM,
            NH=base_spec.NH,
            DK=base_spec.DK,
            DHG=base_spec.DHG,
            NL=base_spec.NL,
            V=tok.vocab_size,
            batch=batch_size,
        )
        base_params = init_r2_08_params_numpy(spec, seed=0, dtype=np.float32)
        model_label = f"sel:r2_08:{spec.name}"
        yes_id, no_id = resolve_yes_no_token_ids(tok, max_vocab_size=spec.V, allow_vocab_growth=True)

    newline_ids = {tid for tid in range(min(tok.vocab_size, spec.V)) if "\n" in tok.decode([tid])}

    set_names = ("in_distribution", "deeper", "reworded", "external")
    eval_sets = {s: load_eval_set(eval_dir / f"{s}.jsonl") for s in set_names}
    id_split_probs = [it.split_problem for it in eval_sets["in_distribution"] if it.split_problem is not None]

    t0 = time.time()
    print(f"[sel:stream2] Loaded {model_label} ({spec.param_count:,} params, L={spec.L}, V={spec.V}, yes_id={yes_id}, no_id={no_id})", flush=True)

    solo_results: Dict[str, Dict[str, List[SoloEvalMetrics]]] = {
        arm: {s: [] for s in set_names} for arm in DEFAULT_CONFIG.arms
    }
    game_results: Dict[str, List[GameAndDriftMetrics]] = {"N": [], "G-KL": [], "G-free": []}

    print("[sel:stream2] Scoring zero-shot base checkpoint Arm P across 4 locked eval sets ...", flush=True)
    p_summary: Dict[str, Any] = {"base_model": model_label, "sets": {}}
    for sname in set_names:
        m_p = evaluate_sel_solo_set(base_params, tok, spec, eval_sets[sname], yes_id, no_id, newline_ids)
        solo_results["P"][sname].append(m_p)
        p_summary["sets"][sname] = {"direct": m_p.direct_accuracy, "scratchpad": m_p.scratchpad_accuracy}
        print(f"  [Arm P | {sname:15s}] direct={m_p.direct_accuracy:.3f} | scratchpad={m_p.scratchpad_accuracy:.3f}", flush=True)
    (out_dir / "arm_P_baseline.json").write_text(json.dumps(p_summary, indent=2) + "\n", encoding="utf-8")

    # Step 0 pre-registered format-comprehension gate on seed 0 Arm S
    print(f"[sel:stream2] Running Step 0 format-comprehension check (Arm S, seed=0, episodes={episodes}) ...", flush=True)
    s0_params, s0_meta = train_sel_arm(
        arm="S",
        spec=spec,
        init_params=base_params,
        tokenizer=tok,
        seed=0,
        total_episodes=episodes,
        batch_size=batch_size,
        depths=depths,
        lr=lr,
        reward_mode=reward_mode,
        backend=backend,
        min_premise_tokens=min_premise_tokens,
    )
    s0_eval = evaluate_sel_solo_set(s0_params, tok, spec, eval_sets["in_distribution"], yes_id, no_id, newline_ids)
    step0_acc = max(s0_eval.direct_accuracy, s0_eval.scratchpad_accuracy)
    print(
        f"[sel:stream2] Step 0 Arm S in_distribution: direct={s0_eval.direct_accuracy:.3f}, "
        f"scratchpad={s0_eval.scratchpad_accuracy:.3f} (best={step0_acc:.3f}, gate>=0.600)",
        flush=True,
    )
    gate_payload = {
        "stream": "sel",
        "base_model": model_label,
        "step0_passed": bool((not enforce_step0_gate) or step0_acc >= 0.60),
        "step0_arm_S_direct_accuracy": s0_eval.direct_accuracy,
        "step0_arm_S_scratchpad_accuracy": s0_eval.scratchpad_accuracy,
        "step0_arm_S_in_dist_accuracy": step0_acc,
        "train_meta": s0_meta,
    }
    if enforce_step0_gate and step0_acc < 0.60:
        gate_payload["reason"] = "Failed pre-registered Stream 2 Step 0 gate (Arm S < 60% on in_distribution)."
        (out_dir / "sel_step0_gate.json").write_text(json.dumps(gate_payload, indent=2) + "\n", encoding="utf-8")
        return gate_payload
    (out_dir / "sel_step0_gate.json").write_text(json.dumps(gate_payload, indent=2) + "\n", encoding="utf-8")

    for arm in ("N", "S", "S-trace", "G-KL", "G-free"):
        for seed in range(num_seeds):
            if arm == "S" and seed == 0:
                tr_params = s0_params
            else:
                tr_params, _ = train_sel_arm(
                    arm=arm,  # type: ignore[arg-type]
                    spec=spec,
                    init_params=base_params,
                    tokenizer=tok,
                    seed=seed,
                    total_episodes=episodes,
                    batch_size=batch_size,
                    depths=depths,
                    lr=lr,
                    kl_coef=kl_coef,
                    reward_mode=reward_mode,
                    backend=backend,
                    min_premise_tokens=min_premise_tokens,
                )
            np.savez(out_dir / f"{arm}_seed{seed}.npz", **{f"p::{k}": v for k, v in tr_params.items()})
            for sname in set_names:
                solo_results[arm][sname].append(
                    evaluate_sel_solo_set(tr_params, tok, spec, eval_sets[sname], yes_id, no_id, newline_ids)
                )
            if arm in ("N", "G-KL", "G-free"):
                game_results[arm].append(
                    evaluate_sel_game_drift_and_shuffle(
                        params=tr_params,
                        ref_params=base_params,
                        tokenizer=tok,
                        spec=spec,
                        problems=id_split_probs,
                        yes_id=yes_id,
                        no_id=no_id,
                        newline_ids=newline_ids,
                        blank_messages=(arm == "N"),
                    )
                )

    total_sec = time.time() - t0
    pseudo_lock = {
        "base_model_id": model_label,
        "chosen_kl_coef": kl_coef,
        "total_episodes_per_arm": episodes,
        "num_seeds": num_seeds,
        "success_criteria": {
            "min_deeper_gain_points": DEFAULT_CONFIG.min_deeper_gain_points,
            "max_perplexity_ratio": DEFAULT_CONFIG.max_perplexity_ratio,
            "min_entailed_message_share": DEFAULT_CONFIG.min_entailed_message_share,
        },
    }
    results_md = repo_root / "docs" / "RESULTS_SEL.md"
    verdict = write_results_markdown(
        out_md=results_md,
        lock_commit=current_git_commit(repo_root),
        lock_data=pseudo_lock,
        total_compute_seconds=total_sec,
        solo_results=solo_results,
        game_results=game_results,
    )
    return {
        "stream": "sel",
        "step0_passed": True,
        "step0_arm_S_in_dist_accuracy": step0_acc,
        "total_compute_seconds": total_sec,
        "results_markdown": str(results_md),
        "verdict_summary": verdict,
    }
