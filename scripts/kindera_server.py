#!/usr/bin/env python3
"""Local loopback HTTP + SSE server connecting `Kindera` to `BigBabyTalk` (`127.0.0.1:8421`).

Exposes zero-dependency loopback endpoints for `Kindera`'s exclusive `bigbabytalk` driver:
  - `GET  /health`              : Live model name, parameter count (`201.94M`), context length `L`, checkpoint mtime.
  - `POST /v1/chat/completions` : Token-by-token SSE (`text/event-stream`) or JSON generation from `Bigger-Lily` /
                                  `Big-Lily` / `Lily-23M` via `BpeSelKVCacheDecoder`, auto-hot-reloading new DiLoCo
                                  checkpoints on disk and mapping `Kindera` message arrays into `Bigger-Lily`'s
                                  native-BPE post-quote / pre-quote dialogue syntax.
  - `POST /v1/embeddings`       : Local L2-normalized mean-pooled `tok_emb` embeddings (`dim = DM`).
"""
from __future__ import annotations

import argparse
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/kindera_mpl_cache")
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple
from urllib.parse import parse_qs, urlparse
import uuid

import numpy as np

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[1]
for cand_bbt_root in (REPO_ROOT.parent / "bbt-modern-plays", REPO_ROOT.parent / "bigbabytalk"):
    if (cand_bbt_root / "bigbabytalk").is_dir() and str(cand_bbt_root) not in sys.path:
        sys.path.insert(0, str(cand_bbt_root))
        break
for cand_pkg_root in (REPO_ROOT, REPO_ROOT / "src"):
    if (cand_pkg_root / "emergent_inference").is_dir() and str(cand_pkg_root) not in sys.path:
        sys.path.insert(0, str(cand_pkg_root))
for cand_hm_root in (REPO_ROOT.parent / "HeightMap", Path.home() / "dev" / "HeightMap"):
    if (cand_hm_root / "heightmap").is_dir() and str(cand_hm_root) not in sys.path:
        sys.path.insert(0, str(cand_hm_root))
        break
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from emergent_inference.menagerie import BpeSelKVCacheDecoder, _layernorm_np  # noqa: E402
from chat_big_kid import (  # noqa: E402
    DEFAULT_BIG_BUNDLE,
    BigLilyPlayground,
    _normalize_chat_utterance,
)

# Optional inline tool-call tag bridge: `@tool:name({"k":"v"})` or `<tool_call>{"name":...,"arguments":...}</tool_call>`
_INLINE_TOOL_RE = re.compile(
    r"(?:@tool:([a-zA-Z0-9_]+)\((.*?)\)|<tool_call>\s*(\{.*?\})\s*</tool_call>)",
    re.DOTALL,
)


def parse_inline_tool_calls(reply_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract optional inline tool invocations from model output, returning `(clean_text, tool_calls)`."""
    calls: List[Dict[str, Any]] = []

    def _replace(m: re.Match[str]) -> str:
        call_id = f"call_{uuid.uuid4().hex[:10]}"
        if m.group(1):
            fn_name = m.group(1).strip()
            raw_arg = (m.group(2) or "").strip()
            if not raw_arg:
                arg_json = "{}"
            elif raw_arg.startswith("{"):
                arg_json = raw_arg
            else:
                unquoted = raw_arg.strip("\"'")
                key = "code" if fn_name == "check_sel" else "path"
                arg_json = json.dumps({key: unquoted})
            calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": fn_name, "arguments": arg_json},
                }
            )
            return ""
        try:
            obj = json.loads(m.group(3))
            fn_name = str(obj.get("name", "list_files"))
            args_val = obj.get("arguments", {})
            arg_json = args_val if isinstance(args_val, str) else json.dumps(args_val)
            calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": fn_name, "arguments": arg_json},
                }
            )
        except Exception:
            return m.group(0)
        return ""

    cleaned = _INLINE_TOOL_RE.sub(_replace, reply_text).strip()
    return cleaned, calls


def _format_kindera_messages_with_eviction(
    messages: Sequence[Dict[str, Any]],
    encode_fn: Callable[[str], Sequence[int]],
    *,
    context_limit: int = 2048,
    reserve_new_tokens: int = 96,
    speaker_name: str = "James",
) -> Tuple[str, str]:
    """Translate Kindera messages into native-BPE turns AND return any older dialogue turns about to slide out of the window."""
    turns: List[Tuple[str, str, str | None, bool]] = []
    pending_user: str | None = None
    pending_verb: str = "said"

    for msg in messages:
        role = str(msg.get("role", "")).strip()
        raw_content = msg.get("content", "")
        if isinstance(raw_content, list):
            content = " ".join(
                str(p.get("text", "")) for p in raw_content if isinstance(p, dict) and p.get("type") == "text"
            ).strip()
        else:
            content = str(raw_content or "").strip()
        if content:
            content = (
                content.encode("utf-8", errors="replace")
                .decode("utf-8")
                .replace("\ufffd", "")
                .replace("—", ", ")
                .replace("–", "-")
                .replace("·", ",")
                .replace("“", "'")
                .replace("”", "'")
                .replace("‘", "'")
                .replace("’", "'")
                .replace('"', "'")
            )
            content = re.sub(r"[^\x09\x0a\x20-\x7e]", " ", content)
            content = re.sub(r"\s+", " ", content).strip()

        if role == "system":
            if content:
                if content.startswith("[Earlier:") and len(content) <= 240:
                    note = _normalize_chat_utterance(content.strip("[]"))
                    turns.append((note, "said", "Okay, I remember.", True))
                else:
                    sys_note = _normalize_chat_utterance(content[:600])
                    if sys_note:
                        turns.append((sys_note, "said", "Okay, I understand.", False))
            continue

        if role == "user":
            if not content:
                continue
            if pending_user is not None:
                pending_user = f"{pending_user} {_normalize_chat_utterance(content)}"
            else:
                pending_user = _normalize_chat_utterance(content)
            pending_verb = "asked" if pending_user.endswith("?") else "said"
        elif role == "tool":
            t_name = str(msg.get("name") or "workspace")
            compact = " ".join(content.split())[:420]
            obs = _normalize_chat_utterance(f"Tool {t_name} returned: {compact}")
            if pending_user is not None:
                turns.append((pending_user, pending_verb, "Let me check that.", True))
            pending_user = obs
            pending_verb = "said"
        elif role == "assistant":
            clean_a = " ".join(content.replace('"', "'").split())
            if pending_user is not None:
                if clean_a:
                    turns.append((pending_user, pending_verb, clean_a, True))
                    pending_user = None
            elif clean_a:
                turns.append(("Go on.", "said", clean_a, True))

    if pending_user is None:
        pending_user = "Hello."
        pending_verb = "said"

    lead_cue = '"'
    cur = f'"{pending_user}" {pending_verb} {speaker_name}.\n{lead_cue}'
    budget = max(32, int(context_limit) - int(reserve_new_tokens) - 4)
    used = len(encode_fn(cur))
    kept: List[str] = []
    evicted: List[str] = []
    n_hist = len(turns)
    overflowed = False
    for rev_i, (pu, pv, pk, is_distillable) in enumerate(reversed(turns)):
        orig_idx = n_hist - 1 - rev_i
        pk_txt = pk or "Okay."
        lily_turn = f'"{pk_txt}" said Lily.\n'
        seg = f'"{pu}" {pv} {speaker_name}.\n{lily_turn}'
        if not overflowed:
            sl = len(encode_fn(seg))
            if used + sl <= budget:
                kept.append(seg)
                used += sl
                continue
            overflowed = True
        if is_distillable:
            evicted.append(seg)
    kept.reverse()
    evicted.reverse()
    return ("".join(kept) + cur, "".join(evicted))


def format_kindera_messages_to_bpe_prompt(
    messages: Sequence[Dict[str, Any]],
    encode_fn: Callable[[str], Sequence[int]],
    *,
    context_limit: int = 2048,
    reserve_new_tokens: int = 96,
    speaker_name: str = "James",
) -> str:
    prompt_str, _ = _format_kindera_messages_with_eviction(
        messages,
        encode_fn,
        context_limit=context_limit,
        reserve_new_tokens=reserve_new_tokens,
        speaker_name=speaker_name,
    )
    return prompt_str


MAX_ACT_SEQ_TOKENS: int = 64
MAX_SLICE_VOXELS: int = 2_097_152  # Strict 8.0 MiB fixed float32 transfer ceiling (zero memory bloat)


class BigBabyTalkKinderaEngine:
    """Thread-safe local BigBabyTalk inference engine backing `Kindera`."""

    def __init__(self, bundle_dir: Path = DEFAULT_BIG_BUNDLE, override_npz: Path | None = None) -> None:
        self._lock = threading.Lock()
        self.pg = BigLilyPlayground(bundle_dir)
        self._override_npz = Path(override_npz).expanduser().resolve() if override_npz else None
        self._override_mtime: float = 0.0
        self._loaded_hub_round: int = 0
        self._active_ckpt_path: Path | None = self._override_npz
        if self._override_npz and self._override_npz.is_file():
            self._load_override_npz_unlocked(self._override_npz)
            self._override_mtime = self._override_npz.stat().st_mtime
            self._maybe_hot_reload_hub_checkpoint_unlocked()
        self._nl = int(self.pg.spec.NL)
        self._w2_key = f"ffn{self._nl - 1}.W2"
        self._anchor_w2 = np.array(self.pg.params[self._w2_key], dtype=np.float32, copy=True)
        self._anchor_wo = np.array(self.pg.params["out0.Wo"], dtype=np.float32, copy=True)
        self._last_nf: np.ndarray | None = None
        self._last_ffn_act: np.ndarray | None = None
        self._last_gen_ids: List[int] = []
        self._update_count = 0
        self._last_reward = 0.0
        self._last_action_text = "boot"
        self._last_step_dw = np.zeros((24, 32), dtype=np.float32)
        self._last_mech: Dict[str, Any] = {}
        self._static_tensor_stats: Dict[str, Dict[str, float]] = {}
        self._edit_anchors: Dict[str, np.ndarray] = {}
        self._restore_sleep_tensors_if_present_unlocked()
        self._calibrated_context_L: int = self._calibrate_positional_horizon_unlocked()
        self._live_act_tensors: Dict[str, np.ndarray] = {}
        self._act_valid_tokens: int = 1
        self._context_seq: int = 0
        self._context_history: List[Dict[str, Any]] = []
        self._auto_sleep_enabled: bool = True  # ON by default: never let context slide out without Force Sleep!
        self._auto_sleep_count: int = 0
        self._last_eviction_sha: str = ""
        self._last_auto_sleep_info: Optional[Dict[str, Any]] = None
        # Optional toggleable Running Training Impact Meter (OFF by default to add zero overhead unless enabled!)
        self._impact_tracking_enabled: bool = False
        self._running_path_energy: float = 0.0
        # Cumulative Positive vs Negative Reinforcement Learning Ledger (O(1) scalar accounting for Chess Eval Indicator)
        self._rl_pos_points: float = 0.0
        self._rl_neg_points: float = 0.0
        self._rl_pos_count: int = 0
        self._rl_neg_count: int = 0
        self._rl_pos_log_gain: float = 0.0
        self._rl_neg_log_gain: float = 0.0
        self._rl_last_delta: float = 0.0
        self._rl_history: List[Dict[str, Any]] = []
        self._running_path_length: float = 0.0
        self._cached_base_sq_norm_excl_plastic: Optional[float] = None
        self._cached_anchor_total_norm: Optional[float] = None
        # Fixed-size preallocated 8.0 MiB float32 output scratch buffer (reused on every /v1/weights/slice call)
        self._fixed_slice_buf = np.empty((MAX_SLICE_VOXELS,), dtype="<f4")
        self._init_fixed_activation_buffers_unlocked()
        self._world: Any = None
        try:
            from heightmap.world import HeightMapWorld
            self._world = HeightMapWorld(samples=128, width=120.0)
            patches0, _ = self._world.capture_retinal_rgbdh(observer="lily", grid_n=8, img_size=96)
            self._live_retinal_vec = patches0.reshape(-1).astype(np.float32)
            self._live_retinal_ts = time.time()
            self._live_retinal_source = "heightmap_room"
        except Exception as exc:
            sys.stderr.write(f"[kindera-bbt] HeightMapWorld init warning: {exc}\n")
            self._live_retinal_vec = None
            self._live_retinal_ts = 0.0
            self._live_retinal_source = "none"
        self._ensure_vision_heads_unlocked()
        # Run a quick warm forward probe so `/v1/mech_interp` has real activations immediately on page load
        boot_probe = '"You are Lily, you like to play." said James.\n"'
        self._capture_probe_unlocked(boot_probe)
        self._record_context_snapshot_unlocked(
            kind="boot_probe",
            model=self._canonical_model_id_unlocked(),
            context_limit=int(self.pg.spec.L),
            tight_kv=64,
            raw_prompt=boot_probe,
            ctx_ids=list(self.pg.tokenizer.encode(boot_probe)),
            out_ids=[],
            messages=[{"role": "system", "content": "You are Lily, you like to play."}],
            output_text="",
            temperature=0.36,
            top_p=0.88,
            max_new_tokens=56,
            scored_options=None,
        )

    def _load_override_npz_unlocked(self, npz_path: Path) -> None:
        from emergent_inference.menagerie import SelBpeSpec
        with np.load(npz_path, allow_pickle=False) as z:
            loaded = {
                (k[3:] if k.startswith("p::") else k): np.asarray(z[k], dtype=np.float32)
                for k in z.files
                if k.startswith("p::") or k in ("embed0.Em", "posenc0.P", "out0.Wo") or k.startswith(("attn", "ffn"))
            }
        nl = sum(1 for k in loaded if k.startswith("attn") and k.endswith(".Wq"))
        v_sz, dm = loaded["embed0.Em"].shape
        seq_l = loaded["posenc0.P"].shape[0]
        nh, dk, _ = loaded["attn0.Wq"].shape
        dh = loaded["ffn0.W1"].shape[0]
        self.pg.params = loaded
        self.pg.critic_params = loaded
        self.pg.spec = SelBpeSpec(
            name="biggest_lily_943m" if nl >= 24 and dm >= 1792 else ("hypercloned_lily_382m" if dm == 1536 and nl == 13 else ("a2_80m_bpe" if dm == 768 and nl == 11 else "bigger_lily_202m")),
            L=int(seq_l),
            DM=int(dm),
            NH=int(nh),
            DK=int(dk),
            DH=int(dh),
            NL=int(nl),
            V=int(v_sz),
            batch=2,
        )
        self.pg.mac_npz = npz_path
        self.pg.mac_mtime = npz_path.stat().st_mtime
        import gc
        gc.collect()

    def _reset_rl_ledger_unlocked(self) -> None:
        self._rl_pos_points = 0.0
        self._rl_neg_points = 0.0
        self._rl_pos_count = 0
        self._rl_neg_count = 0
        self._rl_pos_log_gain = 0.0
        self._rl_neg_log_gain = 0.0
        self._rl_last_delta = 0.0
        self._rl_history = []

    def _record_rl_ledger_step_unlocked(self, signed_points: float, mult_factor: float, label: str) -> None:
        mf = max(0.05, float(mult_factor))
        if abs(float(signed_points)) > 1e-4:
            rl_u = float(signed_points)
        else:
            rl_u = float(math.log(mf) / math.log(1.25) * 10.0)
        if rl_u > 1e-5:
            self._rl_pos_points = float(getattr(self, "_rl_pos_points", 0.0)) + rl_u
            self._rl_pos_count = int(getattr(self, "_rl_pos_count", 0)) + 1
            self._rl_pos_log_gain = float(getattr(self, "_rl_pos_log_gain", 0.0)) + max(0.0, math.log(max(1.0, mf)))
        elif rl_u < -1e-5:
            self._rl_neg_points = float(getattr(self, "_rl_neg_points", 0.0)) + abs(rl_u)
            self._rl_neg_count = int(getattr(self, "_rl_neg_count", 0)) + 1
            self._rl_neg_log_gain = float(getattr(self, "_rl_neg_log_gain", 0.0)) + abs(min(0.0, math.log(mf)))
        self._rl_last_delta = rl_u
        net_pts = float(getattr(self, "_rl_pos_points", 0.0)) - float(getattr(self, "_rl_neg_points", 0.0))
        eval_pawns = net_pts / 10.0
        hist = getattr(self, "_rl_history", None)
        if not isinstance(hist, list):
            hist = []
            self._rl_history = hist
        hist.append({
            "u": int(self._update_count),
            "d": round(rl_u, 2),
            "f": round(mf, 3),
            "e": round(eval_pawns, 2),
            "net": round(net_pts, 1),
            "lbl": str(label or "turn")[:44],
        })
        if len(hist) > 200:
            del hist[:-200]

    def _rl_eval_snapshot_unlocked(self) -> Dict[str, Any]:
        pos_p = float(getattr(self, "_rl_pos_points", 0.0))
        neg_p = float(getattr(self, "_rl_neg_points", 0.0))
        net_pts = pos_p - neg_p
        eval_pawns = net_pts / 10.0
        # Smooth Stockfish/Lichess sigmoid mapping onto [2.0% .. 98.0%], centered at 50.0% when net_pts == 0
        white_pct = 50.0 + 48.0 * math.tanh(eval_pawns / 8.0)
        return {
            "pos_points": round(pos_p, 1),
            "neg_points": round(neg_p, 1),
            "pos_count": int(getattr(self, "_rl_pos_count", 0)),
            "neg_count": int(getattr(self, "_rl_neg_count", 0)),
            "pos_log_gain": round(float(getattr(self, "_rl_pos_log_gain", 0.0)), 4),
            "neg_log_gain": round(float(getattr(self, "_rl_neg_log_gain", 0.0)), 4),
            "net_points": round(net_pts, 1),
            "eval_pawns": round(eval_pawns, 2),
            "white_pct": round(white_pct, 2),
            "last_delta": round(float(getattr(self, "_rl_last_delta", 0.0)), 2),
            "history": list(getattr(self, "_rl_history", []) or [])[-160:],
        }
    def _init_fixed_activation_buffers_unlocked(self) -> None:
        params = self.pg.params
        nl = int(self.pg.spec.NL)
        v_sz, dm = params["embed0.Em"].shape
        nh = int(params["attn0.Wq"].shape[0])
        dh = int(params["ffn0.W1"].shape[0])
        cap = MAX_ACT_SEQ_TOKENS
        bufs: Dict[str, np.ndarray] = {
            "act0.embed": np.zeros((cap, dm), dtype=np.float32),
        }
        for b in range(nl):
            bufs[f"act{b}.attn"] = np.zeros((nh, cap, cap), dtype=np.float32)
            bufs[f"act{b}.ffn"] = np.zeros((cap, dh), dtype=np.float32)
            bufs[f"act{b}.resid"] = np.zeros((cap, dm), dtype=np.float32)
        bufs["act.logits"] = np.zeros((cap, v_sz), dtype=np.float32)
        self._live_act_buffers = bufs
        self._act_valid_tokens = 1
        self._refresh_live_act_views_unlocked(1)

    def _refresh_live_act_views_unlocked(self, valid_t: int) -> None:
        """Update zero-copy numpy views over preallocated `_live_act_buffers` for active token count `valid_t`."""
        vt = max(1, min(MAX_ACT_SEQ_TOKENS, int(valid_t)))
        self._act_valid_tokens = vt
        bufs = getattr(self, "_live_act_buffers", None)
        if not bufs:
            self._init_fixed_activation_buffers_unlocked()
            bufs = self._live_act_buffers
        views: Dict[str, np.ndarray] = {}
        for k, arr in bufs.items():
            if arr.ndim == 3:
                views[k] = arr[:, :vt, :vt]
            else:
                views[k] = arr[:vt, :]
        self._live_act_tensors = views

    def _canonical_model_id_unlocked(self) -> str:
        n_p = self.pg.active_param_count()
        if getattr(self, "_override_npz", None) and n_p >= 500_000_000:
            return "biggest-lily-943m"
        if getattr(self, "_override_npz", None) and 300_000_000 <= n_p < 500_000_000:
            return "hyper-lily-382m"
        if getattr(self, "_override_npz", None) and 60_000_000 <= n_p <= 98_000_000:
            return "a2-80m-bpe"
        if self.pg.spec.L >= 2048:
            return "bigger-lily-202m"
        return "big-lily-104m"

    def _calibrate_positional_horizon_unlocked(self) -> int:
        """Measure per-64-token positional slab NLL so newly HyperCloned checkpoints (`small_L -> big_L`)
        never feed inference tokens into untrained extended positional slots (`P[small_L:]`), while
        automatically unlocking `192 -> 256 -> ... -> big_L` as DiLoCo rounds train those positions!
        """
        spec_L = int(self.pg.spec.L)
        if spec_L <= 128:
            return spec_L
        try:
            from emergent_inference.upscale_incontext import forward_bpe_sel_numpy
            probe_dialogue = (
                '"Hello Lily! What do you like to play outside today?" asked Sam.\n'
                '"I like to play catch with my red ball in the sunny yard!" said Lily.\n'
                '"That sounds fun! Can we build a tall castle in the sandbox too?" asked Sam.\n'
                '"Yes, let us scoop warm sand and put a bright leaf flag on top." said Lily.\n'
            ) * 10
            probe_Len = min(spec_L, 512)
            ids = self.pg.tokenizer.encode(probe_dialogue)[:probe_Len]
            if len(ids) < 160:
                return spec_L
            X = np.asarray(ids[:-1], dtype=np.int64)[None, :]
            Y = np.asarray(ids[1:], dtype=np.int64)
            logits = forward_bpe_sel_numpy(self.pg.params, X, dtype=np.float32)[0]
            mx = np.max(logits, axis=-1, keepdims=True)
            lse = mx[:, 0] + np.log(np.sum(np.exp(logits - mx), axis=-1))
            nll = lse - logits[np.arange(len(Y)), Y]
            nll_base = float(np.mean(nll[8:128]))
            thresh = min(3.15, nll_base * 1.32 + 0.35)
            valid_L = 128
            for start_p in range(128, len(Y) - 16, 64):
                end_p = min(len(Y), start_p + 64)
                slab_nll = float(np.mean(nll[start_p:end_p]))
                if slab_nll <= thresh:
                    valid_L = min(spec_L, start_p + 64)
                else:
                    break
            if valid_L >= 512:
                return spec_L
            return valid_L
        except Exception:
            return spec_L

    def _effective_inference_context_limit_unlocked(self) -> int:
        cal = int(getattr(self, "_calibrated_context_L", 0) or 0)
        spec_L = int(self.pg.spec.L)
        return min(spec_L, max(128, cal)) if cal > 0 else spec_L

    def _select_params_and_limit(self, requested_model: str) -> Tuple[Dict[str, np.ndarray], int, str]:
        low = (requested_model or "").strip().lower()
        if low in ("lily-23m", "sam-23m", "lily", "sam") and self.pg.sam_params:
            s_L = int(self.pg.sam_params["posenc0.P"].shape[0])
            return self.pg.sam_params, s_L, "lily-23m"
        return self.pg.params, self._effective_inference_context_limit_unlocked(), self._canonical_model_id_unlocked()

    def _discover_active_diloco_hub_dir_unlocked(self) -> Optional[Path]:
        active_ckpt = getattr(self, "_active_ckpt_path", None)
        if active_ckpt is not None and active_ckpt.parent.name == "hub" and active_ckpt.parent.is_dir():
            return active_ckpt.parent
        base = getattr(self, "_override_npz", None)
        if base is not None and base.parent.is_dir():
            hubs = sorted(base.parent.glob("diloco*/hub"))
            if hubs:
                return hubs[-1]
        return None

    def _export_online_diloco_delta_unlocked(self) -> Optional[Dict[str, Any]]:
        """Export sparse Kindera online learning + CT brush deltas (`anchor - current`) to DiLoCo Hub `online_inbox/`."""
        hub_dir = self._discover_active_diloco_hub_dir_unlocked()
        if hub_dir is None:
            return None
        inbox_dir = hub_dir / "online_inbox"
        inbox_dir.mkdir(parents=True, exist_ok=True)
        delta_npz = inbox_dir / "kindera_sparse_delta.npz"
        manifest_p = inbox_dir / "kindera_manifest.json"

        sparse_arrays: Dict[str, np.ndarray] = {}
        edited_names: List[str] = []
        sq_norm = 0.0

        candidates: List[Tuple[str, np.ndarray]] = [
            ("out0.Wo", self._anchor_wo),
            (self._w2_key, self._anchor_w2),
        ]
        edit_anchors = getattr(self, "_edit_anchors", None) or {}
        for ek, orig_arr in edit_anchors.items():
            if ek not in ("out0.Wo", self._w2_key) and ek in self.pg.params:
                candidates.append((ek, orig_arr))

        for k_name, anchor_arr in candidates:
            if k_name not in self.pg.params:
                continue
            # DiLoCo convention (`diloco.py:1192`): `d = theta_start - theta_worker`
            diff = np.asarray(anchor_arr, dtype=np.float32) - np.asarray(self.pg.params[k_name], dtype=np.float32)
            n2 = float(np.dot(diff.ravel(), diff.ravel()))
            if n2 > 1e-14:
                sparse_arrays[f"d::{k_name}"] = np.ascontiguousarray(diff.astype(np.float16))
                edited_names.append(k_name)
                sq_norm += n2

        if not sparse_arrays:
            delta_npz.unlink(missing_ok=True)
            manifest_p.unlink(missing_ok=True)
            return None

        tmp_npz = inbox_dir / f".kindera_sparse_delta.tmp.{os.getpid()}.npz"
        np.savez(tmp_npz, **sparse_arrays)
        tmp_npz.replace(delta_npz)

        meta = {
            "source": "kindera_online_worker",
            "base_round": int(getattr(self, "_loaded_hub_round", 0)),
            "update_count": int(self._update_count),
            "edited_tensors": edited_names,
            "delta_l2_norm": round(float(sq_norm ** 0.5), 6),
            "last_action": str(self._last_action_text),
            "timestamp_ms": int(time.time() * 1000),
        }
        tmp_m = inbox_dir / f".kindera_manifest.tmp.{os.getpid()}.json"
        tmp_m.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        tmp_m.replace(manifest_p)
        return meta

    def _sleep_snapshot_paths_unlocked(self) -> Tuple[Path, Path]:
        base = getattr(self, "_override_npz", None)
        snap_dir = base.parent if (base is not None and base.parent.is_dir()) else Path(self.pg.bundle_dir)
        return (
            snap_dir / "kindera_sleep_consolidated_tensors.npz",
            snap_dir / "kindera_sleep_consolidated_meta.json",
        )

    def _save_sleep_tensors_to_disk_unlocked(self) -> Dict[str, Any]:
        """Persist live modified weight tensors (`out0.Wo`, `ffn*.W2`, and CT-painted tensors) to disk on Force Sleep."""
        snap_npz, snap_meta = self._sleep_snapshot_paths_unlocked()
        snap_npz.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, np.ndarray] = {}
        saved_names: List[str] = []

        always_keys = [k for k in ("out0.Wo", self._w2_key) if k in self.pg.params]
        for k_name in always_keys:
            arrays[f"p::{k_name}"] = np.ascontiguousarray(np.asarray(self.pg.params[k_name], dtype=np.float32))
            saved_names.append(k_name)

        edit_anchors = getattr(self, "_edit_anchors", None) or {}
        for ek, orig_arr in edit_anchors.items():
            if ek in self.pg.params and f"p::{ek}" not in arrays:
                diff = np.asarray(self.pg.params[ek], dtype=np.float32) - np.asarray(orig_arr, dtype=np.float32)
                if float(np.dot(diff.ravel(), diff.ravel())) > 1e-14:
                    arrays[f"p::{ek}"] = np.ascontiguousarray(np.asarray(self.pg.params[ek], dtype=np.float32))
                    saved_names.append(ek)

        tmp_npz = snap_npz.parent / f".kindera_sleep_tensors.tmp.{os.getpid()}.npz"
        np.savez(tmp_npz, **arrays)
        tmp_npz.replace(snap_npz)
        n_bytes = int(snap_npz.stat().st_size)

        meta = {
            "saved_path": str(snap_npz),
            "saved_tensors": saved_names,
            "saved_bytes": n_bytes,
            "base_round": int(getattr(self, "_loaded_hub_round", 0)),
            "update_count": int(self._update_count),
            "timestamp_ms": int(time.time() * 1000),
        }
        tmp_meta = snap_meta.parent / f".kindera_sleep_meta.tmp.{os.getpid()}.json"
        tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        tmp_meta.replace(snap_meta)
        return meta

    def _restore_sleep_tensors_if_present_unlocked(self) -> None:
        """Reload persisted Force Sleep tensor snapshot on boot if at or newer than `_loaded_hub_round`."""
        snap_npz, snap_meta = self._sleep_snapshot_paths_unlocked()
        if not snap_npz.is_file() or not snap_meta.is_file():
            return
        try:
            meta = json.loads(snap_meta.read_text(encoding="utf-8"))
            if int(meta.get("base_round", 0)) < int(getattr(self, "_loaded_hub_round", 0)):
                return
            with np.load(snap_npz, allow_pickle=False) as z:
                for z_key in z.files:
                    t_name = z_key[3:] if z_key.startswith("p::") else z_key
                    if t_name not in self.pg.params:
                        continue
                    loaded_arr = np.asarray(z[z_key], dtype=np.float32)
                    # Trust-region norm clamp (<=0.20) on restored online game deltas so 500+ zipped Arena games never overwrite broad Theory of Mind & open conversation!
                    if t_name == "out0.Wo":
                        diff = loaded_arr - self._anchor_wo
                        dn = float(np.linalg.norm(diff))
                        if dn > 0.20:
                            loaded_arr = self._anchor_wo + diff * np.float32(0.20 / dn)
                    elif t_name == self._w2_key:
                        diff = loaded_arr - self._anchor_w2
                        dn = float(np.linalg.norm(diff))
                        if dn > 0.24:
                            loaded_arr = self._anchor_w2 + diff * np.float32(0.24 / dn)
                    elif t_name not in self._edit_anchors:
                        self._edit_anchors[t_name] = np.array(self.pg.params[t_name], dtype=np.float32, copy=True)
                    self.pg.params[t_name] = loaded_arr
            self._update_count = max(int(self._update_count), int(meta.get("update_count", 0)))
        except Exception:
            pass

    @staticmethod
    def _build_distillation_rehearsal_blocks(clean_ev: str) -> List[Tuple[str, Optional[str]]]:
        """Extract `(full_bpe_block, high_weight_answer_span)` blocks so declarative facts in evicted context
        are rehearsed in both conversational and post-flush zero-context Q&A retrieval formats."""
        blocks: List[Tuple[str, Optional[str]]] = [(clean_ev, None)]
        seen_keys = set()
        # Normalize inner quotes from BPE lines (`"..." said James.` / `Lily said, "..."`) to inspect plain statements
        plain_lines: List[str] = []
        for raw_ln in clean_ev.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            m_lily = re.match(r'^Lily said,\s*"(.+)"\s*$', ln) or re.match(r'^"(.+)"\s+said Lily\.\s*$', ln)
            m_usr = re.match(r'^"(.+)"\s+(?:said|asked)\s+[A-Za-z]+\.\s*$', ln)
            m_colon = re.match(r'^(?:James|Sam|User|Lily)\s*:\s*(.+)$', ln, flags=re.I)
            if m_lily:
                plain_lines.append(m_lily.group(1).strip())
            elif m_usr:
                plain_lines.append(m_usr.group(1).strip())
            elif m_colon:
                plain_lines.append(m_colon.group(1).strip())
            else:
                plain_lines.append(ln)

        joined_plain = "\n".join(plain_lines)
        fact_patterns = (
            # `'glintbell' means a small silver harbor bell` / `A zephbell is a copper lighthouse chime`
            (
                re.compile(
                    r"(?:remember(?:\s+that)?[:,\s]+|learn(?:\s+and\s+remember)?(?:\s+this\s+definition)?[:,\s]+)?(?:a|an)\s+['\"]?([A-Za-z][A-Za-z0-9_-]{2,28})['\"]?\s+(?:is|means)\s+([^.!?\n]{4,120})",
                    flags=re.I,
                ),
                "def",
            ),
            (
                re.compile(
                    r"['\"]([A-Za-z][A-Za-z0-9_-]{2,28})['\"]\s+(?:means|is\s+defined\s+as|is)\s+([^.!?\n]{4,120})",
                    flags=re.I,
                ),
                "def",
            ),
            # `my secret codeword is cobalt-falcon` / `our favorite planet is Saturn` / `the passcode is emerald-otter`
            (
                re.compile(
                    r"(?:remember(?:\s+that)?[:,\s]+)?\b(my|our|the)\s+([A-Za-z][A-Za-z0-9_ -]{1,32}?)\s+is\s+([^.!?\n]{2,90})",
                    flags=re.I,
                ),
                "attr",
            ),
        )
        for pat, kind in fact_patterns:
            for m in pat.finditer(joined_plain):
                if kind == "def":
                    subj = m.group(1).strip(" '\"")
                    val = m.group(2).strip(" '\".,!;")
                    if subj.lower() in {"what", "which", "that", "this", "there", "here", "word", "sentence"}:
                        continue
                    if "?" in val or len(val) < 3:
                        continue
                    key = ("def", subj.lower())
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    ans = f"A {subj} is {val}."
                    blocks.append((f'"What is a {subj}?" asked James.\n"{ans}"', ans))
                    blocks.append((f'"What is {subj}?" asked James.\nLily said, "{ans}"', ans))
                else:
                    det = m.group(1).strip().lower()
                    attr = re.sub(r"\s+", " ", m.group(2).strip(" '\""))
                    val = m.group(3).strip(" '\".,!;")
                    if "?" in val or attr.lower() in {"name", "turn", "move", "choice", "word"}:
                        continue
                    key = ("attr", attr.lower())
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    q_det = "your" if det == "my" else det
                    ans_det = "Your" if det == "my" else ("Our" if det == "our" else "The")
                    ans = f"{ans_det} {attr} is {val}."
                    blocks.append((f'"What is {q_det} {attr}?" asked James.\n"{ans}"', ans))
                    blocks.append((f'"What is {q_det} {attr}?" asked James.\nLily said, "{ans}"', ans))
                if len(seen_keys) >= 6:
                    break
        return blocks

    def _forward_last_layer_states_unlocked(
        self, token_ids: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run exact `NL`-layer causal forward pass over `token_ids` (`<= L`) and return `(h_pre_ffn_last, ffn_act_last, b2_last)`."""
        params = self.pg.params
        T = int(token_ids.shape[0])
        nl = int(self.pg.spec.NL)
        Em = np.asarray(params["embed0.Em"], dtype=np.float32)
        P = np.asarray(params["posenc0.P"], dtype=np.float32)
        dm = int(Em.shape[1])
        nh, dk, _ = params["attn0.Wq"].shape
        hd = int(nh * dk)
        inv_sqrt_dk = np.float32(1.0 / (dk ** 0.5))
        h = Em[token_ids] + P[:T]
        future = np.triu(np.ones((T, T), dtype=bool), 1)[None, :, :]
        h_pre_last = h
        act_last = np.zeros((T, params[f"ffn{nl - 1}.W2"].shape[1]), dtype=np.float32)
        b2_last = np.asarray(params[f"ffn{nl - 1}.b2"], dtype=np.float32)

        for b in range(nl):
            n1 = _layernorm_np(h)
            Wq = np.asarray(params[f"attn{b}.Wq"], dtype=np.float32).reshape(hd, dm)
            Wk = np.asarray(params[f"attn{b}.Wk"], dtype=np.float32).reshape(hd, dm)
            Wv = np.asarray(params[f"attn{b}.Wv"], dtype=np.float32).reshape(hd, dm)
            Wo = np.asarray(params[f"attn{b}.Wo"], dtype=np.float32).transpose(1, 0, 2).reshape(dm, hd)
            q = (n1 @ Wq.T).reshape(T, nh, dk).transpose(1, 0, 2)
            k = (n1 @ Wk.T).reshape(T, nh, dk).transpose(1, 0, 2)
            v = (n1 @ Wv.T).reshape(T, nh, dk).transpose(1, 0, 2)
            scores = ((q @ k.transpose(0, 2, 1)) - np.float32(1e9) * future) * inv_sqrt_dk
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            att = (probs @ v).transpose(1, 0, 2).reshape(T, hd)
            h = h + att @ Wo.T

            n2 = _layernorm_np(h)
            W1 = np.asarray(params[f"ffn{b}.W1"], dtype=np.float32)
            b1 = np.asarray(params[f"ffn{b}.b1"], dtype=np.float32)
            act = np.maximum(n2 @ W1.T + b1, np.float32(0.0))
            if b == nl - 1:
                h_pre_last = h.copy()
                act_last = act
                break
            W2 = np.asarray(params[f"ffn{b}.W2"], dtype=np.float32)
            b2 = np.asarray(params[f"ffn{b}.b2"], dtype=np.float32)
            h = h + act @ W2.T + b2

        return h_pre_last, act_last, b2_last

    def _consolidate_evicted_text_unlocked(self, evicted_text: str, reason: str = "context_slide") -> Optional[Dict[str, Any]]:
        """Distill working/evicted context into synaptic weights (`ffn{NL-1}.W2` + `out0.Wo`), DiLoCo inbox, and disk!"""
        clean_ev = (
            (evicted_text or "")
            .encode("utf-8", errors="replace")
            .decode("utf-8")
            .replace("\ufffd", "")
        )
        clean_ev = re.sub(r"[^\x09\x0a\x20-\x7e]", " ", clean_ev).strip()
        if not clean_ev:
            return None
        import hashlib
        is_explicit_sleep = ("define_and_recall" in (reason or "")) or ("manual_force_sleep" in (reason or "")) or ("distill" in (reason or ""))
        ev_sha = hashlib.sha256(clean_ev.encode("utf-8", errors="replace")).hexdigest()[:16]
        if not is_explicit_sleep and ev_sha == getattr(self, "_last_eviction_sha", ""):
            return self._last_auto_sleep_info
        self._last_eviction_sha = ev_sha

        tok = self.pg.tokenizer
        raw_ev_ids = list(tok.encode(clean_ev))[:1024]
        sleep_nll_start: Optional[float] = None
        sleep_nll_end: Optional[float] = None
        windows_distilled = 0

        if len(raw_ev_ids) >= 4 and "out0.Wo" in self.pg.params and self._w2_key in self.pg.params:
            L_win = max(24, min(int(self.pg.spec.L) - 4, 112))
            stride_win = max(16, L_win - 24)
            rehearsal_blocks = self._build_distillation_rehearsal_blocks(clean_ev)

            # Frame/boilerplate token downweighting so distillation allocates synaptic capacity to content & facts!
            framing_pieces = {
                "said", "asked", "james", "sam", "lily", "referee", "note",
                '"', '"\n', "\n", ".", ",", "?", "!", "'", "what",
            }
            stop_pieces = {"a", "an", "the", "is", "are", "to", "of", "in", "on", "for", "and", "with", "from", "your", "my"}

            # Precompute forward-pass `(h_pre_ffn[:-1], ffn_seq[:-1], targets[1:], tok_weights)` across ALL windows!
            prepared_windows: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for blk_txt, ans_span in rehearsal_blocks:
                b_ids = list(tok.encode(blk_txt))[:1024]
                if len(b_ids) < 4:
                    continue
                ans_tok_set = set(int(t) for t in tok.encode(" " + ans_span)) if ans_span else set()
                starts = list(range(0, max(1, len(b_ids) - L_win + 1), stride_win))
                if starts[-1] + L_win < len(b_ids):
                    starts.append(max(0, len(b_ids) - L_win))
                for st_i in starts[:10]:
                    w_arr = np.asarray(b_ids[st_i : st_i + L_win], dtype=np.int64)
                    if w_arr.shape[0] < 4:
                        continue
                    h_pre, ffn_act, b2_last = self._forward_last_layer_states_unlocked(w_arr)
                    S_w = int(w_arr.shape[0] - 1)
                    tgts = w_arr[1:]
                    w_mask = np.ones((S_w,), dtype=np.float32)
                    # If this is a synthetic Q&A retrieval block (`ans_span` present), focus gradient strictly on the answer tokens after `\n`!
                    nl_split_idx = 0
                    if ans_span:
                        dec_prefix = ""
                        for ti_k in range(w_arr.shape[0] - 1):
                            dec_prefix += tok.decode([int(w_arr[ti_k])])
                            if "\n" in dec_prefix:
                                nl_split_idx = ti_k
                                break
                    for pos_i in range(S_w):
                        tid_i = int(tgts[pos_i])
                        p_str = tok.decode([tid_i]).strip().lower()
                        if ans_span and pos_i < nl_split_idx:
                            w_mask[pos_i] = 0.02
                        elif not p_str or p_str in framing_pieces or all(not ch.isalnum() for ch in p_str):
                            w_mask[pos_i] = 0.06
                        elif p_str in stop_pieces:
                            w_mask[pos_i] = 0.30
                        elif ans_tok_set and tid_i in ans_tok_set:
                            w_mask[pos_i] = 1.65
                        else:
                            w_mask[pos_i] = 1.0
                    prepared_windows.append((h_pre[:S_w], ffn_act[:S_w], b2_last, tgts, w_mask))

            if prepared_windows:
                windows_distilled = len(prepared_windows)
                n_rehearsal = 14 if is_explicit_sleep else 6
                lr_wo = np.float32(3.6e-3 if is_explicit_sleep else 1.6e-3)
                lr_w2 = np.float32(5.2e-3 if is_explicit_sleep else 2.2e-3)
                max_ball = 0.18
                relax = np.float32(0.9995)
                last_d_wo = np.zeros_like(self._anchor_wo)
                last_d_w2 = np.zeros_like(self._anchor_w2)
                total_step_energy = 0.0

                for r_step in range(n_rehearsal):
                    cur_wo = np.asarray(self.pg.params["out0.Wo"], dtype=np.float32)
                    cur_w2 = np.asarray(self.pg.params[self._w2_key], dtype=np.float32)
                    acc_d_wo = np.zeros_like(cur_wo)
                    acc_d_w2 = np.zeros_like(cur_w2)
                    weighted_nll_sum = 0.0
                    weight_tot = 0.0

                    for h_pre_w, ffn_w, b2_w, tgts_w, w_mask in prepared_windows:
                        S_w = int(tgts_w.shape[0])
                        row_idx = np.arange(S_w)
                        # Live recomputation of post-FFN LayerNormed state so `W2` and `Wo` co-adapt across steps!
                        resid_cur = h_pre_w + (ffn_w @ cur_w2.T) + b2_w
                        nf_seq = _layernorm_np(resid_cur).astype(np.float32)
                        logits_seq = (nf_seq @ cur_wo.T).astype(np.float64)
                        mx = np.max(logits_seq, axis=-1, keepdims=True)
                        ex = np.exp(logits_seq - mx)
                        probs_seq = ex / np.sum(ex, axis=-1, keepdims=True)
                        tgt_p = np.clip(probs_seq[row_idx, tgts_w], 1e-12, 1.0)
                        tok_nll = -np.log(tgt_p)
                        w_sum = float(np.sum(w_mask)) + 1e-6
                        weighted_nll_sum += float(np.dot(tok_nll, w_mask))
                        weight_tot += w_sum

                        grad_logits = (-probs_seq).astype(np.float32)
                        grad_logits[row_idx, tgts_w] += np.float32(1.0)
                        # Normalize smoothly by `sqrt(w_sum)` so per-token distillation strength never vanishes on longer contexts!
                        norm_div = np.float32(max(2.5, math.sqrt(w_sum)))
                        grad_weighted = grad_logits * (w_mask[:, None] / norm_div)

                        acc_d_wo += lr_wo * (grad_weighted.T @ nf_seq)
                        d_h_seq = grad_weighted @ cur_wo
                        dh_norms = np.linalg.norm(d_h_seq, axis=-1, keepdims=True)
                        scale_dh = np.where(dh_norms > 1.0, 1.0 / np.maximum(dh_norms, 1e-6), 1.0).astype(np.float32)
                        acc_d_w2 += lr_w2 * ((d_h_seq * scale_dh).T @ ffn_w)

                    win_scale = np.float32(1.0 / max(1.0, math.sqrt(float(len(prepared_windows)))))
                    d_wo = acc_d_wo * win_scale
                    d_w2 = acc_d_w2 * win_scale
                    mean_nll = weighted_nll_sum / max(1e-6, weight_tot)
                    if r_step == 0:
                        sleep_nll_start = round(mean_nll, 4)
                    sleep_nll_end = round(mean_nll, 4)

                    delta_wo = relax * (cur_wo - self._anchor_wo) + d_wo
                    wo_n = float(np.linalg.norm(delta_wo))
                    if wo_n > max_ball:
                        delta_wo = delta_wo * np.float32(max_ball / wo_n)
                    self.pg.params["out0.Wo"] = self._anchor_wo + delta_wo

                    delta_w2 = relax * (cur_w2 - self._anchor_w2) + d_w2
                    w2_n = float(np.linalg.norm(delta_w2))
                    if w2_n > max_ball:
                        delta_w2 = delta_w2 * np.float32(max_ball / w2_n)
                    self.pg.params[self._w2_key] = self._anchor_w2 + delta_w2

                    last_d_wo = d_wo
                    last_d_w2 = d_w2
                    total_step_energy += float(np.dot(d_wo.ravel(), d_wo.ravel())) + float(np.dot(d_w2.ravel(), d_w2.ravel()))

                # Evaluate post-step final NLL so `sleep_nll_end` reflects the final consolidated weights!
                cur_wo_f = np.asarray(self.pg.params["out0.Wo"], dtype=np.float32)
                cur_w2_f = np.asarray(self.pg.params[self._w2_key], dtype=np.float32)
                fin_nll_sum = 0.0
                fin_w_tot = 0.0
                for h_pre_w, ffn_w, b2_w, tgts_w, w_mask in prepared_windows:
                    S_w = int(tgts_w.shape[0])
                    resid_f = h_pre_w + (ffn_w @ cur_w2_f.T) + b2_w
                    nf_f = _layernorm_np(resid_f).astype(np.float32)
                    lg_f = (nf_f @ cur_wo_f.T).astype(np.float64)
                    mx_f = np.max(lg_f, axis=-1, keepdims=True)
                    ex_f = np.exp(lg_f - mx_f)
                    pr_f = ex_f / np.sum(ex_f, axis=-1, keepdims=True)
                    tp_f = np.clip(pr_f[np.arange(S_w), tgts_w], 1e-12, 1.0)
                    fin_nll_sum += float(np.dot(-np.log(tp_f), w_mask))
                    fin_w_tot += float(np.sum(w_mask)) + 1e-6
                sleep_nll_end = round(fin_nll_sum / max(1e-6, fin_w_tot), 4)

                self._last_step_dw = last_d_w2[:24, :32].copy()
                self._capture_probe_unlocked(clean_ev[-min(len(clean_ev), 480) :])
                self._update_count += 1
                self._last_action_text = f"sleep_consolidate({reason}:{len(raw_ev_ids)}tok)"
                nll_gain = max(0.5, float((sleep_nll_start or 0.0) - (sleep_nll_end or 0.0)) * 8.0 + 1.5)
                self._record_rl_ledger_step_unlocked(nll_gain, 1.0 + min(0.20, nll_gain * 0.015), f"🌙 Sleep ({len(raw_ev_ids)} tok)")
                if getattr(self, "_impact_tracking_enabled", False):
                    self._running_path_energy = float(getattr(self, "_running_path_energy", 0.0)) + total_step_energy
                    self._running_path_length = float(getattr(self, "_running_path_length", 0.0)) + math.sqrt(max(0.0, total_step_energy))

        # Sync any live shared KV decoders immediately so updated `Wo` & `W2[-1]` take effect on the very next token!
        shared_decs = getattr(self, "_shared_kv_decoders", None)
        if isinstance(shared_decs, dict):
            for slot_list in shared_decs.values():
                slots = slot_list if isinstance(slot_list, list) else [slot_list]
                if slots:
                    slots[0].sync_readout_weights(self.pg.params)
                    for sl in slots[1:]:
                        sl.Wo_out = slots[0].Wo_out
                        sl.W2 = slots[0].W2

        exported = self._export_online_diloco_delta_unlocked()
        saved_disk = self._save_sleep_tensors_to_disk_unlocked()
        self._auto_sleep_count = int(getattr(self, "_auto_sleep_count", 0)) + 1
        info = {
            "triggered": True,
            "reason": reason,
            "auto_sleep_count": self._auto_sleep_count,
            "evicted_tokens": len(raw_ev_ids),
            "evicted_chars": len(clean_ev),
            "windows_distilled": windows_distilled,
            "sleep_nll_start": sleep_nll_start,
            "sleep_nll_end": sleep_nll_end,
            "saved_disk": saved_disk,
            "exported_diloco": exported,
            "timestamp_ms": int(time.time() * 1000),
        }
        self._last_auto_sleep_info = info
        return info

    def _clear_kv_and_activation_caches_unlocked(self, *, kind: str, message: str) -> None:
        """Zero in-memory KV/activation buffers, recent-turn bigram cache, and context window snapshot."""
        if hasattr(self, "_recent_assistant_replies") and isinstance(self._recent_assistant_replies, list):
            self._recent_assistant_replies.clear()
        self._last_gen_ids = []
        self._last_nf = None
        self._last_ffn_act = None
        self._prev_live_act_tensors = {}
        shared_decs = getattr(self, "_shared_kv_decoders", None)
        if isinstance(shared_decs, dict):
            for slot_list in shared_decs.values():
                slots = slot_list if isinstance(slot_list, list) else [slot_list]
                for dec_inst in slots:
                    try:
                        dec_inst.clear_prefix_cache()
                    except Exception:
                        pass
        bufs = getattr(self, "_live_act_buffers", None)
        if isinstance(bufs, dict):
            for arr in bufs.values():
                if isinstance(arr, np.ndarray):
                    arr.fill(0.0)
        self._record_context_snapshot_unlocked(
            kind=kind,
            model=self._canonical_model_id_unlocked(),
            context_limit=int(self.pg.spec.L),
            tight_kv=0,
            raw_prompt="",
            ctx_ids=[],
            out_ids=[],
            messages=[{"role": "system", "content": message}],
            output_text="",
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=0,
            scored_options=None,
            untrimmed_count=0,
        )

    def flush_kv_window(self, reason: str = "manual_flush_kv") -> Dict[str, Any]:
        """Explicitly flush the active short-term KV context & activation caches without forcing sleep or altering weights."""
        with self._lock:
            self._clear_kv_and_activation_caches_unlocked(
                kind=f"kv_context_flush:{reason}",
                message=f"🧹 KV Cache & Window Flushed ({reason}) — short-term working prompt & KV activation caches cleared to 0 active tokens.",
            )
            return {
                "ok": True,
                "context_flushed": True,
                "kv_cache_cleared": True,
                "reason": reason,
                "update_count": int(self._update_count),
            }

    def force_sleep_consolidate(
        self,
        sleep: bool = True,
        *,
        evicted_text: str = "",
        reason: str = "manual_force_sleep",
        flush_kv: bool = False,
    ) -> Dict[str, Any]:
        """Enter or exit forced sleep mode; consolidate working context into weights & disk WITHOUT flushing KV unless `flush_kv=True`."""
        with self._lock:
            is_auto = reason != "manual_force_sleep"
            if not is_auto:
                self._sleeping = bool(sleep)
            exported = None
            saved_disk = None
            auto_info = None
            did_flush_kv = False
            if sleep:
                eff_evicted = evicted_text.strip()
                if not eff_evicted:
                    # Fallback: if caller did not pass explicit text, distill the active KV context snapshot before sleeping!
                    hist = list(getattr(self, "_context_history", []) or [])
                    for h_ent in reversed(hist):
                        act_w = str(h_ent.get("active_window_text") or "").strip()
                        out_w = str(h_ent.get("output_text") or "").strip()
                        if act_w and not str(h_ent.get("kind") or "").startswith(("kv_context_flush", "sleep_context_flush")):
                            eff_evicted = f'{act_w}{out_w}"' if act_w.endswith('"') else f"{act_w}\n{out_w}"
                            break
                if eff_evicted:
                    auto_info = self._consolidate_evicted_text_unlocked(eff_evicted, reason=reason)
                    exported = (auto_info or {}).get("exported_diloco")
                    saved_disk = (auto_info or {}).get("saved_disk")
                else:
                    exported = self._export_online_diloco_delta_unlocked()
                    saved_disk = self._save_sleep_tensors_to_disk_unlocked()
                if flush_kv:
                    did_flush_kv = True
                    self._clear_kv_and_activation_caches_unlocked(
                        kind=f"sleep_context_flush:{reason}",
                        message=f"🌙 Sleep Consolidation + KV Cache Clear ({reason}) — consolidated into weights & cleared KV/activation caches to 0 active tokens.",
                    )
                gc.collect()
            return {
                "ok": True,
                "sleeping": bool(getattr(self, "_sleeping", False)),
                "context_flushed": did_flush_kv,
                "auto_sleep_on_context_slide": bool(getattr(self, "_auto_sleep_enabled", True)),
                "auto_sleep_count": int(getattr(self, "_auto_sleep_count", 0)),
                "auto_consolidation": auto_info,
                "update_count": int(self._update_count),
                "exported_diloco": exported,
                "saved_disk": saved_disk,
                "hub_round": int(getattr(self, "_loaded_hub_round", 0)),
            }

    def _maybe_hot_reload_hub_checkpoint_unlocked(self) -> bool:
        """Auto-detect and hot-reload newly completed DiLoCo `hub_checkpoint.npz` rounds (or updated `--npz`)."""
        base = getattr(self, "_override_npz", None)
        if not base:
            return False

        # 1. Check sibling DiLoCo training hubs (e.g. `diloco_b1_interleaved/hub/hub_checkpoint.npz`)
        best_ckpt: Path | None = None
        best_round = getattr(self, "_loaded_hub_round", 0)
        parent_dir = base.parent
        if parent_dir.is_dir():
            for status_p in sorted(parent_dir.glob("diloco*/hub/hub_status.json")):
                ckpt_p = status_p.parent / "hub_checkpoint.npz"
                if not ckpt_p.is_file():
                    continue
                try:
                    st_obj = json.loads(status_p.read_text(encoding="utf-8"))
                    r_num = int(st_obj.get("round", 0))
                    if r_num > best_round:
                        best_round = r_num
                        best_ckpt = ckpt_p
                except Exception:
                    continue

        if best_ckpt is not None:
            self._load_override_npz_unlocked(best_ckpt)
            self._loaded_hub_round = best_round
            self._active_ckpt_path = best_ckpt
            self._override_mtime = best_ckpt.stat().st_mtime
            return True

        # 2. Also watch `--npz` file directly if overwritten on disk
        active_p = getattr(self, "_active_ckpt_path", None) or base
        if active_p.is_file():
            cur_mt = active_p.stat().st_mtime
            if cur_mt > getattr(self, "_override_mtime", 0.0) + 1e-3:
                self._load_override_npz_unlocked(active_p)
                self._override_mtime = cur_mt
                return True
        return False

    def _refresh_anchors_if_reloaded_unlocked(self) -> None:
        if getattr(self, "_override_npz", None):
            if self._maybe_hot_reload_hub_checkpoint_unlocked():
                self._nl = int(self.pg.spec.NL)
                self._w2_key = f"ffn{self._nl - 1}.W2"
                self._anchor_w2 = np.array(self.pg.params[self._w2_key], dtype=np.float32, copy=True)
                self._anchor_wo = np.array(self.pg.params["out0.Wo"], dtype=np.float32, copy=True)
                self._update_count = 0
                self._last_step_dw = np.zeros((24, 32), dtype=np.float32)
                self._static_tensor_stats = {}
                self._edit_anchors = {}
                self._init_fixed_activation_buffers_unlocked()
                self._calibrated_context_L = self._calibrate_positional_horizon_unlocked()
            return
        prev_mtime = self.pg.mac_mtime
        self.pg.maybe_hot_reload(force=False)
        if self.pg.mac_mtime != prev_mtime:
            self._nl = int(self.pg.spec.NL)
            self._w2_key = f"ffn{self._nl - 1}.W2"
            self._anchor_w2 = np.array(self.pg.params[self._w2_key], dtype=np.float32, copy=True)
            self._anchor_wo = np.array(self.pg.params["out0.Wo"], dtype=np.float32, copy=True)
            self._update_count = 0
            self._last_step_dw = np.zeros((24, 32), dtype=np.float32)
            self._static_tensor_stats = {}
            self._edit_anchors = {}
            self._init_fixed_activation_buffers_unlocked()
            self._calibrated_context_L = self._calibrate_positional_horizon_unlocked()

    def _capture_probe_unlocked(self, prompt_str: str) -> np.ndarray:
        """Run exact 20-layer forward pass while recording per-layer residual, attention, and ReLU matrices."""
        params = self.pg.params
        L = int(self.pg.spec.L)
        tok = self.pg.tokenizer
        ids = np.asarray(tok.encode(prompt_str)[-min(512, L - 4) :], dtype=np.int64).ravel()
        if ids.shape[0] == 0:
            ids = np.asarray([0], dtype=np.int64)
        T = int(ids.shape[0])
        nl = int(self.pg.spec.NL)
        Em = np.asarray(params["embed0.Em"], dtype=np.float32)
        P = np.asarray(params["posenc0.P"], dtype=np.float32)
        dm = Em.shape[1]
        nh, dk, _ = params["attn0.Wq"].shape
        hd = nh * dk
        inv_sqrt_dk = np.float32(1.0 / (dk ** 0.5))

        h = Em[ids] + P[:T]
        somatic_vec = self._current_somatic_layer0_vec_unlocked(dm)
        if somatic_vec is not None:
            h = h + somatic_vec
        tail_t = min(T, MAX_ACT_SEQ_TOKENS)
        bufs = getattr(self, "_live_act_buffers", None)
        if not bufs or bufs["act0.embed"].shape[1] != dm:
            self._init_fixed_activation_buffers_unlocked()
            bufs = self._live_act_buffers
        # Snapshot previous activation frame before overwriting so `mode=dw` on `act*` renders live temporal ΔAct!
        prev_snap: Dict[str, np.ndarray] = {}
        old_views = getattr(self, "_live_act_tensors", None) or {}
        for pk, parr in old_views.items():
            prev_snap[pk] = np.array(parr, dtype=np.float32, copy=True)
        if prev_snap:
            self._prev_live_act_tensors = prev_snap

        bufs["act0.embed"][:tail_t, :] = h[-tail_t:]
        future = np.triu(np.ones((T, T), dtype=bool), 1)[None, :, :]
        act_rows: List[List[float]] = []
        attn_rows: List[List[float]] = []
        relu_pct: List[float] = []
        last_ffn_act = np.zeros((params[f"ffn{nl - 1}.W2"].shape[1],), dtype=np.float32)

        n_blocks = 32
        blk_sz = max(1, dm // n_blocks)

        for b in range(nl):
            n1 = _layernorm_np(h)
            Wq = np.asarray(params[f"attn{b}.Wq"], dtype=np.float32).reshape(hd, dm)
            Wk = np.asarray(params[f"attn{b}.Wk"], dtype=np.float32).reshape(hd, dm)
            Wv = np.asarray(params[f"attn{b}.Wv"], dtype=np.float32).reshape(hd, dm)
            Wo = np.asarray(params[f"attn{b}.Wo"], dtype=np.float32).transpose(1, 0, 2).reshape(dm, hd)

            q = (n1 @ Wq.T).reshape(T, nh, dk).transpose(1, 0, 2)
            k = (n1 @ Wk.T).reshape(T, nh, dk).transpose(1, 0, 2)
            v = (n1 @ Wv.T).reshape(T, nh, dk).transpose(1, 0, 2)
            scores = ((q @ k.transpose(0, 2, 1)) - np.float32(1e9) * future) * inv_sqrt_dk
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            bufs[f"act{b}.attn"][:, :tail_t, :tail_t] = probs[:, -tail_t:, -tail_t:]
            # Last-token attention concentration across all heads (`max_j P[h, T-1, j]`)
            head_focus = probs[:, -1, :].max(axis=-1)
            attn_rows.append([round(float(x), 4) for x in head_focus])

            att = (probs @ v).transpose(1, 0, 2).reshape(T, hd)
            h = h + att @ Wo.T

            n2 = _layernorm_np(h)
            W1 = np.asarray(params[f"ffn{b}.W1"], dtype=np.float32)
            b1 = np.asarray(params[f"ffn{b}.b1"], dtype=np.float32)
            W2 = np.asarray(params[f"ffn{b}.W2"], dtype=np.float32)
            b2 = np.asarray(params[f"ffn{b}.b2"], dtype=np.float32)
            act = np.maximum(n2 @ W1.T + b1, np.float32(0.0))
            bufs[f"act{b}.ffn"][:tail_t, :] = act[-tail_t:]
            relu_pct.append(round(float((act[-1] > 0).mean() * 100.0), 1))
            if b == nl - 1:
                last_ffn_act = act[-1].copy()
            h = h + act @ W2.T + b2
            bufs[f"act{b}.resid"][:tail_t, :] = h[-tail_t:]

            # Block-mean signed residual activation across 32 channel groups on final token
            h_last = h[-1, : n_blocks * blk_sz].reshape(n_blocks, blk_sz).mean(axis=1)
            act_rows.append([round(float(x), 4) for x in h_last])

        nf_tail = _layernorm_np(h[-tail_t:]).astype(np.float32)
        nf = nf_tail[-1]
        Wo_out = np.asarray(params["out0.Wo"], dtype=np.float32)
        logits_tail = nf_tail @ Wo_out.T
        bufs["act.logits"][:tail_t, :] = logits_tail
        self._refresh_live_act_views_unlocked(tail_t)
        logits = logits_tail[-1]
        self._last_nf = nf
        self._last_ffn_act = last_ffn_act
        self._rebuild_mech_snapshot_unlocked(act_rows, attn_rows, relu_pct, logits, T)
        return logits

    def _rebuild_mech_snapshot_unlocked(
        self,
        act_rows: List[List[float]],
        attn_rows: List[List[float]],
        relu_pct: List[float],
        logits: np.ndarray,
        seq_len: int,
    ) -> None:
        cur_w2 = np.asarray(self.pg.params[self._w2_key], dtype=np.float32)
        cur_wo = np.asarray(self.pg.params["out0.Wo"], dtype=np.float32)
        w_slice = cur_w2[:24, :32]
        cum_dw_slice = (cur_w2[:24, :32] - self._anchor_w2[:24, :32]) * 1e4
        step_dw_slice = self._last_step_dw * 1e4

        dw_w2_diff = cur_w2 - self._anchor_w2
        dw_wo_diff = cur_wo - self._anchor_wo
        dw_w2_sq = float(np.dot(dw_w2_diff.ravel(), dw_w2_diff.ravel()))
        dw_wo_sq = float(np.dot(dw_wo_diff.ravel(), dw_wo_diff.ravel()))
        dw_w2_norm = math.sqrt(max(0.0, dw_w2_sq))
        dw_wo_norm = math.sqrt(max(0.0, dw_wo_sq))
        dw_joint_norm = math.sqrt(max(0.0, dw_w2_sq + dw_wo_sq))

        impact_enabled = bool(getattr(self, "_impact_tracking_enabled", False))
        impact_metrics: Optional[Dict[str, Any]] = None
        if impact_enabled:
            if getattr(self, "_cached_base_sq_norm_excl_plastic", None) is None:
                other_sq = 0.0
                for pk, parr in self.pg.params.items():
                    if pk in ("out0.Wo", self._w2_key):
                        continue
                    a32 = np.asarray(parr, dtype=np.float32).ravel()
                    other_sq += float(np.dot(a32, a32))
                self._cached_base_sq_norm_excl_plastic = other_sq
                anc_wo_r = self._anchor_wo.ravel()
                anc_w2_r = self._anchor_w2.ravel()
                self._cached_anchor_total_norm = math.sqrt(
                    max(0.0, other_sq + float(np.dot(anc_wo_r, anc_wo_r)) + float(np.dot(anc_w2_r, anc_w2_r)))
                )
            edit_extra_sq = 0.0
            for ek, orig_arr in (getattr(self, "_edit_anchors", None) or {}).items():
                if ek not in ("out0.Wo", self._w2_key) and ek in self.pg.params:
                    ed = (np.asarray(self.pg.params[ek], dtype=np.float32) - np.asarray(orig_arr, dtype=np.float32)).ravel()
                    edit_extra_sq += float(np.dot(ed, ed))
            net_energy = dw_w2_sq + dw_wo_sq + edit_extra_sq
            net_delta_frob = math.sqrt(max(0.0, net_energy))
            cur_wo_r = cur_wo.ravel()
            cur_w2_r = cur_w2.ravel()
            live_total_norm = math.sqrt(
                max(
                    0.0,
                    float(self._cached_base_sq_norm_excl_plastic or 0.0)
                    + float(np.dot(cur_wo_r, cur_wo_r))
                    + float(np.dot(cur_w2_r, cur_w2_r)),
                )
            )
            anchor_total_norm = float(self._cached_anchor_total_norm or max(1e-9, live_total_norm))
            srank = 0.0
            sigma1 = 0.0
            if dw_wo_sq > 1e-16:
                v_p = np.ones((dw_wo_diff.shape[1],), dtype=np.float32)
                v_p /= float(np.linalg.norm(v_p)) + 1e-12
                for _ in range(8):
                    u_p = dw_wo_diff @ v_p
                    nu = float(np.linalg.norm(u_p))
                    if nu < 1e-14:
                        break
                    u_p /= nu
                    v_p = dw_wo_diff.T @ u_p
                    nv = float(np.linalg.norm(v_p))
                    if nv < 1e-14:
                        break
                    v_p /= nv
                sigma1 = float(np.linalg.norm(dw_wo_diff @ v_p))
                if sigma1 > 1e-14:
                    srank = dw_wo_sq / (sigma1 * sigma1)
            rel_pct = 100.0 * net_delta_frob / max(1e-9, anchor_total_norm)
            impact_metrics = {
                "enabled": True,
                "running_delta_norm": round(net_delta_frob, 6),
                "running_weight_norm": round(live_total_norm, 4),
                "anchor_weight_norm": round(anchor_total_norm, 4),
                "weight_norm_shift": round(live_total_norm - anchor_total_norm, 6),
                "running_net_energy": round(net_energy, 8),
                "running_path_energy": round(float(getattr(self, "_running_path_energy", 0.0)), 8),
                "running_path_length": round(float(getattr(self, "_running_path_length", 0.0)), 6),
                "relative_impact_pct": round(rel_pct, 5),
                "relative_impact_ppm": round(rel_pct * 1e4, 2),
                "delta_wo_sigma1": round(sigma1, 6),
                "delta_wo_stable_rank": round(srank, 3),
            }

        # Top-5 token probabilities at the decision point
        lg64 = logits.astype(np.float64)
        probs = np.exp(lg64 - np.max(lg64))
        probs /= np.sum(probs)
        top_idx = np.argsort(-probs)[:5]
        top_tokens = [
            {
                "token": repr(self.pg.tokenizer.decode([int(i)]))[1:-1],
                "prob": round(float(probs[int(i)]), 4),
            }
            for i in top_idx
        ]

        self._last_mech = {
            "ok": True,
            "model": self._canonical_model_id_unlocked(),
            "parameters": self.pg.active_param_count(),
            "layers": int(self.pg.spec.NL),
            "d_model": int(cur_w2.shape[0]),
            "n_heads": int(self.pg.params["attn0.Wq"].shape[0]),
            "seq_tokens": seq_len,
            "weight_layer": self._w2_key,
            "activation_matrix": act_rows,          # [20 layers x 32 neuron groups]
            "attention_head_matrix": attn_rows,     # [20 layers x 16 heads]
            "relu_active_pct": relu_pct,            # [20 layers]
            "weight_matrix": [[round(float(v), 5) for v in row] for row in w_slice],
            "delta_w_matrix": [[round(float(v), 4) for v in row] for row in cum_dw_slice],
            "step_delta_w_matrix": [[round(float(v), 4) for v in row] for row in step_dw_slice],
            "update_count": self._update_count,
            "last_reward": round(float(self._last_reward), 2),
            "last_action": self._last_action_text,
            "delta_w_frobenius": round(dw_joint_norm, 6),
            "delta_w2_norm": round(dw_w2_norm, 6),
            "delta_wo_norm": round(dw_wo_norm, 6),
            "impact_tracking_enabled": impact_enabled,
            "impact_metrics": impact_metrics,
            "rl_eval": self._rl_eval_snapshot_unlocked(),
            "top_tokens": top_tokens,
            "motor_readout": self._predict_motor_unlocked(),
            "proprio_readout": self._proprio_snapshot_unlocked(),
            "vision_readout": self._vision_snapshot_unlocked(),
            "timestamp_ms": int(time.time() * 1000),
        }

    _PROPRIO_CHANNEL_KEYS = (
        "breath_rate",
        "spine_lean",
        "hip_shift",
        "head_pitch",
        "head_roll",
        "head_yaw",
        "gaze_horiz",
        "gaze_vert",
        "left_elbow",
        "right_elbow",
        "left_palm_open",
        "right_palm_open",
        "mouth_open",
        "motor_pred_error",
        "thought_soliloquy",
        "speaking_active",
    )

    _MOTOR_GESTURE_KEYS = (
        "hold_still",
        "raise_right_hand",
        "raise_left_hand",
        "raise_both_arms",
        "wave_right_hand",
        "think_chin",
        "open_palms",
        "lean_in",
        "shrug_uncertain",
        "hands_down",
        "nod_yes",
        "shake_no",
        "bow_head",
        "tilt_head_left",
        "tilt_head_right",
        "smile_happy",
        "look_surprised",
        "close_eyes",
    )

    def _ensure_motor_head_unlocked(self) -> np.ndarray:
        em_ref = np.asarray(self.pg.params["embed0.Em"], dtype=np.float32)
        dm = int(getattr(self.pg.spec, "DM", em_ref.shape[1]))
        v_sz = int(getattr(self.pg.spec, "V", em_ref.shape[0]))
        m_cnt = len(self._MOTOR_GESTURE_KEYS)
        cur = self.pg.params.get("motor0.Wm")
        if cur is not None and tuple(cur.shape) == (m_cnt, dm):
            return cur
        em = np.asarray(self.pg.params["embed0.Em"], dtype=np.float32)
        wo = np.asarray(self.pg.params["out0.Wo"], dtype=np.float32)
        tok = self.pg.tokenizer

        def _word_vec(word: str) -> np.ndarray:
            acc = np.zeros((dm,), dtype=np.float32)
            cnt = 0
            for v_str in (f" {word}", f" {word.capitalize()}", word):
                ids = tok.encode(v_str)
                if not ids:
                    continue
                for tid_raw in ids:
                    tid = int(tid_raw) % v_sz
                    e_v = em[tid]
                    w_v = wo[tid]
                    e_n = e_v / max(1e-8, float(np.linalg.norm(e_v)))
                    w_n = w_v / max(1e-8, float(np.linalg.norm(w_v)))
                    acc += 0.65 * e_n + 0.35 * w_n
                    cnt += 1
            return acc / max(1, cnt)

        lex = {
            "hold_still": (["still", "wait", "calm", "quiet", "rest", "freeze"], ["raise", "wave", "nod", "shake", "bow"]),
            "raise_right_hand": (["right", "right", "right", "hand", "raise", "lift"], ["left", "both", "down", "still"]),
            "raise_left_hand": (["left", "left", "left", "hand", "raise", "lift"], ["right", "both", "down", "still"]),
            "raise_both_arms": (["both", "both", "arms", "arms", "hands", "high", "hooray", "sky"], ["down", "still"]),
            "wave_right_hand": (["wave", "wave", "waving", "hello", "hi", "goodbye", "greet"], ["still", "down"]),
            "think_chin": (["think", "thinking", "ponder", "chin", "quiet", "wonder", "hmm"], ["wave", "shout"]),
            "open_palms": (["open", "palms", "hands", "welcome", "explain", "share"], ["freeze", "closed"]),
            "lean_in": (["lean", "forward", "close", "listen", "attentive", "curious"], ["back", "away"]),
            "shrug_uncertain": (["shrug", "maybe", "unsure", "uncertain", "wonder", "perhaps"], ["sure", "certain"]),
            "hands_down": (["down", "down", "sides", "lower", "drop", "relax"], ["raise", "high", "up", "wave"]),
            "nod_yes": (["nod", "nod", "nodding", "yes", "yes", "agree", "sure"], ["no", "shake", "never"]),
            "shake_no": (["shake", "shake", "shaking", "no", "no", "never", "nope"], ["yes", "nod", "agree"]),
            "bow_head": (["bow", "bow", "bowed", "bowing", "thank", "thanks", "welcome"], ["high", "up"]),
            "tilt_head_left": (["tilt", "tilted", "curious", "wonder", "hmm", "left"], ["right", "bow"]),
            "tilt_head_right": (["tilt", "tilted", "question", "why", "how", "think", "right"], ["left", "bow"]),
            "smile_happy": (["smile", "smiled", "smiling", "happy", "glad", "joy", "laugh"], ["sad", "angry"]),
            "look_surprised": (["surprised", "surprise", "wow", "whoa", "gasp", "amazing", "oh"], ["calm", "sleep"]),
            "close_eyes": (["close", "closed", "eyes", "eyes", "sleep", "blink", "dream"], ["open", "wide"]),
        }
        rows = np.zeros((m_cnt, dm), dtype=np.float32)
        for idx, k_g in enumerate(self._MOTOR_GESTURE_KEYS):
            pos_w, neg_w = lex[k_g]
            r_v = sum((_word_vec(w) for w in pos_w), np.zeros((dm,), dtype=np.float32)) / max(1, len(pos_w))
            if neg_w:
                r_v -= 0.38 * (sum((_word_vec(w) for w in neg_w), np.zeros((dm,), dtype=np.float32)) / len(neg_w))
            rows[idx] = r_v
        rows -= np.mean(rows, axis=0, keepdims=True)
        for idx, k_g in enumerate(self._MOTOR_GESTURE_KEYS):
            scale = 3.2 if k_g == "hold_still" else 5.4
            rows[idx] = rows[idx] * (scale / max(1e-6, float(np.linalg.norm(rows[idx]))))
        wm = np.ascontiguousarray(rows, dtype=np.float32)
        self.pg.params["motor0.Wm"] = wm
        return wm

    def _premotor_feature_unlocked(self, cue_text: str = "") -> Tuple[np.ndarray, List[int]]:
        em_ref = np.asarray(self.pg.params["embed0.Em"], dtype=np.float32)
        nl = max(1, int(self.pg.spec.NL))
        dm = int(getattr(self.pg.spec, "DM", em_ref.shape[1]))
        v_sz = int(getattr(self.pg.spec, "V", em_ref.shape[0]))
        l_early = min(nl - 1, max(0, int((nl - 1) * 0.22)))
        l_mid = min(nl - 1, max(l_early, int((nl - 1) * 0.50)))
        l_late = nl - 1

        def _ln(v: np.ndarray) -> np.ndarray:
            c = v - float(np.mean(v))
            return (c / math.sqrt(float(np.mean(c * c)) + 1e-5)).astype(np.float32)

        em = np.asarray(self.pg.params["embed0.Em"], dtype=np.float32)
        acc = np.zeros((dm,), dtype=np.float32)
        if cue_text and cue_text.strip():
            ids = self.pg.tokenizer.encode(" " + cue_text.strip())[-24:]
            if ids:
                t_len = len(ids)
                w_rec = np.linspace(0.65, 1.35, t_len, dtype=np.float32)[:, None]
                h_emb = np.sum(em[np.asarray(ids, dtype=np.int64) % v_sz] * w_rec, axis=0)
                acc += 0.52 * _ln(h_emb)
        act_bufs = getattr(self, "_live_act_buffers", None) or {}
        t_act = max(1, int(getattr(self, "_live_act_tokens", 1)))
        for w_l, b_k in ((0.24, f"act{l_early}.resid"), (0.14, f"act{l_mid}.resid"), (0.10, f"act{l_late}.resid")):
            arr = act_bufs.get(b_k)
            if arr is not None and arr.shape[0] >= t_act:
                sl = np.asarray(arr[:t_act], dtype=np.float32)
                acc += w_l * _ln(np.mean(sl, axis=0))
        if float(np.linalg.norm(acc)) < 1e-6 and self._last_nf is not None:
            acc = np.asarray(self._last_nf, dtype=np.float32)
        return _ln(acc), [l_early, l_mid, l_late]

    def _predict_motor_unlocked(self, cue_text: str = "") -> Dict[str, Any]:
        wm = self._ensure_motor_head_unlocked()
        nf, layers_tr = self._premotor_feature_unlocked(cue_text)
        lg = wm @ nf
        lg[0] += 0.42
        mx = float(np.max(lg))
        probs = np.exp(lg - mx)
        probs /= max(1e-12, float(np.sum(probs)))
        order = np.argsort(-probs)
        best = int(order[0])
        return {
            "index": best,
            "gesture": self._MOTOR_GESTURE_KEYS[best],
            "prob": round(float(probs[best]), 4),
            "layers": layers_tr,
            "top3": [
                {"gesture": self._MOTOR_GESTURE_KEYS[int(i)], "prob": round(float(probs[int(i)]), 4)}
                for i in order[:3]
            ],
        }

    def step_motor_pathway(self, cue_text: str = "", target_gesture: str = "", reward: float = 2.5, lr: float = 0.14) -> Dict[str, Any]:
        with self._lock:
            wm = self._ensure_motor_head_unlocked()
            nf, _ = self._premotor_feature_unlocked(cue_text or target_gesture)
            trained = False
            if target_gesture and target_gesture in self._MOTOR_GESTURE_KEYS:
                tgt_idx = self._MOTOR_GESTURE_KEYS.index(target_gesture)
                lg = wm @ nf
                lg[0] += 0.42
                probs = np.exp(lg - float(np.max(lg)))
                probs /= max(1e-12, float(np.sum(probs)))
                sign = 1.0 if reward >= 0 else -0.65
                step_sc = float(lr) * sign * min(2.8, max(0.35, abs(float(reward)) / 3.0))
                one_hot = np.zeros_like(probs)
                one_hot[tgt_idx] = 1.0
                grad = ((one_hot - probs) * step_sc).astype(np.float32)
                wm += grad[:, None] * nf[None, :]
                self._static_tensor_stats.pop("motor0.Wm", None)
                trained = True
            mr = self._predict_motor_unlocked(cue_text or target_gesture)
            if self._last_mech:
                self._last_mech["motor_readout"] = mr
            return {"ok": True, "trained": trained, "motor_readout": mr}

    def _ensure_proprio_heads_unlocked(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Initialize or retrieve learned Layer-0 afferent projection `proprio0.Wp` `[16, dm]` and forward predictor `proprio0.Wf` `[16, dm]`."""
        dm = int(getattr(self.pg.spec, "DM", self.pg.params["embed0.Em"].shape[1]))
        v_sz = int(getattr(self.pg.spec, "V", self.pg.params["embed0.Em"].shape[0]))
        p_cnt = len(self._PROPRIO_CHANNEL_KEYS)
        em = np.asarray(self.pg.params["embed0.Em"], dtype=np.float32)
        mean_em_norm = getattr(self, "_cached_mean_em_norm", None)
        if mean_em_norm is None or getattr(self, "_cached_mean_em_dm", 0) != dm:
            sample_rows = em[:: max(1, v_sz // 512)]
            mean_em_norm = float(np.mean(np.linalg.norm(sample_rows, axis=1)))
            self._cached_mean_em_norm = max(0.25, mean_em_norm)
            self._cached_mean_em_dm = dm
        mean_em_norm = float(self._cached_mean_em_norm)

        wp = self.pg.params.get("proprio0.Wp")
        wf = self.pg.params.get("proprio0.Wf")
        if wp is not None and wf is not None and tuple(wp.shape) == (p_cnt, dm) and tuple(wf.shape) == (p_cnt, dm):
            return wp, wf, mean_em_norm

        tok = self.pg.tokenizer

        def _sem_dir(words: Sequence[str]) -> np.ndarray:
            acc = np.zeros((dm,), dtype=np.float32)
            cnt = 0
            for w in words:
                for variant in (f" {w}", w):
                    ids = tok.encode(variant)
                    for tid_raw in ids:
                        v = em[int(tid_raw) % v_sz]
                        acc += v / max(1e-8, float(np.linalg.norm(v)))
                        cnt += 1
            if cnt == 0 or float(np.linalg.norm(acc)) < 1e-8:
                rng = np.random.default_rng(1729)
                acc = rng.standard_normal((dm,)).astype(np.float32)
            return (acc / max(1e-8, float(np.linalg.norm(acc)))).astype(np.float32)

        channel_lex = {
            "breath_rate": ("breath", "breathing", "lungs", "calm"),
            "spine_lean": ("lean", "forward", "posture", "spine"),
            "hip_shift": ("balance", "hips", "stance", "steady"),
            "head_pitch": ("nod", "chin", "look", "down"),
            "head_roll": ("tilt", "curious", "head", "wonder"),
            "head_yaw": ("turn", "look", "side", "glance"),
            "gaze_horiz": ("eyes", "gaze", "watch", "side"),
            "gaze_vert": ("eyes", "look", "up", "sky"),
            "left_elbow": ("left", "arm", "elbow", "hand"),
            "right_elbow": ("right", "arm", "elbow", "hand"),
            "left_palm_open": ("left", "palm", "fingers", "open"),
            "right_palm_open": ("right", "palm", "fingers", "open"),
            "mouth_open": ("voice", "speak", "mouth", "words"),
            "motor_pred_error": ("move", "moving", "muscle", "effort"),
            "thought_soliloquy": ("think", "quiet", "thought", "mind"),
            "speaking_active": ("speak", "talking", "aloud", "voice"),
        }
        wp_rows = np.zeros((p_cnt, dm), dtype=np.float32)
        for i, ck in enumerate(self._PROPRIO_CHANNEL_KEYS):
            wp_rows[i] = _sem_dir(channel_lex[ck])
        wp_rows -= np.mean(wp_rows, axis=0, keepdims=True)
        # Scale each channel row so max L2 norm of `s @ Wp` stays gently inside ~5.5% of token embedding norm (zero grammar disruption!)
        row_target_norm = 0.016 * mean_em_norm
        for i in range(p_cnt):
            wp_rows[i] *= row_target_norm / max(1e-8, float(np.linalg.norm(wp_rows[i])))
        wp_mat = np.ascontiguousarray(wp_rows, dtype=np.float32)
        # Initialize forward active-inference sensory predictor `Wf` (`tanh(Wf @ nf) -> s_hat`) from dual transpose
        wf_mat = np.ascontiguousarray((wp_rows / max(1e-8, row_target_norm)) * 0.35, dtype=np.float32)
        self.pg.params["proprio0.Wp"] = wp_mat
        self.pg.params["proprio0.Wf"] = wf_mat
        return wp_mat, wf_mat, mean_em_norm

    _VISION_RETINAL_GRID = 8
    _VISION_RETINAL_CHANNELS = 6
    _VISION_RETINAL_DIM = 8 * 8 * 6  # 384 continuous retinal channels: [R, G, B, Depth_norm, RelHeight_norm, PropSalience]

    def _ensure_vision_heads_unlocked(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Initialize or retrieve pure-SEL Layer-0 retinal projection `vision0.Wv` `[384, dm]` and active-inference forward predictor `vision0.Wf` `[384, dm]` (zero external VLM weights)."""
        dm = int(getattr(self.pg.spec, "DM", self.pg.params["embed0.Em"].shape[1]))
        v_sz = int(getattr(self.pg.spec, "V", self.pg.params["embed0.Em"].shape[0]))
        v_dim = int(self._VISION_RETINAL_DIM)
        _, _, mean_em_norm = self._ensure_proprio_heads_unlocked()

        wv = self.pg.params.get("vision0.Wv")
        wf = self.pg.params.get("vision0.Wf")
        if wv is not None and wf is not None and tuple(wv.shape) == (v_dim, dm) and tuple(wf.shape) == (v_dim, dm):
            return wv, wf, mean_em_norm

        em = np.asarray(self.pg.params["embed0.Em"], dtype=np.float32)
        tok = self.pg.tokenizer

        def _sem_dir(words: Sequence[str], seed_off: int) -> np.ndarray:
            acc = np.zeros((dm,), dtype=np.float32)
            cnt = 0
            for w in words:
                for variant in (f" {w}", w):
                    for tid_raw in tok.encode(variant):
                        vec = em[int(tid_raw) % v_sz]
                        acc += vec / max(1e-8, float(np.linalg.norm(vec)))
                        cnt += 1
            if cnt == 0 or float(np.linalg.norm(acc)) < 1e-8:
                acc = np.random.default_rng(4099 + seed_off).standard_normal((dm,)).astype(np.float32)
            return (acc / max(1e-8, float(np.linalg.norm(acc)))).astype(np.float32)

        ch_dirs = [
            _sem_dir(("red", "warm", "amber", "glow", "flame"), 0),
            _sem_dir(("green", "grass", "emerald", "leaf", "meadow"), 1),
            _sem_dir(("blue", "sky", "water", "sphere", "horizon"), 2),
            _sem_dir(("near", "close", "front", "reach", "distance"), 3),
            _sem_dir(("hill", "high", "slope", "ridge", "ground"), 4),
            _sem_dir(("see", "look", "object", "lantern", "table"), 5),
        ]
        x_dirs = [
            _sem_dir(("left", "west", "side"), 10),
            _sem_dir(("center", "ahead", "forward", "front"), 11),
            _sem_dir(("right", "east", "side"), 12),
        ]
        y_dirs = [
            _sem_dir(("up", "above", "sky", "top"), 20),
            _sem_dir(("horizon", "level", "eyes", "ahead"), 21),
            _sem_dir(("down", "ground", "floor", "feet"), 22),
        ]

        wv_rows = np.zeros((v_dim, dm), dtype=np.float32)
        g_n = self._VISION_RETINAL_GRID
        c_n = self._VISION_RETINAL_CHANNELS
        rng = np.random.default_rng(20261227)
        for gy in range(g_n):
            yb = 0 if gy < 3 else (1 if gy < 5 else 2)
            for gx in range(g_n):
                xb = 0 if gx < 3 else (1 if gx < 5 else 2)
                fovea_w = 1.25 - 0.12 * (abs(gx - 3.5) + abs(gy - 3.5))
                for ch in range(c_n):
                    idx = (gy * g_n + gx) * c_n + ch
                    ortho_j = rng.standard_normal((dm,)).astype(np.float32)
                    ortho_j /= max(1e-8, float(np.linalg.norm(ortho_j)))
                    comb = 0.58 * ch_dirs[ch] + 0.20 * x_dirs[xb] + 0.16 * y_dirs[yb] + 0.06 * ortho_j
                    comb /= max(1e-8, float(np.linalg.norm(comb)))
                    wv_rows[idx] = comb * float(max(0.55, fovea_w))

        wv_rows -= np.mean(wv_rows, axis=0, keepdims=True)
        row_target_norm = 0.0032 * mean_em_norm
        for i in range(v_dim):
            wv_rows[i] *= row_target_norm / max(1e-8, float(np.linalg.norm(wv_rows[i])))

        wv_mat = np.ascontiguousarray(wv_rows, dtype=np.float32)
        wf_mat = np.ascontiguousarray((wv_rows / max(1e-8, row_target_norm)) * 0.28, dtype=np.float32)
        self.pg.params["vision0.Wv"] = wv_mat
        self.pg.params["vision0.Wf"] = wf_mat
        return wv_mat, wf_mat, mean_em_norm

    def _current_visual_layer0_vec_unlocked(self, dm: int) -> Optional[np.ndarray]:
        rv = getattr(self, "_live_retinal_vec", None)
        if rv is None:
            return None
        ts = float(getattr(self, "_live_retinal_ts", 0.0))
        if time.time() - ts > 180.0:
            return None
        wv, _, mean_em_norm = self._ensure_vision_heads_unlocked()
        if wv.shape[1] != dm or rv.shape[0] != wv.shape[0]:
            return None
        centered = (rv - np.float32(0.35)).astype(np.float32)
        raw_v = (centered @ wv).astype(np.float32)
        max_n = 0.060 * mean_em_norm
        cur_n = float(np.linalg.norm(raw_v))
        if cur_n > max_n and cur_n > 1e-8:
            raw_v *= np.float32(max_n / cur_n)
        return raw_v

    def _current_somatic_layer0_vec_unlocked(self, dm: int) -> Optional[np.ndarray]:
        p_vec: Optional[np.ndarray] = None
        sp = getattr(self, "_live_spindle_vec", None)
        if sp is not None and (time.time() - float(getattr(self, "_live_spindle_ts", 0.0)) <= 30.0):
            wp, _, mean_em_norm = self._ensure_proprio_heads_unlocked()
            if wp.shape[1] == dm and sp.shape[0] == wp.shape[0]:
                p_vec = (sp @ wp).astype(np.float32)
                max_p = 0.058 * mean_em_norm
                pn = float(np.linalg.norm(p_vec))
                if pn > max_p and pn > 1e-8:
                    p_vec *= np.float32(max_p / pn)
        v_vec = self._current_visual_layer0_vec_unlocked(dm)
        if p_vec is None and v_vec is None:
            return None
        comb = (p_vec if p_vec is not None else np.zeros((dm,), dtype=np.float32)) + (
            v_vec if v_vec is not None else np.zeros((dm,), dtype=np.float32)
        )
        _, _, mean_em_norm_all = self._ensure_proprio_heads_unlocked()
        max_comb = 0.085 * mean_em_norm_all
        cn = float(np.linalg.norm(comb))
        if cn > max_comb and cn > 1e-8:
            comb *= np.float32(max_comb / cn)
        return comb.astype(np.float32)

    def _vision_snapshot_unlocked(self) -> Dict[str, Any]:
        dm = int(getattr(self.pg.spec, "DM", self.pg.params["embed0.Em"].shape[1]))
        wv, _, mean_em_norm = self._ensure_vision_heads_unlocked()
        vv = self._current_visual_layer0_vec_unlocked(dm)
        v_norm = float(np.linalg.norm(vv)) if vv is not None else 0.0
        vis_objs: List[Dict[str, Any]] = []
        ag_pose: Dict[str, Any] = {}
        if getattr(self, "_world", None) is not None:
            try:
                vis_objs = self._world.visible_entities(observer="lily")[:5]
                ag = self._world.agents["lily"]
                ag_pose = {
                    "x": round(ag.x, 3),
                    "y": round(ag.y, 3),
                    "z": round(ag.z, 3),
                    "yaw_deg": round(ag.yaw_deg, 1),
                    "holding": ag.holding,
                    "steps": ag.steps,
                    "last_action": ag.last_action,
                }
            except Exception:
                pass
        return {
            "active": vv is not None,
            "patch_grid": [8, 8, 6],
            "channels": int(self._VISION_RETINAL_DIM),
            "d_model": dm,
            "wv_shape": list(wv.shape),
            "visual_vec_norm": round(v_norm, 5),
            "rel_emb_pct": round(100.0 * v_norm / max(1e-8, mean_em_norm), 2),
            "free_energy_mse": round(float(getattr(self, "_vision_fe_mse", 0.0)), 5),
            "updates": int(getattr(self, "_vision_updates", 0)),
            "source": str(getattr(self, "_live_retinal_source", "heightmap_room")),
            "lily_pose": ag_pose,
            "visible": vis_objs,
        }

    def _update_vision_active_inference_unlocked(
        self,
        retinal_flat: np.ndarray,
        source: str = "heightmap_room",
        lr_f: float = 0.038,
        lr_v: float = 0.0018,
    ) -> Dict[str, Any]:
        dm = int(getattr(self.pg.spec, "DM", self.pg.params["embed0.Em"].shape[1]))
        wv, wf, mean_em_norm = self._ensure_vision_heads_unlocked()
        arr = np.clip(np.asarray(retinal_flat, dtype=np.float32).reshape(-1), -1.0, 1.0)
        if arr.shape[0] != wv.shape[0]:
            return self._vision_snapshot_unlocked()
        self._live_retinal_vec = arr
        self._live_retinal_ts = time.time()
        self._live_retinal_source = source

        nf_src = self._last_nf
        if nf_src is not None and nf_src.shape[0] == dm:
            nf_n = (nf_src / max(1e-6, float(np.linalg.norm(nf_src)))).astype(np.float32)
            v_hat = np.tanh(wf @ nf_n).astype(np.float32)
            err = (arr - v_hat).astype(np.float32)
            self._vision_fe_mse = float(np.mean(err * err))
            grad_f = (err * (1.0 - v_hat * v_hat) * float(lr_f)).astype(np.float32)
            wf += grad_f[:, None] * nf_n[None, :]
            np.clip(wf, -2.5, 2.5, out=wf)
            wv += (err * float(lr_v) * (0.0032 * mean_em_norm))[:, None] * nf_n[None, :]
            row_cap = 0.0052 * mean_em_norm
            row_norms = np.linalg.norm(wv, axis=1, keepdims=True)
            wv *= np.minimum(1.0, row_cap / np.maximum(1e-8, row_norms)).astype(np.float32)
            self._vision_updates = int(getattr(self, "_vision_updates", 0)) + 1
            self._static_tensor_stats.pop("vision0.Wv", None)
            self._static_tensor_stats.pop("vision0.Wf", None)

        sv = self._current_somatic_layer0_vec_unlocked(dm)
        decs = getattr(self, "_shared_kv_decoders", None)
        if isinstance(decs, dict):
            for slot_list in decs.values():
                if isinstance(slot_list, list):
                    for sl in slot_list:
                        sl.set_somatic_bias(sv)
        snap = self._vision_snapshot_unlocked()
        if self._last_mech:
            self._last_mech["vision_readout"] = snap
        return snap

    def get_world_state(self, observer: str = "lily") -> Dict[str, Any]:
        with self._lock:
            if getattr(self, "_world", None) is None:
                return {"ok": False, "error": "HeightMapWorld unavailable"}
            snap = self._world.snapshot(observer=observer, include_jpeg=True)
            rv = np.asarray(snap["retinal_vector"], dtype=np.float32)
            v_readout = self._update_vision_active_inference_unlocked(rv, source="heightmap_room", lr_f=0.015, lr_v=0.0006)
            snap["vision_readout"] = v_readout
            return snap

    def step_world_and_vision(
        self,
        agent: str = "lily",
        action: str = "look",
        step_dist: float = 0.82,
    ) -> Dict[str, Any]:
        with self._lock:
            if getattr(self, "_world", None) is None:
                return {"ok": False, "error": "HeightMapWorld unavailable"}
            snap = self._world.step_agent(agent=agent, action=action, step_dist=float(np.clip(step_dist, 0.15, 2.5)))
            rv = np.asarray(snap["retinal_vector"], dtype=np.float32)
            v_readout = self._update_vision_active_inference_unlocked(rv, source=f"heightmap:{action}")
            snap["vision_readout"] = v_readout
            return snap

    def ingest_dropped_eye_image(self, image_data_url: str) -> Dict[str, Any]:
        """Project a user-dropped `◉ eye` image through the exact same `[8, 8, 6]` pure-SEL `vision0.Wv` retinal pathway."""
        import base64 as _b64
        import io as _io
        from PIL import Image as _PILImage

        m = re.match(r"^data:image/[a-zA-Z0-9.+-]+;base64,([A-Za-z0-9+/=]+)$", (image_data_url or "").strip())
        if not m:
            return {"ok": False, "error": "Invalid data URL"}
        raw_bytes = _b64.b64decode(m.group(1))
        im = _PILImage.open(_io.BytesIO(raw_bytes)).convert("RGB").resize((96, 96))
        rgb = np.asarray(im, dtype=np.float32) / 255.0
        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        gx = np.zeros_like(lum)
        gy = np.zeros_like(lum)
        gx[:, 1:-1] = lum[:, 2:] - lum[:, :-2]
        gy[1:-1, :] = lum[2:, :] - lum[:-2, :]
        edge_sal = np.clip(np.hypot(gx, gy) * 2.4, 0.0, 1.0)
        relief_h = np.tanh((lum - float(np.mean(lum))) * 2.2)
        depth_est = np.clip(0.55 * lum + 0.45 * edge_sal, 0.0, 1.0)
        blk = 12
        rgb_b = rgb.reshape(8, blk, 8, blk, 3).mean(axis=(1, 3))
        dep_b = depth_est.reshape(8, blk, 8, blk).mean(axis=(1, 3))
        hgt_b = relief_h.reshape(8, blk, 8, blk).mean(axis=(1, 3))
        sal_b = edge_sal.reshape(8, blk, 8, blk).max(axis=(1, 3))
        patches = np.concatenate([rgb_b, dep_b[..., None], hgt_b[..., None], sal_b[..., None]], axis=-1).astype(np.float32)
        with self._lock:
            v_readout = self._update_vision_active_inference_unlocked(patches.reshape(-1), source="dropped_eye_image")
            return {"ok": True, "vision_readout": v_readout}

    def _proprio_snapshot_unlocked(self) -> Dict[str, Any]:
        dm = int(getattr(self.pg.spec, "DM", self.pg.params["embed0.Em"].shape[1]))
        wp, _, mean_em_norm = self._ensure_proprio_heads_unlocked()
        sv = self._current_somatic_layer0_vec_unlocked(dm)
        s_norm = float(np.linalg.norm(sv)) if sv is not None else 0.0
        return {
            "active": sv is not None,
            "channels": len(self._PROPRIO_CHANNEL_KEYS),
            "d_model": dm,
            "wp_shape": list(wp.shape),
            "somatic_vec_norm": round(s_norm, 5),
            "rel_emb_pct": round(100.0 * s_norm / max(1e-8, mean_em_norm), 2),
            "free_energy_mse": round(float(getattr(self, "_proprio_fe_mse", 0.0)), 5),
            "updates": int(getattr(self, "_proprio_updates", 0)),
            "posture": str(getattr(self, "_live_spindle_posture", "idle")),
        }

    def step_proprioception_pathway(
        self,
        spindle_vector: Sequence[float],
        posture: str = "",
        lr_f: float = 0.045,
        lr_p: float = 0.0025,
    ) -> Dict[str, Any]:
        """Closed-loop active-inference update on `proprio0.Wf` & `proprio0.Wp` from live 16-DOF VRM muscle-spindle telemetry."""
        p_cnt = len(self._PROPRIO_CHANNEL_KEYS)
        arr = np.zeros((p_cnt,), dtype=np.float32)
        for i, val in enumerate(list(spindle_vector or [])[:p_cnt]):
            try:
                arr[i] = float(np.clip(float(val), -1.0, 1.0))
            except Exception:
                arr[i] = 0.0
        with self._lock:
            dm = int(getattr(self.pg.spec, "DM", self.pg.params["embed0.Em"].shape[1]))
            wp, wf, mean_em_norm = self._ensure_proprio_heads_unlocked()
            self._live_spindle_vec = arr
            self._live_spindle_ts = time.time()
            if posture:
                self._live_spindle_posture = str(posture)[:48]

            nf_src = self._last_nf
            if nf_src is not None and nf_src.shape[0] == dm:
                nf_n = (nf_src / max(1e-6, float(np.linalg.norm(nf_src)))).astype(np.float32)
                # Forward sensory prediction from deep cortical hidden state -> predicted 16-channel muscle spindles
                pre_act = wf @ nf_n
                s_hat = np.tanh(pre_act).astype(np.float32)
                err = (arr - s_hat).astype(np.float32)
                fe_mse = float(np.mean(err * err))
                self._proprio_fe_mse = fe_mse
                # 1. Update forward sensory model `Wf` to minimize active-inference sensory surprise `||s - tanh(Wf @ nf)||^2`
                grad_f = (err * (1.0 - s_hat * s_hat) * float(lr_f)).astype(np.float32)
                wf += grad_f[:, None] * nf_n[None, :]
                np.clip(wf, -2.5, 2.5, out=wf)
                # 2. Update Layer-0 afferent projection `Wp` via bounded predictive-coding alignment (`err x nf`)
                wp += (err * float(lr_p) * (0.016 * mean_em_norm))[:, None] * nf_n[None, :]
                row_cap = 0.024 * mean_em_norm
                row_norms = np.linalg.norm(wp, axis=1, keepdims=True)
                scale_mask = np.minimum(1.0, row_cap / np.maximum(1e-8, row_norms)).astype(np.float32)
                wp *= scale_mask
                self._proprio_updates = int(getattr(self, "_proprio_updates", 0)) + 1
                self._static_tensor_stats.pop("proprio0.Wp", None)
                self._static_tensor_stats.pop("proprio0.Wf", None)

            # Propagate live continuous Layer-0 somatic vector into active KV-cache decoder slots immediately!
            sv = self._current_somatic_layer0_vec_unlocked(dm)
            decs = getattr(self, "_shared_kv_decoders", None)
            if isinstance(decs, dict):
                for slot_list in decs.values():
                    if isinstance(slot_list, list):
                        for sl in slot_list:
                            sl.set_somatic_bias(sv)

            snap = self._proprio_snapshot_unlocked()
            if self._last_mech:
                self._last_mech["proprio_readout"] = snap
            return {"ok": True, "proprio_readout": snap}

    def hot_swap_checkpoint(self, npz_path_str: str) -> Dict[str, Any]:
        """Zero-downtime off-lock checkpoint staging + <2 ms atomic pointer swap!

        Reads and decompresses all `.npy` arrays from disk OUTSIDE `self._lock` so live
        `/v1/chat/completions`, `/v1/weights/slice`, and `/health` requests continue with
        0 ms downtime while loading even multi-GB checkpoints, then swaps pointers atomically.
        """
        cand = Path(npz_path_str).expanduser().resolve()
        if not cand.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {cand}")
        t0 = time.perf_counter()
        # 1. Stage all tensors in RAM completely OUTSIDE `self._lock`!
        staged: Dict[str, np.ndarray] = {}
        import zipfile
        with zipfile.ZipFile(cand, "r") as zf:
            for member in zf.namelist():
                if not member.endswith(".npy"):
                    continue
                raw_k = member[:-4]
                k_clean = raw_k[3:] if raw_k.startswith("p::") else raw_k
                if "." not in k_clean or k_clean.startswith(("m::", "v::", "opt")):
                    continue
                with zf.open(member, "r") as fh:
                    staged[k_clean] = np.ascontiguousarray(np.load(fh, allow_pickle=False), dtype=np.float32)
        if "embed0.Em" not in staged or "attn0.Wq" not in staged:
            raise ValueError(f"Invalid Selection Calculus checkpoint (missing embed0.Em/attn0.Wq): {cand}")
        from emergent_inference.menagerie import SelBpeSpec
        nl = sum(1 for k in staged if k.startswith("attn") and k.endswith(".Wq"))
        v_sz, dm = staged["embed0.Em"].shape
        seq_l = staged["posenc0.P"].shape[0]
        nh, dk, _ = staged["attn0.Wq"].shape
        dh = staged["ffn0.W1"].shape[0]
        new_spec = SelBpeSpec(
            name="biggest_lily_943m" if nl >= 24 and dm >= 1792 else ("hypercloned_lily_382m" if dm == 1536 and nl == 13 else ("a2_80m_bpe" if dm == 768 and nl == 11 else "bigger_lily_202m")),
            L=int(seq_l),
            DM=int(dm),
            NH=int(nh),
            DK=int(dk),
            DH=int(dh),
            NL=int(nl),
            V=int(v_sz),
            batch=2,
        )
        new_w2_key = f"ffn{nl - 1}.W2"
        new_anchor_w2 = np.array(staged[new_w2_key], dtype=np.float32, copy=True)
        new_anchor_wo = np.array(staged["out0.Wo"], dtype=np.float32, copy=True)
        stage_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        # 2. Acquire lock ONLY for the <2 ms atomic pointer swap!
        t_lock = time.perf_counter()
        with self._lock:
            # Preserve learned sensorimotor / proprioceptive / retinal heads (`proprio0.*`, `vision0.*`, `motor0.Wm`) across same-DM hot swaps!
            for keep_k in ("proprio0.Wp", "proprio0.Wf", "vision0.Wv", "vision0.Wf", "motor0.Wm"):
                old_t = self.pg.params.get(keep_k)
                if old_t is not None and old_t.ndim == 2 and old_t.shape[1] == int(dm) and keep_k not in staged:
                    if keep_k != "motor0.Wm" or old_t.shape[0] == len(self._MOTOR_GESTURE_KEYS):
                        staged[keep_k] = np.array(old_t, dtype=np.float32, copy=True)
            self._override_npz = cand
            self._active_ckpt_path = cand
            self._override_mtime = cand.stat().st_mtime
            self._loaded_hub_round = 0
            self.pg.params = staged
            self.pg.critic_params = staged
            self.pg.spec = new_spec
            self.pg.mac_npz = cand
            self.pg.mac_mtime = self._override_mtime
            self._nl = int(nl)
            self._w2_key = new_w2_key
            self._anchor_w2 = new_anchor_w2
            self._anchor_wo = new_anchor_wo
            self._update_count = 0
            self._running_path_energy = 0.0
            self._running_path_length = 0.0
            self._cached_base_sq_norm_excl_plastic = None
            self._cached_anchor_total_norm = None
            self._last_step_dw = np.zeros((24, 32), dtype=np.float32)
            self._static_tensor_stats = {}
            self._edit_anchors = {}
            self._shared_kv_decoders = {}
            self._init_fixed_activation_buffers_unlocked()
            self._calibrated_context_L = self._calibrate_positional_horizon_unlocked()
            self._capture_probe_unlocked('"You are Lily, you like to play." said James.\n"')
        lock_ms = round((time.perf_counter() - t_lock) * 1000.0, 1)
        gc.collect()
        info = self.health()
        info["hot_swapped"] = True
        info["off_lock_stage_ms"] = stage_ms
        info["atomic_swap_lock_ms"] = lock_ms
        return info

    def set_impact_tracking(self, enabled: Optional[bool] = None, reset_counters: bool = False) -> Dict[str, Any]:
        """Enable or disable live running ΔW norm, total weight norm, and spectral/path energy tracking."""
        with self._lock:
            if enabled is not None:
                self._impact_tracking_enabled = bool(enabled)
            if reset_counters:
                self._running_path_energy = 0.0
                self._running_path_length = 0.0
            if self._last_mech:
                prev_act = self._last_mech.get("activation_matrix", [])
                prev_attn = self._last_mech.get("attention_head_matrix", [])
                prev_relu = self._last_mech.get("relu_active_pct", [])
                prev_seq = int(self._last_mech.get("seq_tokens", 16))
                nf = self._last_nf
                if nf is not None:
                    logits = np.asarray(self.pg.params["out0.Wo"], dtype=np.float32) @ nf
                    self._rebuild_mech_snapshot_unlocked(prev_act, prev_attn, prev_relu, logits, prev_seq)
                else:
                    self._capture_probe_unlocked('"You are Lily, you like to play." said James.\n"')
            else:
                self._capture_probe_unlocked('"You are Lily, you like to play." said James.\n"')
            return dict(self._last_mech)

    def get_mech_interp(self) -> Dict[str, Any]:
        if not self._last_mech:
            with self._lock:
                if not self._last_mech:
                    self._capture_probe_unlocked('"You are Lily, you like to play." said James.\n"')
        return dict(self._last_mech)

    @staticmethod
    def _classify_tensor_name(name: str, nl: int) -> Tuple[int, str, int]:
        """Return `(sort_rank, group, layer_index)` in exact causal forward-pass order."""
        if name == "embed0.Em":
            return (0, "embed", -1)
        if name == "posenc0.P":
            return (1, "posenc", -1)
        if name in ("proprio0.Wp", "proprio0.Wf"):
            return (2, "proprio", 0)
        if name in ("vision0.Wv", "vision0.Wf"):
            return (3, "vision", 0)
        if name == "act0.embed":
            return (4, "act_embed", -1)
        if name == "motor0.Wm":
            return (10 + nl * 15, "motor", nl)
        m_attn = re.match(r"^attn(\d+)\.(Wq|Wk|Wv|Wo)$", name)
        if m_attn:
            b = int(m_attn.group(1))
            sub = m_attn.group(2)
            sub_ord = {"Wq": 0, "Wk": 1, "Wv": 2, "Wo": 3}[sub]
            return (10 + b * 15 + sub_ord, sub, b)
        m_act = re.match(r"^act(\d+)\.(attn|ffn|resid)$", name)
        if m_act:
            b = int(m_act.group(1))
            sub = m_act.group(2)
            sub_ord = {"attn": 4, "ffn": 7, "resid": 10}[sub]
            return (10 + b * 15 + sub_ord, f"act_{sub}", b)
        m_ffn = re.match(r"^ffn(\d+)\.(W1|b1|W2|b2)$", name)
        if m_ffn:
            b = int(m_ffn.group(1))
            sub = m_ffn.group(2)
            sub_ord = {"W1": 5, "b1": 6, "W2": 8, "b2": 9}[sub]
            return (10 + b * 15 + sub_ord, sub, b)
        if name == "out0.Wo":
            return (10 + nl * 15 + 1, "out", nl)
        if name == "act.logits":
            return (10 + nl * 15 + 2, "act_logits", nl)
        return (9999, "other", -1)

    @staticmethod
    def _fast_tensor_summary(arr: np.ndarray) -> Dict[str, float]:
        flat = np.asarray(arr, dtype=np.float32).ravel()
        n = int(flat.size)
        if n == 0:
            return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "l2_norm": 0.0}
        # Stride-sample huge static tensors (>1M) for sub-millisecond catalog response while keeping exact L2 scaling
        step = max(1, n // 262144)
        sample = flat[::step] if step > 1 else flat
        f_min = float(np.min(sample))
        f_max = float(np.max(sample))
        f_mean = float(np.mean(sample, dtype=np.float64))
        f_std = float(np.std(sample, dtype=np.float64))
        l2_est = float(np.linalg.norm(sample.astype(np.float64)) * (step ** 0.5))
        return {
            "min": round(f_min, 6),
            "max": round(f_max, 6),
            "mean": round(f_mean, 6),
            "std": round(f_std, 6),
            "l2_norm": round(l2_est, 4),
        }

    def get_weights_catalog(self) -> Dict[str, Any]:
        """Enumerate all parameter tensors in the active model for the CT-Scanner viewer (lock-free after boot!)."""
        if not getattr(self, "_live_act_tensors", None):
            with self._lock:
                self._refresh_anchors_if_reloaded_unlocked()
                if not getattr(self, "_live_act_tensors", None):
                    self._capture_probe_unlocked('"You are Lily, you like to play." said James.\n"')
        if True:
            params = dict(self.pg.params)
            live_acts = dict(getattr(self, "_live_act_tensors", None) or {})
            combined: Dict[str, np.ndarray] = {**params, **live_acts}
            nl = int(self.pg.spec.NL)
            cache = getattr(self, "_static_tensor_stats", None)
            if cache is None:
                cache = {}
                self._static_tensor_stats = cache

            ordered_keys = sorted(
                combined.keys(),
                key=lambda k: (self._classify_tensor_name(k, nl)[0], k),
            )
            edit_anchors = getattr(self, "_edit_anchors", None) or {}
            plastic_set = {"out0.Wo", self._w2_key, *edit_anchors.keys()}
            tensors_out: List[Dict[str, Any]] = []
            for k in ordered_keys:
                arr = np.asarray(combined[k], dtype=np.float32)
                _, grp, layer_idx = self._classify_tensor_name(k, nl)
                is_act = k in live_acts
                is_plastic = k in plastic_set
                is_edited = k in edit_anchors
                if is_act or is_plastic or k not in cache:
                    stats = self._fast_tensor_summary(arr)
                    if not (is_act or is_plastic):
                        cache[k] = stats
                else:
                    stats = cache[k]

                delta_norm = 0.0
                if k == "out0.Wo":
                    delta_norm = round(float(np.linalg.norm(arr - self._anchor_wo)), 6)
                elif k == self._w2_key:
                    delta_norm = round(float(np.linalg.norm(arr - self._anchor_w2)), 6)
                elif k in edit_anchors:
                    delta_norm = round(float(np.linalg.norm(arr - edit_anchors[k])), 6)

                is_3d = arr.ndim == 3
                tensors_out.append(
                    {
                        "name": k,
                        "shape": [int(x) for x in arr.shape],
                        "numel": int(arr.size),
                        "layer": layer_idx,
                        "group": grp,
                        "is_activation": is_act,
                        "is_3d_heads": is_3d,
                        "n_heads": int(arr.shape[0]) if is_3d else 0,
                        "has_delta": is_plastic,
                        "is_edited": is_edited or (delta_norm > 1e-7 and not is_act),
                        "delta_norm": delta_norm,
                        **stats,
                    }
                )

            em_shape = params["embed0.Em"].shape if "embed0.Em" in params else (0, 0)
            pos_shape = params["posenc0.P"].shape if "posenc0.P" in params else (0, 0)
            wq_shape = params["attn0.Wq"].shape if "attn0.Wq" in params else (0, 0, 0)
            w1_shape = params["ffn0.W1"].shape if "ffn0.W1" in params else (0, 0)
            is_biggest = self.pg.active_param_count() >= 500_000_000
            return {
                "ok": True,
                "model": self._canonical_model_id_unlocked(),
                "persona": "Biggest-Lily" if is_biggest else self.pg.persona_title(),
                "total_parameters": int(self.pg.active_param_count()),
                "total_tensors": len(tensors_out),
                "parameter_tensors": len(params),
                "activation_tensors": len(live_acts),
                "layers": nl,
                "d_model": int(em_shape[1]),
                "vocab_size": int(em_shape[0]),
                "context_length": int(pos_shape[0]),
                "n_heads": int(wq_shape[0]),
                "d_head": int(wq_shape[1]),
                "d_ffn": int(w1_shape[0]),
                "update_count": int(self._update_count),
                "plastic_tensors": [self._w2_key, "out0.Wo"],
                "tensors": tensors_out,
            }

    def _extract_2d_layer_matrix_unlocked(
        self,
        name: str,
        *,
        head: int = -1,
        mode: str = "w",
    ) -> Tuple[np.ndarray, List[int], int]:
        """Extract canonical 2D `[rows, cols]` matrix for a parameter or live activation tensor `name`."""
        params = self.pg.params
        live_acts = getattr(self, "_live_act_tensors", None) or {}
        is_act = name in live_acts
        src_dict = live_acts if is_act else params
        raw = np.asarray(src_dict[name], dtype=np.float32)
        orig_shape = [int(x) for x in raw.shape]
        edit_anchors = getattr(self, "_edit_anchors", None) or {}
        if mode == "dw" and is_act:
            prev_acts = getattr(self, "_prev_live_act_tensors", None) or {}
            prev_raw = prev_acts.get(name)
            if prev_raw is not None:
                # Pad/align shapes if active token length `vt` changed between turns!
                if prev_raw.shape == raw.shape:
                    arr = raw - prev_raw
                elif raw.ndim == 3 and prev_raw.ndim == 3 and prev_raw.shape[0] == raw.shape[0]:
                    arr = np.array(raw, dtype=np.float32, copy=True)
                    mt = min(raw.shape[1], prev_raw.shape[1])
                    arr[:, :mt, :mt] -= prev_raw[:, :mt, :mt]
                elif raw.ndim == 2 and prev_raw.ndim == 2 and prev_raw.shape[1] == raw.shape[1]:
                    arr = np.array(raw, dtype=np.float32, copy=True)
                    mt = min(raw.shape[0], prev_raw.shape[0])
                    arr[:mt, :] -= prev_raw[:mt, :]
                else:
                    arr = raw
            else:
                arr = np.zeros_like(raw, dtype=np.float32)
        elif mode == "dw" and not is_act:
            if name == "out0.Wo":
                arr = raw - self._anchor_wo
            elif name == self._w2_key:
                arr = raw - self._anchor_w2
            elif name in edit_anchors:
                arr = raw - edit_anchors[name]
            else:
                arr = np.zeros_like(raw, dtype=np.float32)
        else:
            arr = raw

        selected_head = -1
        if arr.ndim == 3:
            nh = int(arr.shape[0])
            if 0 <= head < nh:
                mat = arr[head]
                selected_head = int(head)
            else:
                if is_act and name.endswith(".attn") and nh == 32 and arr.shape[1] == arr.shape[2]:
                    # Tile 32 causal attention heads into a crisp [4 rows x 8 cols] 2D radiology head mosaic!
                    vt_m = int(arr.shape[1])
                    mat = arr.reshape(4, 8, vt_m, vt_m).transpose(0, 2, 1, 3).reshape(4 * vt_m, 8 * vt_m)
                elif not is_act and arr.shape[1] > arr.shape[2]:
                    mat = arr.transpose(1, 0, 2).reshape(arr.shape[1], arr.shape[0] * arr.shape[2])
                else:
                    mat = arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2])
        elif arr.ndim == 2:
            mat = arr
        elif arr.ndim == 1:
            mat = arr.reshape(1, arr.shape[0])
        else:
            mat = arr.reshape(arr.shape[0], -1)
        return mat, orig_shape, selected_head

    def get_weight_slice_bytes(
        self,
        name: str,
        *,
        head: int = -1,
        stride: int = 1,
        mode: str = "w",
        plane: str = "axial",
        coord: int = -1,
    ) -> Tuple[bytes, Dict[str, Any]]:
        """Extract an Axial (`XY`), Coronal (`ZY`), or Sagittal (`ZX`) Multiplanar Reformat float32 slice (lock-free!)."""
        if not getattr(self, "_live_act_tensors", None):
            with self._lock:
                if not getattr(self, "_live_act_tensors", None):
                    self._capture_probe_unlocked('"You are Lily, you like to play." said James.\n"')
        if True:
            params = self.pg.params
            live_acts = getattr(self, "_live_act_tensors", None) or {}
            if name not in params and name not in live_acts:
                raise KeyError(f"Unknown tensor: {name}")
            is_act = name in live_acts
            nl = int(self.pg.spec.NL)
            _, grp, layer_idx = self._classify_tensor_name(name, nl)
            base_mat, orig_shape, selected_head = self._extract_2d_layer_matrix_unlocked(
                name, head=head, mode=mode
            )
            axial_rows, axial_cols = int(base_mat.shape[0]), int(base_mat.shape[1])
            plane_norm = (plane or "axial").strip().lower()
            if plane_norm not in ("axial", "coronal", "sagittal"):
                plane_norm = "axial"

            stackable_groups = {
                "Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2",
                "act_attn", "act_ffn", "act_resid",
            }
            used_coord = -1
            z_depth = 1

            if plane_norm == "axial":
                mat = base_mat
                used_coord = max(0, layer_idx)
                z_depth = nl if grp in stackable_groups else (int(orig_shape[0]) if len(orig_shape) == 3 else 1)
            elif grp in stackable_groups and nl > 1:
                if grp.startswith("act_"):
                    prefix = "act"
                    suf = grp[4:]
                elif grp in ("Wq", "Wk", "Wv", "Wo"):
                    prefix = "attn"
                    suf = grp
                else:
                    prefix = "ffn"
                    suf = grp
                z_depth = nl
                if plane_norm == "coronal":
                    # Coronal (ZY): fixed input column X = coord, stacked across all Z = 0..NL-1 -> `[NL, axial_rows]`
                    col_x = (axial_cols // 2) if coord < 0 else max(0, min(axial_cols - 1, int(coord)))
                    used_coord = col_x
                    rows_z = []
                    for b in range(nl):
                        m_b, _, _ = self._extract_2d_layer_matrix_unlocked(
                            f"{prefix}{b}.{suf}", head=head, mode=mode
                        )
                        rows_z.append(m_b[:, col_x])
                    mat = np.stack(rows_z, axis=0)
                else:
                    # Sagittal (ZX): fixed output row Y = coord, stacked across all Z = 0..NL-1 -> `[NL, axial_cols]`
                    row_y = (axial_rows // 2) if coord < 0 else max(0, min(axial_rows - 1, int(coord)))
                    used_coord = row_y
                    rows_z = []
                    for b in range(nl):
                        m_b, _, _ = self._extract_2d_layer_matrix_unlocked(
                            f"{prefix}{b}.{suf}", head=head, mode=mode
                        )
                        rows_z.append(m_b[row_y, :])
                    mat = np.stack(rows_z, axis=0)
            else:
                # Non-layered 2D tensor (`embed0.Em [4096, 1792]`, `posenc0.P [2048, 1792]`, `out0.Wo [4096, 1792]`):
                # partition rows into 32 pseudo-axial slabs `[32, R//32, C]` so Coronal/Sagittal MPR still works!
                n_slabs = 32 if axial_rows >= 64 and (axial_rows % 32 == 0) else 16
                slab_h = max(1, axial_rows // n_slabs)
                vol = base_mat[: n_slabs * slab_h, :].reshape(n_slabs, slab_h, axial_cols)
                z_depth = n_slabs
                if plane_norm == "coronal":
                    col_x = (axial_cols // 2) if coord < 0 else max(0, min(axial_cols - 1, int(coord)))
                    used_coord = col_x
                    mat = vol[:, :, col_x]
                else:
                    row_y = (slab_h // 2) if coord < 0 else max(0, min(slab_h - 1, int(coord)))
                    used_coord = row_y
                    mat = vol[:, row_y, :]

            full_rows, full_cols = int(mat.shape[0]), int(mat.shape[1])
            st = max(1, min(16, int(stride)))
            # Enforce strict MAX_SLICE_VOXELS (8.0 MiB) fixed buffer ceiling so neither Python nor Chrome leaks/bloats
            total_px = full_rows * full_cols
            if total_px > MAX_SLICE_VOXELS:
                if plane_norm in ("coronal", "sagittal") or full_rows == 1:
                    min_st = int(np.ceil(total_px / float(MAX_SLICE_VOXELS)))
                else:
                    min_st = int(np.ceil((total_px / float(MAX_SLICE_VOXELS)) ** 0.5))
                st = max(st, min_st)

            if st > 1:
                if plane_norm in ("coronal", "sagittal"):
                    mat_view = mat[:, ::st]
                else:
                    mat_view = mat[:, ::st] if full_rows == 1 else mat[::st, ::st]
            else:
                mat_view = mat

            n_vox = int(mat_view.size)
            tls = getattr(self, "_slice_tls", None)
            if tls is None:
                tls = threading.local()
                self._slice_tls = tls
            fixed_buf = getattr(tls, "fixed_buf", None)
            if fixed_buf is None or fixed_buf.size < MAX_SLICE_VOXELS:
                fixed_buf = np.empty((MAX_SLICE_VOXELS,), dtype="<f4")
                tls.fixed_buf = fixed_buf
            flat = fixed_buf[:n_vox]
            np.copyto(flat, mat_view.reshape(-1), casting="unsafe")
            v_rows, v_cols = int(mat_view.shape[0]), int(mat_view.shape[1])

            if n_vox > 0:
                f_min = float(np.min(flat))
                f_max = float(np.max(flat))
                f_mean = float(np.mean(flat, dtype=np.float64))
                f_std = float(np.std(flat, dtype=np.float64))
                l2 = float(np.linalg.norm(flat.astype(np.float64)))
                sub = flat[:: max(1, n_vox // 131072)]
                p01, p99 = [float(x) for x in np.percentile(sub, [1.0, 99.0])]
            else:
                f_min = f_max = f_mean = f_std = l2 = p01 = p99 = 0.0

            meta = {
                "name": name,
                "group": grp,
                "is_activation": is_act,
                "layer": layer_idx,
                "plane": plane_norm,
                "coord": int(used_coord),
                "z_depth": int(z_depth),
                "axial_shape": [axial_rows, axial_cols],
                "mode": "dw" if mode == "dw" else "w",
                "orig_shape": orig_shape,
                "full_2d_shape": [full_rows, full_cols],
                "rows": v_rows,
                "cols": v_cols,
                "stride": st,
                "max_buffer_voxels": MAX_SLICE_VOXELS,
                "head": selected_head,
                "numel_returned": n_vox,
                "numel_full_2d": int(full_rows * full_cols),
                "min": f_min,
                "max": f_max,
                "mean": f_mean,
                "std": f_std,
                "l2_norm": l2,
                "p01": p01,
                "p99": p99,
                "update_count": int(self._update_count),
            }
            return memoryview(flat).tobytes(), meta

    def get_fast_readout_snapshot(self, probe_hint: str = "") -> Dict[str, Any]:
        """Return live 4,096-token BPE readout log-probabilities (`out0.Wo @ nf`) + ΔW delta in <3ms for 2,000+ games/sec Zip!"""
        with self._lock:
            self._refresh_anchors_if_reloaded_unlocked()
            now_p = time.time()
            if self._last_nf is None or (probe_hint and now_p - float(getattr(self, "_last_probe_ts", 0.0)) >= 0.45):
                self._capture_probe_unlocked(probe_hint or '"You are Lily, you like to play." said James.\n"')
                self._last_probe_ts = now_p
            nf = self._last_nf
            assert nf is not None
            cur_wo = np.asarray(self.pg.params["out0.Wo"], dtype=np.float32)
            logits = (cur_wo @ nf).astype(np.float64)
            m = float(np.max(logits))
            log_p = logits - (m + float(np.log(np.sum(np.exp(logits - m)))))
            d_wo_logits = ((cur_wo - self._anchor_wo) @ nf).astype(np.float64)
            tok = self.pg.tokenizer
            v_sz = int(log_p.shape[0])
            word_logp: Dict[str, float] = {}
            word_dw: Dict[str, float] = {}
            for tid in range(v_sz):
                piece = tok.decode([tid]).strip().lower()
                if not piece:
                    continue
                lp = float(log_p[tid])
                if piece not in word_logp or lp > word_logp[piece]:
                    word_logp[piece] = round(lp, 4)
                    word_dw[piece] = round(float(d_wo_logits[tid]), 5)
            return {
                "ok": True,
                "hub_round": int(getattr(self, "_loaded_hub_round", 0)),
                "update_count": int(self._update_count),
                "word_logp": word_logp,
                "word_dw": word_dw,
            }

    def apply_reward_weight_update(
        self,
        reward: float = 0.0,
        action_text: str = "",
        lr: float = 3.5e-4,
        reset_weights: bool = False,
        target_text: str = "",
        factor: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Apply a live multiplicative factor (`×1.25` excite / `×0.80` damp) policy update to `out0.Wo` and `ffn{NL-1}.W2`."""
        with self._lock:
            if reset_weights:
                self.pg.params[self._w2_key] = np.array(self._anchor_w2, dtype=np.float32, copy=True)
                self.pg.params["out0.Wo"] = np.array(self._anchor_wo, dtype=np.float32, copy=True)
                edit_anchors = getattr(self, "_edit_anchors", None) or {}
                for ek, orig_arr in list(edit_anchors.items()):
                    if ek in self.pg.params:
                        self.pg.params[ek] = np.array(orig_arr, dtype=np.float32, copy=True)
                    self._static_tensor_stats.pop(ek, None)
                self._edit_anchors = {}
                self._update_count = 0
                self._running_path_energy = 0.0
                self._running_path_length = 0.0
                self._reset_rl_ledger_unlocked()
                self._cached_base_sq_norm_excl_plastic = None
                self._cached_anchor_total_norm = None
                self._last_reward = 1.0
                self._last_action_text = "reset to clean checkpoint anchor"
                self._last_step_dw = np.zeros((24, 32), dtype=np.float32)
                try:
                    snap_npz, snap_meta = self._sleep_snapshot_paths_unlocked()
                    snap_npz.unlink(missing_ok=True)
                    snap_meta.unlink(missing_ok=True)
                except Exception:
                    pass
                self._export_online_diloco_delta_unlocked()
                self._last_diloco_export_ts = time.time()
                self._capture_probe_unlocked('"You are Lily, you like to play." said James.\n"')
                return dict(self._last_mech)

            # Never stamp headless `⚡ Zip` game rewards onto a stale open-chat `_last_nf` residual vector!
            if action_text.strip().startswith("⚡ Zip "):
                zip_ctx = f'"{action_text.strip()}" said Sam.\n"'
                self._capture_probe_unlocked(zip_ctx)
            elif self._last_nf is None or self._last_ffn_act is None:
                self._capture_probe_unlocked('"You are Lily, you like to play." said James.\n"')

            nf = self._last_nf
            ffn_act = self._last_ffn_act
            assert nf is not None and ffn_act is not None

            cur_wo = np.asarray(self.pg.params["out0.Wo"], dtype=np.float32)
            cur_w2 = np.asarray(self.pg.params[self._w2_key], dtype=np.float32)

            logits = cur_wo @ nf
            lg64 = logits.astype(np.float64)
            probs = np.exp(lg64 - np.max(lg64))
            probs = (probs / np.sum(probs)).astype(np.float32)

            is_silence_foul = action_text.strip() == "__SILENCE__" or (not action_text.strip() and not self._last_gen_ids and (reward <= -18.0 or (factor is not None and float(factor) <= 0.40)))
            if is_silence_foul:
                prem_ids = getattr(self, "_cached_premature_stop_ids", None)
                if prem_ids is None:
                    v_sz_p = int(cur_wo.shape[0])
                    p_list: List[int] = []
                    for tid_p in range(v_sz_p):
                        try:
                            dec_p = self.pg.tokenizer.decode([tid_p])
                        except Exception:
                            continue
                        if ("\n" in dec_p or '"' in dec_p) and not re.search(r"[A-Za-z0-9]", dec_p):
                            p_list.append(tid_p)
                    prem_ids = p_list
                    self._cached_premature_stop_ids = prem_ids
                # Include the EXACT generated premature-stop token(s), current argmax if it's a stop token, and highest-prob stop tokens!
                ranked_stops = sorted(prem_ids, key=lambda idx: float(probs[idx]), reverse=True)[:12]
                silence_toks: List[int] = [int(t) % cur_wo.shape[0] for t in (self._last_gen_ids or [])[:4]]
                top_now = int(np.argmax(probs))
                if top_now in prem_ids:
                    silence_toks.append(top_now)
                silence_toks.extend(ranked_stops)
                for s_str in ('"', '"\n', '\n', '""'):
                    silence_toks.extend(int(t) for t in self.pg.tokenizer.encode(s_str))
                raw_act_ids = list(dict.fromkeys(silence_toks))[:16] or [top_now]
            else:
                raw_act_ids = (
                    self.pg.tokenizer.encode(" " + action_text.strip())[:10]
                    if action_text.strip()
                    else self._last_gen_ids[:10]
                )
                if not raw_act_ids:
                    raw_act_ids = [int(np.argmax(probs))]

            # Multiplicative factor `f`: 1.25 win, 0.80 normal miss, and harsher foul/silence damping (0.52 foul, 0.42 severe foul, 0.25 silence foul!)
            if is_silence_foul:
                mult_f = min(float(factor) if (factor is not None and float(factor) > 0) else 0.25, 0.25)
            elif factor is not None and float(factor) > 0:
                mult_f = float(np.clip(float(factor), 0.20, 2.00))
            elif reward <= -40.0:
                mult_f = 0.25
            elif reward <= -24.0:
                mult_f = 0.35
            elif reward <= -20.0:
                mult_f = 0.42
            elif reward <= -11.5:
                mult_f = 0.52
            else:
                # Map legacy signed delta (+10 / -10) onto exact reciprocal factor exp(±ln(1.25)) = 1.25 / 0.80
                mult_f = float(np.exp(np.clip(reward / 10.0, -1.75, 1.0) * np.log(1.25)))

            log_gain = float(np.log(mult_f))
            eff_lr = float(np.clip(lr, 1e-6, 5.2e-4))

            # Multiplicative Synaptic Scaling + Active Foul/Silence Inhibition:
            # - Wins (mult_f > 1.0): multiply up active winning token pathways by `mult_f`.
            # - Normal misses (0.65 < mult_f < 1.0): dampen plastic error rows (`× mult_f`) while exciting `target_text`.
            # - Fouls & Silence (mult_f <= 0.60): actively inhibit offending non-stopword foul / premature-silence stop rows
            #   even at the base checkpoint anchor (leaving English grammar stopwords untouched!), plus boost `target_text`!
            grad_logits = np.zeros_like(probs)
            delta_wo = 0.998 * (cur_wo - self._anchor_wo)
            delta_w2 = 0.998 * (cur_w2 - self._anchor_w2)

            if mult_f >= 1.0:
                excite_scale = float(mult_f - 1.0) * 4.0  # ×1.25 -> +1.0 normalized excitatory gain
                for tid in raw_act_ids:
                    grad_logits[int(tid) % grad_logits.shape[0]] += 1.0
                    grad_logits -= probs
                grad_logits *= (excite_scale / float(len(raw_act_ids)))
            else:
                stop_ids = getattr(self, "_stop_token_ids", None)
                if stop_ids is None:
                    sw = (" I", " the", " a", " an", " to", " in", " is", " my", " and", " of", " for", " choose", " open", " Sam", ",", ".")
                    s_set = set()
                    for w in sw:
                        for sid in self.pg.tokenizer.encode(w):
                            s_set.add(int(sid))
                    stop_ids = s_set
                    self._stop_token_ids = stop_ids
                content_bad = (
                    [int(t) % delta_wo.shape[0] for t in raw_act_ids]
                    if is_silence_foul
                    else [int(t) % delta_wo.shape[0] for t in raw_act_ids if int(t) not in stop_ids]
                )
                for tid in set(content_bad):
                    delta_wo[tid] *= np.float32(mult_f)

                # Active foul & silence inhibition against offending non-stopword rows (works even when `delta_wo[tid] == 0`!)
                if mult_f <= 0.60 and content_bad:
                    uniq_bad = list(dict.fromkeys(content_bad))
                    inhib_cap = 9.0 if is_silence_foul else 4.5
                    inhib_mult = 2.65 if is_silence_foul else 1.65
                    inhib_scale = min(inhib_cap, float((1.0 / max(0.20, mult_f)) - 1.0) * inhib_mult)
                    for tid in uniq_bad:
                        w_share = (0.45 if (is_silence_foul and self._last_gen_ids and tid == (int(self._last_gen_ids[0]) % delta_wo.shape[0])) else (1.0 / float(len(uniq_bad))))
                        grad_logits[tid] -= inhib_scale * w_share
                        grad_logits += probs * (inhib_scale * w_share)

                eff_target = target_text.strip() or ("I would love to play and answer clearly!" if is_silence_foul else "")
                if eff_target:
                    tgt_ids = list(self.pg.tokenizer.encode(" " + eff_target))[:12]
                    if tgt_ids:
                        recip_gain = min(6.5 if is_silence_foul else 5.0, float((1.0 / max(0.22, mult_f)) - 1.0) * 3.2)
                        tgt_grad = np.zeros_like(probs)
                        for tid in tgt_ids:
                            tgt_grad[int(tid) % tgt_grad.shape[0]] += 1.0
                            tgt_grad -= probs
                        grad_logits += tgt_grad * (recip_gain / float(len(tgt_ids)))

            d_wo = eff_lr * np.outer(grad_logits, nf)
            d_h = cur_wo.T @ grad_logits
            dh_norm = float(np.linalg.norm(d_h))
            if dh_norm > 1e-6:
                d_h = (d_h / dh_norm) * min(1.0, dh_norm)
            d_w2 = eff_lr * np.outer(d_h, ffn_act)

            delta_wo = delta_wo + d_wo
            delta_w2 = delta_w2 + d_w2
            max_ball = 0.18
            wo_n = float(np.linalg.norm(delta_wo))
            if wo_n > max_ball:
                delta_wo = delta_wo * (max_ball / wo_n)
            w2_n = float(np.linalg.norm(delta_w2))
            if w2_n > max_ball:
                delta_w2 = delta_w2 * (max_ball / w2_n)

            new_wo = self._anchor_wo + delta_wo
            new_w2 = self._anchor_w2 + delta_w2
            self.pg.params["out0.Wo"] = new_wo
            self.pg.params[self._w2_key] = new_w2

            self._last_step_dw = d_w2[:24, :32].copy()
            self._update_count += 1
            if getattr(self, "_impact_tracking_enabled", False):
                step_e = float(np.dot(d_wo.ravel(), d_wo.ravel()) + np.dot(d_w2.ravel(), d_w2.ravel()))
                self._running_path_energy = float(getattr(self, "_running_path_energy", 0.0)) + step_e
                self._running_path_length = float(getattr(self, "_running_path_length", 0.0)) + math.sqrt(max(0.0, step_e))
            self._last_reward = round(mult_f, 4)
            clean_lbl = "SILENCE FOUL" if is_silence_foul else (action_text.strip() or "turn")[:42]
            self._last_action_text = f"×{mult_f:.2f} · {clean_lbl}"
            signed_rl = -45.0 if (is_silence_foul and reward >= -1e-4) else float(reward)
            self._record_rl_ledger_step_unlocked(signed_rl, mult_f, clean_lbl)

            # Refresh snapshot matrices with updated weights
            prev_act = self._last_mech.get("activation_matrix", [])
            prev_attn = self._last_mech.get("attention_head_matrix", [])
            prev_relu = self._last_mech.get("relu_active_pct", [])
            prev_seq = int(self._last_mech.get("seq_tokens", 16))
            new_logits = new_wo @ nf
            self._rebuild_mech_snapshot_unlocked(prev_act, prev_attn, prev_relu, new_logits, prev_seq)

            # Throttle 40 MB `.npz` DiLoCo inbox disk write to at most once every 15s during rapid Zip
            # (Force Sleep and reset always flush immediately) — eliminates ~500ms lock stall per game!
            now_ts = time.time()
            if now_ts - float(getattr(self, "_last_diloco_export_ts", 0.0)) >= 15.0:
                self._export_online_diloco_delta_unlocked()
                self._last_diloco_export_ts = now_ts
            return dict(self._last_mech)

    def _ensure_editable_param_unlocked(self, t_name: str) -> np.ndarray:
        """Lazily snapshot checkpoint anchor on first edit and return writable float32 parameter array."""
        if not hasattr(self, "_edit_anchors") or self._edit_anchors is None:
            self._edit_anchors = {}
        if t_name not in ("out0.Wo", self._w2_key) and t_name not in self._edit_anchors:
            self._edit_anchors[t_name] = np.array(self.pg.params[t_name], dtype=np.float32, copy=True)
        self._static_tensor_stats.pop(t_name, None)
        raw = self.pg.params[t_name]
        if raw.dtype != np.float32 or not raw.flags.writeable:
            raw = np.array(raw, dtype=np.float32, copy=True)
            self.pg.params[t_name] = raw
        return raw

    def _apply_2d_patch_to_tensor_unlocked(
        self,
        t_name: str,
        head: int,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        patch_f32: np.ndarray,
    ) -> None:
        """Add `patch_f32` `[r1-r0, c1-c0]` in-place to parameter or live activation tensor `t_name`."""
        if r1 <= r0 or c1 <= c0:
            return
        params = self.pg.params
        live_acts = getattr(self, "_live_act_tensors", None) or {}
        if t_name in params:
            raw = self._ensure_editable_param_unlocked(t_name)
            if raw.ndim == 2:
                rr1 = min(int(raw.shape[0]), r1)
                cc1 = min(int(raw.shape[1]), c1)
                if rr1 > r0 and cc1 > c0:
                    raw[r0:rr1, c0:cc1] += patch_f32[: rr1 - r0, : cc1 - c0]
            elif raw.ndim == 1:
                cc1 = min(int(raw.shape[0]), c1)
                if cc1 > c0:
                    raw[c0:cc1] += patch_f32[0, : cc1 - c0]
            elif raw.ndim == 3:
                nh = int(raw.shape[0])
                if 0 <= head < nh:
                    rr1 = min(int(raw.shape[1]), r1)
                    cc1 = min(int(raw.shape[2]), c1)
                    if rr1 > r0 and cc1 > c0:
                        raw[head, r0:rr1, c0:cc1] += patch_f32[: rr1 - r0, : cc1 - c0]
                elif raw.shape[1] > raw.shape[2]:
                    dk = int(raw.shape[2])
                    rr1 = min(int(raw.shape[1]), r1)
                    if rr1 > r0:
                        h_start = max(0, c0 // dk)
                        h_end = min(nh, (c1 + dk - 1) // dk)
                        for h_i in range(h_start, h_end):
                            hc0 = max(c0, h_i * dk)
                            hc1 = min(c1, (h_i + 1) * dk)
                            if hc1 > hc0:
                                raw[h_i, r0:rr1, hc0 - h_i * dk : hc1 - h_i * dk] += patch_f32[
                                    : rr1 - r0, hc0 - c0 : hc1 - c0
                                ]
                else:
                    flat2d = raw.reshape(nh * int(raw.shape[1]), int(raw.shape[2]))
                    rr1 = min(int(flat2d.shape[0]), r1)
                    cc1 = min(int(flat2d.shape[1]), c1)
                    if rr1 > r0 and cc1 > c0:
                        flat2d[r0:rr1, c0:cc1] += patch_f32[: rr1 - r0, : cc1 - c0]
            return

        if t_name in live_acts:
            act_arr = live_acts[t_name]
            if act_arr.ndim == 2:
                rr1 = min(int(act_arr.shape[0]), r1)
                cc1 = min(int(act_arr.shape[1]), c1)
                if rr1 > r0 and cc1 > c0:
                    act_arr[r0:rr1, c0:cc1] += patch_f32[: rr1 - r0, : cc1 - c0]
            elif act_arr.ndim == 3:
                nh = int(act_arr.shape[0])
                if 0 <= head < nh:
                    rr1 = min(int(act_arr.shape[1]), r1)
                    cc1 = min(int(act_arr.shape[2]), c1)
                    if rr1 > r0 and cc1 > c0:
                        act_arr[head, r0:rr1, c0:cc1] += patch_f32[: rr1 - r0, : cc1 - c0]
                elif t_name.endswith(".attn") and nh == 32 and act_arr.shape[1] == act_arr.shape[2]:
                    vt_m = int(act_arr.shape[1])
                    mos = act_arr.reshape(4, 8, vt_m, vt_m).transpose(0, 2, 1, 3).reshape(4 * vt_m, 8 * vt_m).copy()
                    rr1 = min(int(mos.shape[0]), r1)
                    cc1 = min(int(mos.shape[1]), c1)
                    if rr1 > r0 and cc1 > c0:
                        mos[r0:rr1, c0:cc1] += patch_f32[: rr1 - r0, : cc1 - c0]
                        act_arr[:] = mos.reshape(4, vt_m, 8, vt_m).transpose(0, 2, 1, 3).reshape(32, vt_m, vt_m)
                else:
                    flat2d = act_arr.reshape(nh * int(act_arr.shape[1]), int(act_arr.shape[2]))
                    rr1 = min(int(flat2d.shape[0]), r1)
                    cc1 = min(int(flat2d.shape[1]), c1)
                    if rr1 > r0 and cc1 > c0:
                        flat2d[r0:rr1, c0:cc1] += patch_f32[: rr1 - r0, : cc1 - c0]

            m_act = re.match(r"^act(\d+)\.(ffn|resid)$", t_name)
            if m_act:
                b_idx = int(m_act.group(1))
                kind = m_act.group(2)
                bias_key = f"ffn{b_idx}.b1" if kind == "ffn" else f"ffn{b_idx}.b2"
                if bias_key in params:
                    b_raw = self._ensure_editable_param_unlocked(bias_key)
                    cc1 = min(int(b_raw.shape[0]), c1)
                    if cc1 > c0:
                        b_raw[c0:cc1] += np.mean(patch_f32[:, : cc1 - c0], axis=0).astype(np.float32) * np.float32(0.35)
            elif t_name == "act0.embed" and "posenc0.P" in params:
                p_raw = self._ensure_editable_param_unlocked("posenc0.P")
                rr1 = min(int(p_raw.shape[0]), r1)
                cc1 = min(int(p_raw.shape[1]), c1)
                if rr1 > r0 and cc1 > c0:
                    p_raw[r0:rr1, c0:cc1] += patch_f32[: rr1 - r0, : cc1 - c0] * np.float32(0.25)
            elif t_name == "act.logits" and "out0.Wo" in params and self._last_nf is not None:
                nf = np.asarray(self._last_nf, dtype=np.float32)
                nf_norm2 = float(np.dot(nf, nf)) + 1e-6
                wo_raw = self._ensure_editable_param_unlocked("out0.Wo")
                cc1 = min(int(wo_raw.shape[0]), c1)
                if cc1 > c0:
                    tok_delta = np.mean(patch_f32[:, : cc1 - c0], axis=0).astype(np.float32)
                    wo_raw[c0:cc1, :] += np.outer(tok_delta * np.float32(0.25 / nf_norm2), nf).astype(np.float32)

    def paint_weight_strokes(
        self,
        name: str,
        *,
        plane: str = "axial",
        coord: int = -1,
        head: int = -1,
        polarity: int = 1,
        radius_r: int = 16,
        radius_c: int = 16,
        delta: float = 0.005,
        falloff: str = "smooth",
        points: Sequence[Sequence[float]] = (),
    ) -> Dict[str, Any]:
        """Apply excitatory (+1) or inhibitory (-1) brush stamps directly onto live tensors across Axial/Coronal/Sagittal MPR."""
        with self._lock:
            params = self.pg.params
            live_acts = getattr(self, "_live_act_tensors", None) or {}
            if name not in params and name not in live_acts:
                raise KeyError(f"Unknown tensor: {name}")
            pts = list(points)[:256]
            if not pts or abs(delta) < 1e-12:
                return {"ok": True, "name": name, "stamps": 0, "update_count": int(self._update_count)}

            nl = int(self.pg.spec.NL)
            _, grp, _ = self._classify_tensor_name(name, nl)
            base_mat, _, _ = self._extract_2d_layer_matrix_unlocked(name, head=head, mode="w")
            axial_rows, axial_cols = int(base_mat.shape[0]), int(base_mat.shape[1])

            plane_norm = (plane or "axial").strip().lower()
            if plane_norm not in ("axial", "coronal", "sagittal"):
                plane_norm = "axial"

            stackable_groups = {
                "Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2",
                "act_attn", "act_ffn", "act_resid",
            }
            is_stackable = grp in stackable_groups and nl > 1
            if plane_norm == "axial":
                plane_rows, plane_cols = axial_rows, axial_cols
            elif is_stackable:
                plane_rows = nl
                plane_cols = axial_rows if plane_norm == "coronal" else axial_cols
            else:
                n_slabs = 32 if axial_rows >= 64 and (axial_rows % 32 == 0) else 16
                slab_h = max(1, axial_rows // n_slabs)
                plane_rows = n_slabs
                plane_cols = slab_h if plane_norm == "coronal" else axial_cols

            sign = 1.0 if int(polarity) >= 0 else -1.0
            signed_peak = np.float32(sign * min(2.5, abs(float(delta))))
            rad_r = max(0, min(1024, int(round(radius_r))))
            rad_c = max(0, min(2048, int(round(radius_c))))
            if plane_rows == 1:
                rad_r = 0
            hard_mode = (falloff or "").strip().lower() == "hard"
            inv_rr = 1.0 / float(max(0.5, rad_r + 0.5) ** 2)
            inv_rc = 1.0 / float(max(0.5, rad_c + 0.5) ** 2)

            prefix = "act" if grp.startswith("act_") else ("attn" if grp in ("Wq", "Wk", "Wv", "Wo") else "ffn")
            suf = grp[4:] if grp.startswith("act_") else grp

            applied = 0
            for pt in pts:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    continue
                cr = int(round(float(pt[0])))
                cc = int(round(float(pt[1])))
                r0 = max(0, cr - rad_r)
                r1 = min(plane_rows, cr + rad_r + 1)
                c0 = max(0, cc - rad_c)
                c1 = min(plane_cols, cc + rad_c + 1)
                if r1 <= r0 or c1 <= c0:
                    continue

                if rad_r == 0 and rad_c == 0:
                    patch = np.full((r1 - r0, c1 - c0), signed_peak, dtype=np.float32)
                else:
                    dr = (np.arange(r0, r1, dtype=np.float32) - np.float32(cr))[:, None]
                    dc = (np.arange(c0, c1, dtype=np.float32) - np.float32(cc))[None, :]
                    d2 = (dr * dr) * np.float32(inv_rr) + (dc * dc) * np.float32(inv_rc)
                    if hard_mode:
                        w = (d2 <= np.float32(1.0)).astype(np.float32)
                    else:
                        rem = np.maximum(np.float32(0.0), np.float32(1.0) - d2)
                        w = rem * rem
                    patch = w * signed_peak

                if plane_norm == "axial":
                    self._apply_2d_patch_to_tensor_unlocked(name, head, r0, r1, c0, c1, patch)
                elif is_stackable:
                    if plane_norm == "coronal":
                        col_x = (axial_cols // 2) if coord < 0 else max(0, min(axial_cols - 1, int(coord)))
                        for z_i in range(r0, r1):
                            strip = patch[z_i - r0, :][:, None]
                            self._apply_2d_patch_to_tensor_unlocked(
                                f"{prefix}{z_i}.{suf}", head, c0, c1, col_x, col_x + 1, strip
                            )
                    else:
                        row_y = (axial_rows // 2) if coord < 0 else max(0, min(axial_rows - 1, int(coord)))
                        for z_i in range(r0, r1):
                            strip = patch[z_i - r0, :][None, :]
                            self._apply_2d_patch_to_tensor_unlocked(
                                f"{prefix}{z_i}.{suf}", head, row_y, row_y + 1, c0, c1, strip
                            )
                else:
                    n_slabs = 32 if axial_rows >= 64 and (axial_rows % 32 == 0) else 16
                    slab_h = max(1, axial_rows // n_slabs)
                    if plane_norm == "coronal":
                        col_x = (axial_cols // 2) if coord < 0 else max(0, min(axial_cols - 1, int(coord)))
                        for z_i in range(r0, r1):
                            ar0 = z_i * slab_h + c0
                            ar1 = min(axial_rows, z_i * slab_h + c1)
                            if ar1 > ar0:
                                strip = patch[z_i - r0, : ar1 - ar0][:, None]
                                self._apply_2d_patch_to_tensor_unlocked(name, head, ar0, ar1, col_x, col_x + 1, strip)
                    else:
                        sub_y = (slab_h // 2) if coord < 0 else max(0, min(slab_h - 1, int(coord)))
                        for z_i in range(r0, r1):
                            ar = z_i * slab_h + sub_y
                            if ar < axial_rows:
                                strip = patch[z_i - r0, :][None, :]
                                self._apply_2d_patch_to_tensor_unlocked(name, head, ar, ar + 1, c0, c1, strip)
                applied += 1

            self._update_count += 1
            self._last_reward = float(sign)
            self._last_action_text = f"CT {'+Excite' if sign > 0 else '-Inhibit'} {name}"

            delta_norm = 0.0
            edit_anchors = getattr(self, "_edit_anchors", None) or {}
            if name == "out0.Wo":
                delta_norm = float(np.linalg.norm(self.pg.params["out0.Wo"] - self._anchor_wo))
            elif name == self._w2_key:
                delta_norm = float(np.linalg.norm(self.pg.params[self._w2_key] - self._anchor_w2))
            elif name in edit_anchors and name in self.pg.params:
                delta_norm = float(np.linalg.norm(self.pg.params[name] - edit_anchors[name]))

            diloco_staged = self._export_online_diloco_delta_unlocked()
            return {
                "ok": True,
                "name": name,
                "stamps": applied,
                "update_count": int(self._update_count),
                "delta_norm": round(delta_norm, 6),
                "edited_tensors": len(edit_anchors),
                "diloco_staged": bool(diloco_staged),
            }

    def revert_edited_weights(self, name: str = "", revert_all: bool = False, reload_checkpoint: bool = False) -> Dict[str, Any]:
        """Revert a single CT-edited tensor, all edited tensors, or hot-swap straight back to the clean on-disk `.npz` checkpoint."""
        if (revert_all or not name) and reload_checkpoint and self._active_ckpt_path and self._active_ckpt_path.is_file():
            with self._lock:
                snap_npz, snap_meta = self._sleep_snapshot_paths_unlocked()
                try:
                    snap_npz.unlink(missing_ok=True)
                    snap_meta.unlink(missing_ok=True)
                except Exception:
                    pass
                self._reset_rl_ledger_unlocked()
            swapped = self.hot_swap_checkpoint(str(self._active_ckpt_path))
            return {
                "ok": True,
                "reloaded_checkpoint": str(self._active_ckpt_path.name),
                "parameters": swapped.get("parameters"),
                "reverted": ["ALL_TENSORS"],
                "edited_tensors": 0,
                "update_count": 0,
            }
        with self._lock:
            edit_anchors = getattr(self, "_edit_anchors", None) or {}
            reverted: List[str] = []
            if revert_all or not name:
                self.pg.params[self._w2_key] = np.array(self._anchor_w2, dtype=np.float32, copy=True)
                self.pg.params["out0.Wo"] = np.array(self._anchor_wo, dtype=np.float32, copy=True)
                reverted.extend([self._w2_key, "out0.Wo"])
                for ek, orig_arr in list(edit_anchors.items()):
                    if ek in self.pg.params:
                        self.pg.params[ek] = np.array(orig_arr, dtype=np.float32, copy=True)
                        reverted.append(ek)
                    self._static_tensor_stats.pop(ek, None)
                self._edit_anchors = {}
                self._shared_kv_decoders = {}
                snap_npz, snap_meta = self._sleep_snapshot_paths_unlocked()
                try:
                    snap_npz.unlink(missing_ok=True)
                    snap_meta.unlink(missing_ok=True)
                except Exception:
                    pass
                self._update_count = 0
                self._running_path_energy = 0.0
                self._running_path_length = 0.0
                self._reset_rl_ledger_unlocked()
                self._cached_base_sq_norm_excl_plastic = None
                self._cached_anchor_total_norm = None
            else:
                if name == "out0.Wo":
                    self.pg.params["out0.Wo"] = np.array(self._anchor_wo, dtype=np.float32, copy=True)
                    reverted.append(name)
                elif name == self._w2_key:
                    self.pg.params[self._w2_key] = np.array(self._anchor_w2, dtype=np.float32, copy=True)
                    reverted.append(name)
                elif name in edit_anchors and name in self.pg.params:
                    self.pg.params[name] = np.array(edit_anchors.pop(name), dtype=np.float32, copy=True)
                    reverted.append(name)
                self._static_tensor_stats.pop(name, None)
            self._export_online_diloco_delta_unlocked()
            self._capture_probe_unlocked('"You are Lily, you like to play." said James.\n"')
            return {
                "ok": True,
                "reverted": reverted,
                "edited_tensors": len(getattr(self, "_edit_anchors", {}) or {}),
                "update_count": int(self._update_count),
            }

    def apply_weight_filter(
        self,
        name: str = "",
        *,
        filter_kind: str = "contrast",
        strength: float = 0.45,
        radius: int = 2,
        scope: str = "tensor",
        preserve_norm: bool = True,
    ) -> Dict[str, Any]:
        """Apply Sharpen (`strength > 0`) or Dull (`strength < 0`) mathematical filters to live weight tensors."""
        with self._lock:
            s = max(-1.0, min(1.0, float(strength)))
            f_kind = str(filter_kind or "contrast").strip().lower()
            sc = str(scope or "tensor").strip().lower()
            params = self.pg.params
            nl = int(self.pg.spec.NL)

            if sc == "all_ffn":
                target_keys = [k for k in sorted(params) if re.match(r"^ffn\d+\.(W1|W2)$", k)]
            elif sc == "all_attn":
                target_keys = [k for k in sorted(params) if re.match(r"^attn\d+\.(Wq|Wk|Wv|Wo)$", k)]
            elif sc == "layer":
                _, _, lyr = self._classify_tensor_name(name, nl)
                b = lyr if lyr >= 0 else (nl - 1)
                target_keys = [k for k in sorted(params) if k.startswith(f"attn{b}.") or k.startswith(f"ffn{b}.W")]
            elif name in params:
                target_keys = [name]
            else:
                return {"ok": False, "error": f"Select an editable parameter tensor (got {name or 'none'})"}

            if not target_keys or abs(s) < 1e-6:
                return {"ok": True, "filtered_tensors": [], "update_count": int(self._update_count)}

            def _moments(arr: np.ndarray) -> Tuple[float, float, float]:
                flat = arr.astype(np.float64, copy=False).ravel()
                n = max(1, flat.size)
                sq = float(np.dot(flat, flat))
                rms = math.sqrt(sq / n)
                fourth = float(np.sum(np.square(np.square(flat))))
                kurt = (fourth / n) / max(1e-24, (sq / n) ** 2)
                near_z = float(np.mean(np.abs(flat) < max(1e-8, rms * 0.15)) * 100.0)
                return math.sqrt(sq), kurt, near_z

            def _filter_2d(mat: np.ndarray) -> np.ndarray:
                m = np.asarray(mat, dtype=np.float32)
                if f_kind == "contrast":
                    mx = max(1e-8, float(np.max(np.abs(m))))
                    gamma = math.exp(1.35 * s)
                    return (np.sign(m) * mx * np.power(np.abs(m) / mx, gamma)).astype(np.float32)
                if f_kind == "threshold":
                    rms = max(1e-8, float(np.sqrt(np.mean(np.square(m, dtype=np.float64)))))
                    if s > 0:
                        tau = float(s * 1.25 * rms)
                        return (np.sign(m) * np.maximum(0.0, np.abs(m) - tau)).astype(np.float32)
                    lift = float(abs(s) * 0.45 * rms)
                    return (np.sign(m) * (np.abs(m) + lift) / (1.0 + abs(s) * 0.65)).astype(np.float32)
                if f_kind == "invert":
                    blend = float(abs(s))
                    return ((1.0 - 2.0 * blend) * m).astype(np.float32)
                if f_kind == "exposure":
                    rms = max(1e-6, float(np.sqrt(np.mean(np.square(m, dtype=np.float64)))))
                    clip = 3.2 * rms
                    ev = float(2.0 ** (1.85 * s))
                    return (clip * np.tanh((m * ev) / clip)).astype(np.float32)
                if f_kind == "posterize":
                    rms = max(1e-6, float(np.sqrt(np.mean(np.square(m, dtype=np.float64)))))
                    span = 3.0 * rms
                    levels = max(2, int(round(18.0 - 16.0 * abs(s))))
                    half = max(1.0, (levels - 1) * 0.5)
                    norm = np.clip(m / span, -1.0, 1.0)
                    return (np.round(norm * half) / half * span).astype(np.float32)
                if f_kind in ("edge_sobel", "edge_laplacian", "emboss", "median_denoise"):
                    blend = float(abs(s))
                    p = np.pad(m, ((1, 1), (1, 1)), mode="edge")
                    r_sz, c_sz = m.shape
                    nw, n0, ne = p[0:r_sz, 0:c_sz], p[0:r_sz, 1:c_sz+1], p[0:r_sz, 2:c_sz+2]
                    w0, cc, e0 = p[1:r_sz+1, 0:c_sz], m, p[1:r_sz+1, 2:c_sz+2]
                    sw, s0, se = p[2:r_sz+2, 0:c_sz], p[2:r_sz+2, 1:c_sz+1], p[2:r_sz+2, 2:c_sz+2]
                    if f_kind == "edge_sobel":
                        gx = (ne + 2.0 * e0 + se) - (nw + 2.0 * w0 + sw)
                        gy = (sw + 2.0 * s0 + se) - (nw + 2.0 * n0 + ne)
                        mag = 0.25 * np.hypot(gx, gy)
                        sgn = np.where(cc >= 0, 1.0, -1.0) * (1.0 if s >= 0 else -1.0)
                        return ((1.0 - blend) * cc + blend * (sgn * mag)).astype(np.float32)
                    if f_kind == "edge_laplacian":
                        lap = 4.0 * cc - n0 - s0 - w0 - e0
                        return (((1.0 - blend) * cc + blend * lap) if s >= 0 else (cc - 0.22 * blend * lap)).astype(np.float32)
                    if f_kind == "emboss":
                        d_mul = 1.0 if s >= 0 else -1.0
                        emb = 0.5 * d_mul * (-2.0 * nw - n0 - w0 + cc + e0 + s0 + 2.0 * se)
                        return ((1.0 - blend) * cc + blend * emb).astype(np.float32)
                    med = np.median(np.stack([nw, n0, ne, w0, cc, e0, sw, s0, se], axis=0), axis=0)
                    return (((1.0 - blend) * cc + blend * med) if s >= 0 else (cc + blend * (cc - med))).astype(np.float32)
                if f_kind == "spectral" and m.ndim == 2 and min(m.shape) >= 2:
                    u = np.sin(np.arange(1, m.shape[1] + 1, dtype=np.float32) * 7.13)
                    sigma_sq = 1.0
                    for _ in range(5):
                        u = u / max(1e-12, float(np.linalg.norm(u)))
                        wu = m @ u
                        u = m.T @ wu
                        sigma_sq = max(1e-12, float(np.linalg.norm(u)))
                    alpha = float(s * 1.45 if s > 0 else s * 0.78) / sigma_sq
                    if m.shape[0] <= m.shape[1]:
                        gram = m @ m.T
                        return (m + alpha * (gram @ m)).astype(np.float32)
                    gram = m.T @ m
                    return (m + alpha * (m @ gram)).astype(np.float32)
                rad = max(1, min(8, int(radius)))
                sig = max(0.65, rad * 0.65)
                xs = np.arange(-rad, rad + 1, dtype=np.float32)
                ker = np.exp(-(xs * xs) / (2.0 * sig * sig)).astype(np.float32)
                ker /= float(np.sum(ker))
                padded_c = np.pad(m, ((0, 0), (rad, rad)), mode="edge")
                tmp = sum(ker[i] * padded_c[:, i : i + m.shape[1]] for i in range(ker.size))
                if m.shape[0] > 1:
                    padded_r = np.pad(tmp, ((rad, rad), (0, 0)), mode="edge")
                    blurred = sum(ker[i] * padded_r[i : i + m.shape[0], :] for i in range(ker.size))
                else:
                    blurred = tmp
                if s < 0:
                    b_w = abs(s)
                    return ((1.0 - b_w) * m + b_w * blurred).astype(np.float32)
                return (m + float(s * 1.85) * (m - blurred)).astype(np.float32)

            primary_metrics: Dict[str, Any] | None = None
            total_dsq = 0.0
            for k in target_keys:
                raw = self._ensure_editable_param_unlocked(k)
                frob0, kurt0, sp0 = _moments(raw)
                if raw.ndim == 3:
                    for h_i in range(raw.shape[0]):
                        sub = raw[h_i]
                        fb0 = float(np.linalg.norm(sub))
                        fil = _filter_2d(sub)
                        if preserve_norm:
                            fb1 = float(np.linalg.norm(fil))
                            if fb0 > 1e-12 and fb1 > 1e-12:
                                fil = (fil * (fb0 / fb1)).astype(np.float32)
                        raw[h_i] = fil
                else:
                    m2 = raw.reshape(1, -1) if raw.ndim == 1 else raw
                    fil = _filter_2d(m2).reshape(raw.shape)
                    if preserve_norm:
                        fb1 = float(np.linalg.norm(fil))
                        if frob0 > 1e-12 and fb1 > 1e-12:
                            fil = (fil * (frob0 / fb1)).astype(np.float32)
                    raw[...] = fil

                frob1, kurt1, sp1 = _moments(raw)
                anc = self._anchor_wo if k == "out0.Wo" else (self._anchor_w2 if k == self._w2_key else self._edit_anchors[k])
                diff = raw - anc
                total_dsq += float(np.dot(diff.ravel(), diff.ravel()))
                cos_anc = float(np.dot(raw.ravel(), anc.ravel()) / max(1e-12, frob1 * float(np.linalg.norm(anc))))
                if k == name or primary_metrics is None:
                    primary_metrics = {
                        "tensor": k,
                        "frob_before": round(frob0, 5),
                        "frob_after": round(frob1, 5),
                        "kurtosis_before": round(kurt0, 3),
                        "kurtosis_after": round(kurt1, 3),
                        "sparsity_before_pct": round(sp0, 2),
                        "sparsity_after_pct": round(sp1, 2),
                        "cosine_to_anchor": round(cos_anc, 5),
                    }

            self._update_count += 1
            self._last_reward = float(s)
            self._last_action_text = f"Filter {f_kind} ({s:+.2f})"
            self._capture_probe_unlocked('"Hello!" said James.\n"')
            return {
                "ok": True,
                "filter": f_kind,
                "strength": s,
                "scope": sc,
                "preserve_norm": bool(preserve_norm),
                "filtered_tensors": target_keys,
                "update_count": int(self._update_count),
                "delta_norm": round(math.sqrt(total_dsq), 6),
                "metrics": primary_metrics,
            }

    def extract_sparse_subnetwork(self, name: str, r: int = 0, c: int = 0, min_sigma: float = 2.0) -> Dict[str, Any]:
        """Decode cross-layer BPE input/output tokens and downstream projections above threshold around clicked weight."""
        with self._lock:
            params = self.pg.params
            em = params.get("embed0.Em")
            wo = params.get("out0.Wo")
            raw = params.get(name)
            if raw is None or em is None or wo is None:
                return {"ok": False, "error": f"Select a parameter tensor (got {name or 'none'})"}
            m2 = raw.reshape(raw.shape[0] * raw.shape[1], raw.shape[2]) if raw.ndim == 3 else (raw.reshape(1, -1) if raw.ndim == 1 else raw)
            rows, cols = int(m2.shape[0]), int(m2.shape[1])
            rr = max(0, min(rows - 1, int(r)))
            cc = max(0, min(cols - 1, int(c)))
            sig = max(0.4, min(6.0, float(min_sigma)))
            v_sz, dm = int(em.shape[0]), int(em.shape[1])
            tok = self.pg.tokenizer

            def _top_tokens(mat_v_dm: np.ndarray, ch: int, k: int = 6) -> List[Dict[str, Any]]:
                if ch < 0 or ch >= dm:
                    return []
                col = np.asarray(mat_v_dm[:, ch], dtype=np.float32)
                std = float(np.sqrt(np.mean(np.square(col, dtype=np.float64)))) or 1e-6
                tau = min(sig, 2.2) * std
                idx = np.where(np.abs(col) >= tau)[0]
                if idx.size == 0:
                    idx = np.argsort(np.abs(col))[-k:]
                order = idx[np.argsort(-np.abs(col[idx]))][: k * 2]
                out_list: List[Dict[str, Any]] = []
                for tid in order:
                    txt = tok.decode([int(tid)]).replace("\n", "↵").strip()
                    if txt:
                        val = float(col[int(tid)])
                        out_list.append({"tokenId": int(tid), "token": txt, "weight": round(val, 5), "z": round(val / std, 2)})
                        if len(out_list) >= k:
                            break
                return out_list

            in_dm = cc if cols == dm else (rr if rows == dm else (cc % dm))
            in_tokens = _top_tokens(em, in_dm, 6)
            out_dm = rr if rows == dm else in_dm
            next_edges: List[Dict[str, Any]] = []
            m_w1 = re.match(r"^ffn(\d+)\.W1$", name)
            if m_w1:
                b = int(m_w1.group(1))
                w2 = params.get(f"ffn{b}.W2")
                if w2 is not None and rr < w2.shape[1]:
                    col2 = np.asarray(w2[:, rr], dtype=np.float32)
                    std2 = float(np.sqrt(np.mean(np.square(col2, dtype=np.float64)))) or 1e-6
                    tau2 = min(sig, 2.0) * std2
                    idx2 = np.where(np.abs(col2) >= tau2)[0]
                    if idx2.size == 0:
                        idx2 = np.argsort(np.abs(col2))[-6:]
                    order2 = idx2[np.argsort(-np.abs(col2[idx2]))][:6]
                    for d_ch in order2:
                        val2 = float(col2[int(d_ch)])
                        next_edges.append({"tensor": f"ffn{b}.W2", "outChannel": int(d_ch), "inNeuron": rr, "weight": round(val2, 5), "z": round(val2 / std2, 2)})
                    if next_edges:
                        out_dm = int(next_edges[0]["outChannel"])
            out_tokens = _top_tokens(wo, out_dm, 6)
            return {
                "ok": True,
                "tensor": name,
                "anchor": {"r": rr, "c": cc, "weight": round(float(m2[rr, cc]), 6)},
                "inChannel": in_dm,
                "outChannel": out_dm,
                "inputTokens": in_tokens,
                "nextLayerEdges": next_edges,
                "outputTokens": out_tokens,
            }

    def _trace_concept_forward_unlocked(self, raw_text: str) -> Dict[str, Any]:
        """Run exact NL-layer causal trace on `raw_text`, returning per-layer FFN neuron scores, head focus, `nf`, and `logits`."""
        params = self.pg.params
        tok = self.pg.tokenizer
        clean = " ".join(str(raw_text or "").replace('"', "'").split()).strip() or "Hello"
        prefix = '"'
        suffix = '" said Sam.\n"'
        full_prompt = f"{prefix}{clean}{suffix}"
        pref_len = len(tok.encode(prefix))
        suf_len = len(tok.encode(suffix))
        all_ids = list(tok.encode(full_prompt))
        L = int(self.pg.spec.L)
        max_seq = min(96, max(16, L - 4))
        ids_list = all_ids[-max_seq:]
        ids = np.asarray(ids_list if ids_list else [0], dtype=np.int64)
        T = int(ids.shape[0])
        trim_drop = max(0, len(all_ids) - T)
        span_start = max(0, min(T - 1, pref_len - trim_drop))
        span_end = max(span_start + 1, min(T, T - max(0, suf_len - 1)))

        nl = int(self.pg.spec.NL)
        Em = np.asarray(params["embed0.Em"], dtype=np.float32)
        P = np.asarray(params["posenc0.P"], dtype=np.float32)
        dm = int(Em.shape[1])
        nh, dk, _ = params["attn0.Wq"].shape
        hd = int(nh * dk)
        inv_sqrt_dk = np.float32(1.0 / (dk ** 0.5))

        h = Em[ids] + P[:T]
        somatic_vec = self._current_somatic_layer0_vec_unlocked(dm)
        if somatic_vec is not None:
            h = h + somatic_vec
        future = np.triu(np.ones((T, T), dtype=bool), 1)[None, :, :]
        span_mask = np.zeros((T,), dtype=bool)
        span_mask[span_start:span_end] = True
        span_mask[-1] = True
        span_idx = np.where(span_mask)[0]

        ffn_scores_by_layer: List[np.ndarray] = []
        ffn_peak_pos_by_layer: List[np.ndarray] = []
        head_peaks_by_layer: List[List[Dict[str, Any]]] = []

        for b in range(nl):
            n1 = _layernorm_np(h)
            Wq = np.asarray(params[f"attn{b}.Wq"], dtype=np.float32).reshape(hd, dm)
            Wk = np.asarray(params[f"attn{b}.Wk"], dtype=np.float32).reshape(hd, dm)
            Wv = np.asarray(params[f"attn{b}.Wv"], dtype=np.float32).reshape(hd, dm)
            Wo = np.asarray(params[f"attn{b}.Wo"], dtype=np.float32).transpose(1, 0, 2).reshape(dm, hd)

            q = (n1 @ Wq.T).reshape(T, nh, dk).transpose(1, 0, 2)
            k = (n1 @ Wk.T).reshape(T, nh, dk).transpose(1, 0, 2)
            v = (n1 @ Wv.T).reshape(T, nh, dk).transpose(1, 0, 2)
            scores = ((q @ k.transpose(0, 2, 1)) - np.float32(1e9) * future) * inv_sqrt_dk
            mx = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - mx)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)

            last_span_probs = probs[:, -1, span_start:span_end]
            heads_info: List[Dict[str, Any]] = []
            for h_i in range(nh):
                sub_p = last_span_probs[h_i]
                rel_j = int(np.argmax(sub_p)) if sub_p.size > 0 else 0
                heads_info.append({
                    "head": int(h_i),
                    "focus": float(sub_p[rel_j]) if sub_p.size > 0 else 0.0,
                    "targetPos": int(span_start + rel_j),
                })
            head_peaks_by_layer.append(heads_info)

            att = (probs @ v).transpose(1, 0, 2).reshape(T, hd)
            h = h + att @ Wo.T

            n2 = _layernorm_np(h)
            W1 = np.asarray(params[f"ffn{b}.W1"], dtype=np.float32)
            b1 = np.asarray(params[f"ffn{b}.b1"], dtype=np.float32)
            W2 = np.asarray(params[f"ffn{b}.W2"], dtype=np.float32)
            b2 = np.asarray(params[f"ffn{b}.b2"], dtype=np.float32)
            act = np.maximum(n2 @ W1.T + b1, np.float32(0.0))
            act_span = act[span_idx]
            max_act = np.max(act_span, axis=0)
            mean_act = np.mean(act_span, axis=0)
            peak_rel = np.argmax(act_span, axis=0)
            peak_pos = span_idx[peak_rel]
            ffn_scores_by_layer.append((0.65 * max_act + 0.35 * mean_act).astype(np.float32))
            ffn_peak_pos_by_layer.append(peak_pos.astype(np.int32))
            h = h + act @ W2.T + b2

        nf = _layernorm_np(h[-1:]).astype(np.float32)[0]
        Wo_out = np.asarray(params["out0.Wo"], dtype=np.float32)
        logits = Wo_out @ nf
        token_pieces = [
            {
                "pos": idx,
                "id": int(tid),
                "text": tok.decode([int(tid)]).replace("\n", "↵"),
                "inConceptSpan": bool(span_start <= idx < span_end),
            }
            for idx, tid in enumerate(ids.tolist())
        ]
        return {
            "cleanPrompt": clean,
            "fullPrompt": full_prompt,
            "ids": ids,
            "tokenPieces": token_pieces,
            "spanStart": span_start,
            "spanEnd": span_end,
            "ffnScores": ffn_scores_by_layer,
            "ffnPeakPos": ffn_peak_pos_by_layer,
            "headPeaks": head_peaks_by_layer,
            "nf": nf,
            "logits": logits,
        }

    def _logit_lens_words_for_ffn_neuron_unlocked(self, layer_idx: int, neuron_idx: int, top_k: int = 4) -> List[str]:
        params = self.pg.params
        w2 = params.get(f"ffn{layer_idx}.W2")
        wo = params.get("out0.Wo")
        if w2 is None or wo is None or neuron_idx < 0 or neuron_idx >= w2.shape[1]:
            return []
        col = np.asarray(w2[:, neuron_idx], dtype=np.float32)
        nrm = float(np.linalg.norm(col))
        if nrm < 1e-9:
            return []
        proj = np.asarray(wo, dtype=np.float32) @ (col / nrm)
        top_ids = np.argsort(-proj)[: max(64, top_k * 16)]
        tok = self.pg.tokenizer
        seen = set()
        words: List[str] = []
        for tid in top_ids:
            raw_dec = tok.decode([int(tid)]).replace("\n", " ")
            is_word_start = raw_dec.startswith(" ") or bool(re.match(r"^[A-Z][A-Za-z]{1,}$", raw_dec))
            txt = raw_dec.strip()
            if not is_word_start or not re.match(r"^[A-Za-z]{2,}$", txt):
                continue
            low = txt.lower()
            if low in seen:
                continue
            seen.add(low)
            words.append(txt)
            if len(words) >= top_k:
                break
        return words

    def probe_concept_activations(
        self,
        prompt: str = "The golden dragon guarded a glowing lantern by the sea.",
        *,
        baseline_prompt: str = "The thing was there today.",
        threshold_sigma: float = 2.5,
        contrastive: bool = True,
        max_per_layer: int = 24,
        include_internal: bool = False,
    ) -> Dict[str, Any]:
        """Thresholded Concept Activation Probe (`z >= threshold_sigma`) across all NL layers, FFN units, heads, and Logit Lens."""
        with self._lock:
            nl = int(self.pg.spec.NL)
            em = np.asarray(self.pg.params["embed0.Em"], dtype=np.float32)
            v_sz, dm = int(em.shape[0]), int(em.shape[1])
            dh = int(self.pg.params["ffn0.W1"].shape[0])
            tau = float(np.clip(float(threshold_sigma or 2.5), 0.8, 5.0))
            cap_l = int(np.clip(int(max_per_layer or 24), 4, 96))

            tr_c = self._trace_concept_forward_unlocked(prompt)
            tr_b = self._trace_concept_forward_unlocked(baseline_prompt or "The thing was there today.") if contrastive else None

            # Refresh live CT activation slices (`act*.ffn`, `act*.resid`, `act*.attn`, `act.logits`) to the probed concept!
            self._capture_probe_unlocked(tr_c["fullPrompt"])

            active_neuron_count = 0
            peak_layer = 0
            peak_layer_cnt = -1
            layers_out: List[Dict[str, Any]] = []
            global_cands: List[Dict[str, Any]] = []

            for b in range(nl):
                act_c = tr_c["ffnScores"][b]
                sig = np.maximum(act_c - tr_b["ffnScores"][b], np.float32(0.0)) if tr_b is not None else act_c
                mean_v = float(np.mean(sig, dtype=np.float64))
                std_v = max(1e-6, float(np.std(sig, dtype=np.float64)))
                z_arr = (sig - mean_v) / std_v
                max_z = float(np.max(z_arr)) if z_arr.size > 0 else 0.0
                mask = (sig > 0.0) & (z_arr >= tau)
                lit_idx = np.where(mask)[0]
                cnt = int(lit_idx.size)
                active_neuron_count += cnt
                if cnt > peak_layer_cnt:
                    peak_layer_cnt = cnt
                    peak_layer = b

                order = lit_idx[np.argsort(-z_arr[lit_idx])]
                peak_pos_arr = tr_c["ffnPeakPos"][b]
                lit_entries: List[Dict[str, Any]] = []
                for idx_n in order[: max(cap_l, 32)]:
                    i_n = int(idx_n)
                    p_pos = int(peak_pos_arr[i_n])
                    p_tok = tr_c["tokenPieces"][p_pos]["text"].strip() if 0 <= p_pos < len(tr_c["tokenPieces"]) else ""
                    ent = {
                        "layer": b,
                        "neuron": i_n,
                        "act": round(float(act_c[i_n]), 5),
                        "diff": round(float(sig[i_n]), 5),
                        "z": round(float(z_arr[i_n]), 2),
                        "peakToken": p_tok,
                    }
                    if len(lit_entries) < cap_l:
                        lit_entries.append(ent)
                    global_cands.append(ent)

                heads_sorted = sorted(tr_c["headPeaks"][b], key=lambda x: -x["focus"])[:4]
                top_heads = [
                    {
                        "head": int(h["head"]),
                        "focus": round(float(h["focus"]), 4),
                        "targetPos": int(h["targetPos"]),
                        "targetToken": tr_c["tokenPieces"][int(h["targetPos"])]["text"]
                        if 0 <= int(h["targetPos"]) < len(tr_c["tokenPieces"])
                        else "",
                    }
                    for h in heads_sorted
                ]
                layers_out.append(
                    {
                        "layer": b,
                        "activeCount": cnt,
                        "activePct": round((100.0 * cnt) / max(1, dh), 2),
                        "maxZ": round(max_z, 2),
                        "activeNeurons": lit_entries,
                        "topHeads": top_heads,
                    }
                )

            global_cands.sort(key=lambda e: -e["z"])
            top_neurons = [
                {
                    **n,
                    "promotedWords": self._logit_lens_words_for_ffn_neuron_unlocked(int(n["layer"]), int(n["neuron"]), 4),
                }
                for n in global_cands[:14]
            ]

            lg_c = tr_c["logits"].astype(np.float64)
            mx_l = float(np.max(lg_c))
            probs = np.exp(lg_c - mx_l)
            probs /= max(1e-12, float(np.sum(probs)))
            delta_lg = (tr_c["logits"] - tr_b["logits"]) if tr_b is not None else tr_c["logits"]
            rank_score = delta_lg + 0.60 * (tr_c["logits"] - mx_l)
            base_lg = tr_b["logits"] if tr_b is not None else tr_c["logits"]
            sup_score = (-delta_lg) + 0.45 * (base_lg - float(np.max(base_lg)))
            cand_v = np.argsort(-rank_score)[:320]
            tok = self.pg.tokenizer
            seen_t = set()
            promoted_tokens: List[Dict[str, Any]] = []
            for tid in cand_v:
                raw_dec = tok.decode([int(tid)]).replace("\n", " ")
                is_word_start = raw_dec.startswith(" ") or bool(re.match(r"^[A-Z][A-Za-z]{1,}$", raw_dec))
                txt = raw_dec.strip()
                if not is_word_start or not re.match(r"^[A-Za-z]{2,}$", txt):
                    continue
                low = txt.lower()
                if low in seen_t:
                    continue
                seen_t.add(low)
                promoted_tokens.append(
                    {
                        "tokenId": int(tid),
                        "token": txt,
                        "logit": round(float(tr_c["logits"][int(tid)]), 4),
                        "deltaLogit": round(float(delta_lg[int(tid)]), 4),
                        "prob": round(float(probs[int(tid)]), 5),
                    }
                )
                if len(promoted_tokens) >= 22:
                    break

            sup_v = np.argsort(-sup_score)[:320]
            seen_sup = set()
            suppressed_tokens: List[Dict[str, Any]] = []
            for tid in sup_v:
                if float(delta_lg[int(tid)]) >= 0.0:
                    continue
                raw_dec = tok.decode([int(tid)]).replace("\n", " ")
                is_word_start = raw_dec.startswith(" ") or bool(re.match(r"^[A-Z][A-Za-z]{1,}$", raw_dec))
                txt = raw_dec.strip()
                if not is_word_start or not re.match(r"^[A-Za-z]{2,}$", txt):
                    continue
                low = txt.lower()
                if low in seen_sup or low in seen_t:
                    continue
                seen_sup.add(low)
                suppressed_tokens.append(
                    {
                        "tokenId": int(tid),
                        "token": txt,
                        "logit": round(float(tr_c["logits"][int(tid)]), 4),
                        "deltaLogit": round(float(delta_lg[int(tid)]), 4),
                        "prob": round(float(probs[int(tid)]), 5),
                    }
                )
                if len(suppressed_tokens) >= 14:
                    break

            res: Dict[str, Any] = {
                "ok": True,
                "prompt": tr_c["cleanPrompt"],
                "baselinePrompt": (baseline_prompt or "The thing was there today.") if contrastive else "",
                "thresholdSigma": tau,
                "contrastive": bool(contrastive),
                "totalLayers": nl,
                "dModel": dm,
                "dFfn": dh,
                "totalFfnNeurons": nl * dh,
                "activeNeuronCount": active_neuron_count,
                "activePct": round((100.0 * active_neuron_count) / max(1, nl * dh), 3),
                "peakLayer": peak_layer,
                "tokens": tr_c["tokenPieces"],
                "layers": layers_out,
                "topNeurons": top_neurons,
                "promotedTokens": promoted_tokens,
                "suppressedTokens": suppressed_tokens,
            }
            if include_internal:
                res["_nf_c"] = tr_c["nf"]
                res["_nf_b"] = tr_b["nf"] if tr_b is not None else None
            return res

    def steer_concept_circuit(
        self,
        prompt: str = "The golden dragon guarded a glowing lantern by the sea.",
        *,
        baseline_prompt: str = "The thing was there today.",
        threshold_sigma: float = 2.5,
        gain: float = 0.65,
        contrastive: bool = True,
        max_neurons_per_layer: int = 32,
    ) -> Dict[str, Any]:
        """Surgically amplify (`gain > 0`) or dampen/zero-ablate (`gain < 0`, `-1.0` = full ablation) ONLY the thresholded `z >= tau` concept circuit."""
        g = float(np.clip(float(gain), -1.0, 2.0))
        cap_n = int(np.clip(int(max_neurons_per_layer or 32), 1, 256))
        before = self.probe_concept_activations(
            prompt,
            baseline_prompt=baseline_prompt,
            threshold_sigma=threshold_sigma,
            contrastive=contrastive,
            max_per_layer=max(cap_n, 24),
            include_internal=True,
        )
        nf_c = before.pop("_nf_c", None)
        nf_b = before.pop("_nf_b", None)

        modified_tensors: List[str] = []
        modified_neurons = 0
        with self._lock:
            self._refresh_anchors_if_reloaded_unlocked()
            tau = float(before["thresholdSigma"])
            for l_obj in before["layers"]:
                chosen = list(l_obj.get("activeNeurons") or [])[:cap_n]
                if not chosen:
                    continue
                t_key = f"ffn{int(l_obj['layer'])}.W2"
                if t_key not in self.pg.params:
                    continue
                w2 = self._ensure_editable_param_unlocked(t_key)
                for n_obj in chosen:
                    col_i = int(n_obj["neuron"])
                    z_v = float(n_obj["z"])
                    excess = min(2.0, (z_v - tau) / max(0.5, tau) + 0.40)
                    if g <= -0.98:
                        mult = 0.0
                    elif g < 0.0:
                        mult = max(0.0, 1.0 + g * min(1.0, 0.75 * excess))
                    else:
                        mult = 1.0 + g * 0.55 * excess
                    w2[:, col_i] *= np.float32(mult)
                    modified_neurons += 1
                modified_tensors.append(t_key)

            if nf_c is not None and "out0.Wo" in self.pg.params:
                d_vec = (nf_c - nf_b) if nf_b is not None else nf_c
                d_nrm = float(np.linalg.norm(d_vec))
                if d_nrm > 1e-5:
                    u_dir = (d_vec / d_nrm).astype(np.float32)
                    wo = self._ensure_editable_param_unlocked("out0.Wo")
                    dots = wo @ u_dir
                    std_p = float(np.sqrt(np.mean(np.square(dots, dtype=np.float64)))) or 1e-6
                    cut = min(tau, 2.2) * std_p
                    hit_rows = np.where(dots >= cut)[0]
                    if hit_rows.size > 0:
                        alphas = (g * 0.28 * dots[hit_rows]).astype(np.float32)[:, None]
                        wo[hit_rows] += alphas * u_dir[None, :]
                        if "out0.Wo" not in modified_tensors:
                            modified_tensors.append("out0.Wo")

            total_dsq = 0.0
            for k in modified_tensors:
                cur = np.asarray(self.pg.params[k], dtype=np.float32)
                anc = self._anchor_wo if k == "out0.Wo" else (self._anchor_w2 if k == self._w2_key else self._edit_anchors[k])
                diff = (cur - anc).ravel()
                total_dsq += float(np.dot(diff, diff))

            self._shared_kv_decoders = {}
            self._update_count += 1
            self._last_reward = g
            act_lbl = "Boost" if g >= 0 else ("Ablate" if g <= -0.98 else "Dampen")
            self._last_action_text = f'Concept {act_lbl} ({g:+.2f}) "{before["prompt"][:32]}"'

        after = self.probe_concept_activations(
            prompt,
            baseline_prompt=baseline_prompt,
            threshold_sigma=threshold_sigma,
            contrastive=contrastive,
            max_per_layer=24,
        )
        return {
            "ok": True,
            "prompt": before["prompt"],
            "gain": g,
            "thresholdSigma": before["thresholdSigma"],
            "modifiedTensors": modified_tensors,
            "modifiedNeuronsCount": modified_neurons,
            "totalFfnNeurons": before["totalFfnNeurons"],
            "touchedPct": round((100.0 * modified_neurons) / max(1, int(before["totalFfnNeurons"])), 3),
            "deltaNorm": round(math.sqrt(total_dsq), 5),
            "updateCount": int(self._update_count),
            "beforeTopTokens": before["promotedTokens"][:6],
            "afterTopTokens": after["promotedTokens"][:6],
            "probe": after,
        }

    def get_corpora_catalog(self) -> Dict[str, Any]:
        """Return all exposed local zero-API training corpora and cumulative timed training telemetry."""
        cache_sel = Path.home() / ".cache" / "sel"
        stats_map: Dict[str, Dict[str, Any]] = getattr(self, "_corpus_stats", None) or {}
        catalog = [
            {
                "key": "corpus_blended",
                "title": "All Corpora (Balanced Anti-Forgetting Blend)",
                "icon": "🌈",
                "source": "Interleaved Storybooks + Modern Plays + Preschool + Schoolhouse + WordNet/Dictionary + Dialogue + SimpleWiki",
                "license": "CC0 / Public Domain / Princeton WordNet BSD / Open Benchmarks",
                "available": True,
            },
            {
                "key": "corpus_tinystories",
                "title": "Storybooks & Nursery Tales (Core BPE Corpus)",
                "icon": "📖",
                "source": str(cache_sel / "tinystories_train.txt"),
                "license": "CDLA-Sharing-1.0 / Core BPE Story Shards (2.23 GB)",
                "available": (cache_sel / "tinystories_train.txt").is_file() or (cache_sel / "tinystories.txt").is_file(),
            },
            {
                "key": "corpus_plays",
                "title": "Modern Prose Plays (Standard Ebooks Drama)",
                "icon": "🎭",
                "source": str(cache_sel / "standard_ebooks_drama_v1.jsonl"),
                "license": "CC0-1.0 Public Domain Modern Multi-Speaker Prose",
                "available": (cache_sel / "standard_ebooks_drama_v1.jsonl").is_file(),
            },
            {
                "key": "corpus_preschool",
                "title": "Preschool Benchmarks (bAbI + ARC-Easy Train)",
                "icon": "🧩",
                "source": str(cache_sel / "benchmarks"),
                "license": "Permissive Train-Split Reasoning & Early Science Q&A",
                "available": (cache_sel / "benchmarks").is_dir(),
            },
            {
                "key": "corpus_schoolhouse",
                "title": "Procedural Schoolhouse (12+ Subjects & Games)",
                "icon": "🏫",
                "source": "bigbabytalk.procedural_subjects (Math, Science, History, Spatial, ToM, Clue, Counting, Word Bag, Telephone)",
                "license": "100% Symbolic Zero-Distillation PCFG + Faker + WordNet",
                "available": True,
            },
            {
                "key": "corpus_lexicon",
                "title": "Dictionary & Thesaurus (WordNet 3.1 + /usr/share/dict)",
                "icon": "📕",
                "source": "Princeton WordNet 3.1 (117,659 synsets) + /usr/share/dict/words (235,886 headwords)",
                "license": "Princeton WordNet BSD + macOS System Webster Dictionary",
                "available": True,
            },
            {
                "key": "corpus_instruct",
                "title": "Open Dialogue & Instructions (Dolly-15k Q&A)",
                "icon": "💬",
                "source": str(cache_sel / "databricks-dolly-15k.jsonl"),
                "license": "CC-BY-SA-3.0 Human-Authored Instruction & Q&A Pairs",
                "available": (cache_sel / "databricks-dolly-15k.jsonl").is_file(),
            },
            {
                "key": "corpus_simplewiki",
                "title": "Simple English Wikipedia (Encyclopedic Articles)",
                "icon": "🌐",
                "source": str(cache_sel / "simplewiki-latest-pages-articles.xml.bz2"),
                "license": "CC-BY-SA-3.0 Simple English Factual Articles",
                "available": (cache_sel / "simplewiki-latest-pages-articles.xml.bz2").is_file(),
            },
            {
                "key": "corpus_chess",
                "title": "Chess Rules, Openings & Tactics Corpus",
                "icon": "♟️",
                "source": "Symbolic Legal Chess Solver (Piece Geometry, Tactical Forks/Pins, Center Control & Checkmates)",
                "license": "100% Symbolic Zero-Distillation Legal Chess Curriculum",
                "available": True,
            },
            {
                "key": "corpus_sel_code",
                "title": "SEL & Code Corpus (Optional · Selection Calculus)",
                "icon": "💻",
                "source": "bigbabytalk.procedural_subjects._render_sel_code_episode (Selection Calculus AST & width type-checker)",
                "license": "100% Symbolic Zero-Distillation SEL Code Compiler Corpus (Excluded by Default)",
                "available": True,
                "optional_code_corpus": True,
            },
        ]
        include_code_default = bool(getattr(self, "_corpus_include_code", False))
        for item in catalog:
            st = stats_map.get(item["key"], {})
            item["seconds_trained"] = round(float(st.get("seconds_trained", 0.0)), 2)
            item["passages_trained"] = int(st.get("passages_trained", 0))
            item["tokens_trained"] = int(st.get("tokens_trained", 0))
            item["initial_nll"] = st.get("initial_nll", None)
            item["ema_nll"] = st.get("ema_nll", None)
            item["last_nll"] = st.get("last_nll", None)
        return {"ok": True, "include_code": include_code_default, "corpora": catalog}

    @staticmethod
    def _looks_like_code_passage(text: str) -> bool:
        if not text:
            return False
        if "```" in text or "Does this SEL code compile" in text or "SEL program compiles" in text:
            return True
        if re.search(r"`[^`]*>>[^`]*`|\b(?:def|function|class|SELECT|INSERT|#include|import\s+[a-zA-Z0-9_]+)\b", text):
            return True
        return False

    def _sample_corpus_passage_unlocked(self, corpus_key: str, *, include_code: bool = False) -> Tuple[str, str]:
        """Draw one clean training passage `(passage_text, source_badge)` from `corpus_key` (SEL & code excluded by default unless `include_code=True`)."""
        import bz2
        import random

        rng: random.Random = getattr(self, "_corpus_rng", None)  # type: ignore[assignment]
        if rng is None:
            rng = random.Random(int(time.time() * 1000) & 0xFFFFFFFF)
            self._corpus_rng = rng

        base_choices = (
            "corpus_tinystories",
            "corpus_plays",
            "corpus_preschool",
            "corpus_schoolhouse",
            "corpus_lexicon",
            "corpus_instruct",
            "corpus_simplewiki",
            "corpus_chess",
        )
        sub_choices = base_choices + (("corpus_sel_code",) if include_code else ())
        eff_key = rng.choice(sub_choices) if corpus_key == "corpus_blended" else corpus_key
        if eff_key == "corpus_sel_code" and not include_code and corpus_key != "corpus_sel_code":
            eff_key = "corpus_schoolhouse"
        cache_sel = Path.home() / ".cache" / "sel"

        if eff_key == "corpus_tom":
            try:
                from bigbabytalk.procedural_subjects import _render_tom_episode
                return (_render_tom_episode(rng, exclude_heldout=True).strip(), "Theory of Mind & Natural Empathy")
            except Exception:
                tom_fallbacks = (
                    '"I am not feeling very well today and I am pretty tired." said James.\n"I am sorry you are feeling under the weather, James. Take it slow and get some rest—we do not have to rush anything." said Lily.',
                    '"Sam put the brass key inside the basket and stepped outside out of sight. While he was gone, Noah moved the brass key into the drawer. Where does Sam think the brass key is?" asked James.\n"Sam still thinks the brass key is in the basket, because he was outside and never saw Noah move it to the drawer." said Lily.',
                    '"Arthur tasted Clara\'s lemonade, winced privately because it was too sour, and smiled saying, \'Thank you for making this, Clara!\' Why did he say thanks?" asked James.\n"Arthur privately found it sour, and he thanked Clara kindly to spare her feelings." said Lily.',
                )
                return (rng.choice(tom_fallbacks), "Theory of Mind & Natural Empathy")

        if eff_key == "corpus_chess":
            chess_lessons = (
                (
                    "In chess, White has a knight on g1, pawns on e4 and d4, and a bishop on c4. What is a strong opening move for the knight?",
                    "I move my knight from g1 to f3 to develop toward the center, guard d4 and e5, and prepare kingside castling!",
                ),
                (
                    "How does a pawn move and capture on the chessboard?",
                    "A pawn pushes straight forward one square (or two squares from its starting rank) and captures one square diagonally forward!",
                ),
                (
                    "White's bishop stands on c4 and Queen stands on f3 while Black's pawn on f7 is defended only by the Black king on e8. Which tactical move wins immediately?",
                    "I play queen f3 takes pawn on f7 for checkmate, because the bishop on c4 protects the queen on f7!",
                ),
                (
                    "White's knight on e5 can jump to d7 or f7, where Black's king is on e8, queen is on d8, and rook is on h8. Which move forks two major pieces?",
                    "I play knight e5 takes pawn on f7, creating a royal fork against Black's queen on d8 and rook on h8!",
                ),
                (
                    "How do rooks and bishops cooperate in the middlegame?",
                    "Bishops slice across long open diagonals while rooks seize open files and invade the seventh rank to attack enemy pawns!",
                ),
                (
                    "Black's rook checks White's king along the e-file while White has a bishop that can block on e2 or king castling safety. What is the first rule when in check?",
                    "When our king is in check, we must get out of check immediately by moving the king to a safe square, blocking the check, or capturing the checking piece!",
                ),
                (
                    "In Italian Game middlegame play, why should we avoid moving the same piece twice in the opening unless winning material?",
                    "Developing a fresh knight or bishop gains tempo, connects our rooks, and controls central squares e4, d4, e5, and d5!",
                ),
                (
                    "White has a rook on e1 and an open e-file while Black's king is still uncastled on e8. Which rook move seizes the file?",
                    "I bring our rook onto the open e-file and press down toward e7 and e8 so Black's uncastled king stays pinned in the center!",
                ),
            )
            q_c, a_c = rng.choice(chess_lessons)
            ep_c = f'"{q_c}" asked Sam.\nLily said, "{a_c}"'
            return (ep_c, "Chess Fundamentals, Openings & Tactics")

        if eff_key == "corpus_sel_code":
            try:
                from bigbabytalk.procedural_subjects import _render_sel_code_episode, format_episode_play_style
                ep = format_episode_play_style(_render_sel_code_episode(rng, exclude_heldout=True)).strip()
                return (ep, "Selection Calculus (SEL Code Compiler)")
            except Exception:
                return (
                    '"Does this SEL code compile? `net = embed(V, 64) >> ffn(64, 128) >> out(64, V)`" asked Sam.\n'
                    'Lily said, "Yes, that SEL program compiles cleanly across all stage widths!"',
                    "Selection Calculus (SEL Code)",
                )

        if eff_key == "corpus_tinystories":
            for fn in ("tinystories_train.txt", "tinystories_train_400mb.txt", "tinystories.txt"):
                fp = cache_sel / fn
                if fp.is_file():
                    sz = fp.stat().st_size
                    if sz > 4096:
                        off = rng.randint(0, max(0, sz - 4096))
                        with fp.open("rb") as fh:
                            fh.seek(off)
                            chunk = fh.read(3600).decode("utf-8", errors="ignore")
                        stories = [s.strip() for s in chunk.split("<|endoftext|>") if len(s.strip()) >= 80]
                        if len(stories) >= 2:
                            return (stories[1][:900].strip(), f"TinyStories ({fn})")
                        paras = [p.strip() for p in chunk.split("\n\n") if len(p.strip()) >= 80]
                        if paras:
                            return (paras[min(1, len(paras) - 1)][:900].strip(), f"TinyStories ({fn})")

        if eff_key == "corpus_plays":
            play_blocks = getattr(self, "_cached_play_blocks", None)
            if play_blocks is None:
                try:
                    from bigbabytalk.procedural_subjects import load_cc0_train_play_blocks
                    play_blocks = list(load_cc0_train_play_blocks())
                except Exception:
                    play_blocks = []
                self._cached_play_blocks = play_blocks
            if play_blocks:
                return (str(rng.choice(play_blocks))[:900].strip(), "Standard Ebooks Modern Plays (CC0)")

        if eff_key == "corpus_preschool":
            pre_blocks = getattr(self, "_cached_preschool_texts", None)
            if pre_blocks is None:
                pre_list: List[str] = []
                b_dir = cache_sel / "benchmarks"
                if b_dir.is_dir():
                    for jf in sorted(b_dir.rglob("*.json*"))[:12]:
                        if "test" in jf.name.lower() or "hold" in jf.name.lower():
                            continue
                        try:
                            txt_raw = jf.read_text(encoding="utf-8", errors="ignore")
                            for ln in txt_raw.splitlines()[:400]:
                                ln_s = ln.strip()
                                if ln_s.startswith("{"):
                                    obj = json.loads(ln_s)
                                    q = str(obj.get("question") or obj.get("prompt") or obj.get("input") or "").strip()
                                    a = str(obj.get("answer") or obj.get("target") or obj.get("output") or "").strip()
                                    if q and a:
                                        pre_list.append(f'"{q}" asked Sam.\nLily said, "{a}"')
                        except Exception:
                            pass
                if not pre_list:
                    try:
                        from bigbabytalk.preschool_benchmarks import synthesize_preschool_train_episodes  # type: ignore
                        pre_list = list(synthesize_preschool_train_episodes(seed=11, count=128))
                    except Exception:
                        pass
                self._cached_preschool_texts = pre_list
                pre_blocks = pre_list
            if pre_blocks:
                return (str(rng.choice(pre_blocks))[:900].strip(), "Preschool Train Benchmark")

        if eff_key == "corpus_instruct":
            dolly_p = cache_sel / "databricks-dolly-15k.jsonl"
            dolly_cache = getattr(self, "_cached_dolly_pairs", None)
            if dolly_cache is None:
                pairs: List[str] = []
                if dolly_p.is_file():
                    try:
                        with dolly_p.open("r", encoding="utf-8", errors="ignore") as fh:
                            for idx, ln in enumerate(fh):
                                if idx >= 2500:
                                    break
                                obj = json.loads(ln)
                                inst = " ".join(str(obj.get("instruction", "")).split())
                                ctx_s = " ".join(str(obj.get("context", "")).split())
                                resp_s = " ".join(str(obj.get("response", "")).split())
                                if 12 <= len(inst) <= 240 and 16 <= len(resp_s) <= 420:
                                    q_full = f"{inst} ({ctx_s[:180]})" if ctx_s else inst
                                    pairs.append(f'"{q_full}" asked James.\nLily said, "{resp_s}"')
                    except Exception:
                        pass
                self._cached_dolly_pairs = pairs
                dolly_cache = pairs
            if dolly_cache:
                for _try in range(8):
                    cand_d = str(rng.choice(dolly_cache))[:900].strip()
                    if include_code or not self._looks_like_code_passage(cand_d):
                        return (cand_d, "Open Dialogue (Dolly-15k)")

        if eff_key == "corpus_simplewiki":
            wiki_cache = getattr(self, "_cached_simplewiki_paras", None)
            if wiki_cache is None:
                paras_w: List[str] = []
                wp = cache_sel / "simplewiki-latest-pages-articles.xml.bz2"
                if wp.is_file():
                    try:
                        with bz2.open(wp, "rt", encoding="utf-8", errors="ignore") as bzf:
                            raw_xml = bzf.read(1_600_000)
                        cleaned_xml = re.sub(r"\{\{[^}]{0,400}\}\}", " ", raw_xml)
                        cleaned_xml = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", cleaned_xml)
                        cleaned_xml = re.sub(r"<[^>]+>", "\n", cleaned_xml)
                        for ln in cleaned_xml.splitlines():
                            s = " ".join(ln.split()).strip()
                            if (
                                90 <= len(s) <= 520
                                and not s.startswith(("|", "*", "#", "=", "Category:", "File:", "Image:", "&"))
                                and s[0].isupper()
                                and s.endswith(".")
                            ):
                                paras_w.append(s)
                                if len(paras_w) >= 600:
                                    break
                    except Exception:
                        pass
                self._cached_simplewiki_paras = paras_w
                wiki_cache = paras_w
            if wiki_cache:
                for _try in range(6):
                    p_txt = str(rng.choice(wiki_cache))
                    if include_code or not self._looks_like_code_passage(p_txt):
                        return (f'"Tell me an encyclopedic fact." said James.\nLily said, "{p_txt}"', "Simple English Wikipedia")

        if eff_key == "corpus_lexicon":
            try:
                from bigbabytalk.thesaurus import wordnet_reverse_dictionary_entries, wordnet_synonym_antonym_entries
                if rng.random() < 0.50:
                    rev_entries = wordnet_reverse_dictionary_entries()
                    hw, pos_lbl, defn, syns, _ = rng.choice(rev_entries)
                    syn_tail = f" (thesaurus synonyms: {', '.join(syns[:4])})" if syns else ""
                    ep = (
                        f'"Vocabulary Puzzle ({pos_lbl}) — which word matches this dictionary definition: \'{defn}\'?" asked Sam.\n'
                        f'Lily said, "That definition describes the {pos_lbl} \'{hw}\'{syn_tail}!"'
                    )
                    return (ep, "Reverse Dictionary + WordNet Thesaurus")
                lex_entries = wordnet_synonym_antonym_entries()
                hw, syns, ants, pos_lbl, gloss = rng.choice(lex_entries)
                syn_str = ", ".join(syns[:4])
                ant_str = ", ".join(ants[:4])
                ep = (
                    f'"Dictionary & Thesaurus lookup: define the {pos_lbl} \'{hw}\' and give its synonyms and antonyms." said Sam.\n'
                    f'Lily said, "In the dictionary, \'{hw}\' ({pos_lbl}) means {gloss}. '
                    f'Synonyms include {syn_str}, and antonyms include {ant_str}."'
                )
                return (ep, "Princeton WordNet 3.1 + /usr/share/dict")
            except Exception:
                pass

        # Default / `corpus_schoolhouse`: full procedural schoolhouse (SEL code excluded by default unless `include_code=True`!)
        try:
            from bigbabytalk.procedural_subjects import ALL_SUBJECTS, DEFAULT_NON_CODE_SUBJECTS, render_schoolhouse_episode
            subjs = ALL_SUBJECTS if include_code else DEFAULT_NON_CODE_SUBJECTS
            badge_lbl = "Procedural Schoolhouse + SEL Code" if include_code else "Procedural Schoolhouse (No Code)"
            return (render_schoolhouse_episode(rng, subjects=subjs, exclude_heldout=True).strip(), badge_lbl)
        except Exception:
            return (
                '"Counting — how many words are in this sentence: \'Warm lanterns glowed beside the quiet harbor.\'?" asked Sam.\n'
                'Lily said, "There are 7 words in that sentence!"',
                "Procedural Fallback",
            )

    def train_corpus_time_slice(
        self,
        corpus_key: str = "corpus_blended",
        *,
        slice_ms: float = 160.0,
        max_passages: int = 1,
        lr: float = 1.6e-4,
        finalize: bool = False,
        include_code: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Train live weights on `corpus_key` strictly for a wall-clock `slice_ms` slice (next-token cross-entropy)."""
        import math
        valid_keys = {
            "corpus_blended",
            "corpus_tinystories",
            "corpus_plays",
            "corpus_preschool",
            "corpus_schoolhouse",
            "corpus_tom",
            "corpus_lexicon",
            "corpus_instruct",
            "corpus_simplewiki",
            "corpus_chess",
            "corpus_sel_code",
        }
        ckey = corpus_key if corpus_key in valid_keys else "corpus_blended"
        budget_s = max(0.04, min(1.25, float(slice_ms) / 1000.0))
        eff_lr = float(np.clip(lr, 1e-6, 4.0e-4))
        t0 = time.perf_counter()
        deadline = t0 + budget_s

        with self._lock:
            self._refresh_anchors_if_reloaded_unlocked()
            if not hasattr(self, "_corpus_stats") or self._corpus_stats is None:
                self._corpus_stats = {}
            st = self._corpus_stats.setdefault(
                ckey,
                {
                    "seconds_trained": 0.0,
                    "passages_trained": 0,
                    "tokens_trained": 0,
                    "initial_nll": None,
                    "ema_nll": None,
                    "last_nll": None,
                },
            )
            tok = self.pg.tokenizer
            nl = int(self.pg.spec.NL)
            L_max = int(self.pg.spec.L)
            passages_in_slice = 0
            tokens_in_slice = 0
            last_nll = float(st["last_nll"] or 0.0)
            last_passage = ""
            last_source = ""
            auto_sleep_evicted = False
            slice_traces: List[Dict[str, Any]] = []
            Em_mat = np.asarray(self.pg.params["embed0.Em"], dtype=np.float32)
            P_mat = np.asarray(self.pg.params["posenc0.P"], dtype=np.float32)

            if include_code is not None:
                self._corpus_include_code = bool(include_code)
            eff_include_code = bool(getattr(self, "_corpus_include_code", False)) or (ckey == "corpus_sel_code")
            while True:
                passage, src_badge = self._sample_corpus_passage_unlocked(ckey, include_code=eff_include_code)
                full_ids = list(tok.encode(passage))
                if len(full_ids) > min(512, L_max - 4):
                    keep_n = min(512, L_max - 4)
                    if getattr(self, "_auto_sleep_enabled", True):
                        ev_txt = tok.decode(full_ids[: len(full_ids) - keep_n])
                        self._consolidate_evicted_text_unlocked(ev_txt, reason=f"{ckey}_window_slide")
                        auto_sleep_evicted = True
                    full_ids = full_ids[-keep_n:]
                if len(full_ids) < 6:
                    if time.perf_counter() >= deadline and passages_in_slice > 0:
                        break
                    continue

                train_ids = full_ids[-32:]
                now_probe = time.perf_counter()
                need_deep_probe = (
                    self._last_nf is None
                    or (now_probe - float(getattr(self, "_last_corpus_probe_perf", 0.0))) >= 1.20
                )

                cur_wo = np.asarray(self.pg.params["out0.Wo"], dtype=np.float32)
                cur_w2 = np.asarray(self.pg.params[self._w2_key], dtype=np.float32)

                # ALWAYS run the genuine NL-layer causal transformer forward pass (never a 0-layer Em -> Wo bigram shortcut,
                # which previously turned its own shortcut NLL green while misaligning out0.Wo from Layer-(NL-1) residuals!).
                w_arr = np.asarray(train_ids, dtype=np.int64)
                h_pre_seq, ffn_act_seq, b2_last = self._forward_last_layer_states_unlocked(w_arr)
                S_seq = max(1, int(w_arr.shape[0]) - 1)
                resid_seq = h_pre_seq[:S_seq] + (ffn_act_seq[:S_seq] @ cur_w2.T) + b2_last
                nf_seq = _layernorm_np(resid_seq).astype(np.float32)
                ffn_seq = np.asarray(ffn_act_seq[:S_seq], dtype=np.float32)
                targets = w_arr[1 : 1 + S_seq]
                if need_deep_probe:
                    _ = self._capture_probe_unlocked(tok.decode(train_ids[-24:]))
                    self._last_corpus_probe_perf = time.perf_counter()

                S = int(targets.shape[0])
                if S >= 2:
                    logits_seq = (nf_seq @ cur_wo.T).astype(np.float64)
                    mx = np.max(logits_seq, axis=-1, keepdims=True)
                    ex = np.exp(logits_seq - mx)
                    probs_seq = ex / np.sum(ex, axis=-1, keepdims=True)
                    row_idx = np.arange(S)
                    tgt_probs = np.clip(probs_seq[row_idx, targets], 1e-12, 1.0)
                    step_nll = float(-np.mean(np.log(tgt_probs)))
                    last_nll = step_nll

                    if st["initial_nll"] is None:
                        st["initial_nll"] = round(step_nll, 4)
                    prev_ema = st["ema_nll"]
                    st["ema_nll"] = round(step_nll if prev_ema is None else (0.85 * float(prev_ema) + 0.15 * step_nll), 4)
                    st["last_nll"] = round(step_nll, 4)

                    grad_logits = (-probs_seq).astype(np.float32)
                    grad_logits[row_idx, targets] += np.float32(1.0)
                    grad_logits *= np.float32(1.0 / max(1, S))

                    d_wo = eff_lr * (grad_logits.T @ nf_seq)
                    delta_wo = np.float32(0.9995) * (cur_wo - self._anchor_wo) + d_wo
                    max_ball = 0.18
                    wo_n = float(np.linalg.norm(delta_wo))
                    if wo_n > max_ball:
                        delta_wo = delta_wo * np.float32(max_ball / wo_n)
                    new_wo = self._anchor_wo + delta_wo
                    self.pg.params["out0.Wo"] = new_wo

                    if ffn_seq is not None and ffn_seq.shape[0] == S:
                        d_h_seq = grad_logits @ cur_wo
                        dh_norms = np.linalg.norm(d_h_seq, axis=-1, keepdims=True)
                        scale_dh = np.where(dh_norms > 1.0, 1.0 / np.maximum(dh_norms, 1e-6), 1.0).astype(np.float32)
                        d_w2 = eff_lr * ((d_h_seq * scale_dh).T @ ffn_seq)
                        delta_w2 = np.float32(0.9995) * (cur_w2 - self._anchor_w2) + d_w2
                        w2_n = float(np.linalg.norm(delta_w2))
                        if w2_n > 0.22:
                            delta_w2 = delta_w2 * np.float32(0.22 / w2_n)
                        new_w2 = self._anchor_w2 + delta_w2
                        self.pg.params[self._w2_key] = new_w2
                        self._last_step_dw = d_w2[:24, :32].copy()

                    self._update_count += 1
                    self._last_reward = round(max(0.5, 2.0 - min(1.4, step_nll * 0.18)), 3)
                    self._record_rl_ledger_step_unlocked(float(self._last_reward) * 2.5, 1.04, f"📚 {ckey.replace('corpus_', '')}")
                    if getattr(self, "_impact_tracking_enabled", False):
                        step_e = float(np.dot(d_wo.ravel(), d_wo.ravel()))
                        if ffn_seq is not None and ffn_seq.shape[0] == S:
                            step_e += float(np.dot(d_w2.ravel(), d_w2.ravel()))
                        self._running_path_energy = float(getattr(self, "_running_path_energy", 0.0)) + step_e
                        self._running_path_length = float(getattr(self, "_running_path_length", 0.0)) + math.sqrt(max(0.0, step_e))
                    self._last_action_text = f"📚 {ckey.replace('corpus_', '')} · NLL {step_nll:.3f}"

                    if need_deep_probe:
                        prev_act = self._last_mech.get("activation_matrix", [])
                        prev_attn = self._last_mech.get("attention_head_matrix", [])
                        prev_relu = self._last_mech.get("relu_active_pct", [])
                        new_logits = new_wo @ nf_seq[-1]
                        self._rebuild_mech_snapshot_unlocked(prev_act, prev_attn, prev_relu, new_logits, len(train_ids))

                passages_in_slice += 1
                tokens_in_slice += len(train_ids)
                last_passage = passage
                last_source = src_badge
                if len(slice_traces) < 4:
                    slice_traces.append({
                        "source_badge": src_badge,
                        "passage": passage[:420],
                        "nll": round(last_nll, 4),
                        "ema_nll": st["ema_nll"],
                        "tokens": len(train_ids),
                    })
                if time.perf_counter() >= deadline or passages_in_slice >= max(1, int(max_passages)):
                    break

            elapsed_s = max(1e-4, time.perf_counter() - t0)
            st["seconds_trained"] = float(st["seconds_trained"]) + elapsed_s
            st["passages_trained"] = int(st["passages_trained"]) + passages_in_slice
            st["tokens_trained"] = int(st["tokens_trained"]) + tokens_in_slice

            full_last_ids = list(tok.encode(last_passage))[:L_max] if last_passage else []
            self._record_context_snapshot_unlocked(
                kind=f"corpus_train:{ckey}",
                model=self._canonical_model_id_unlocked(),
                context_limit=L_max,
                tight_kv=L_max,
                raw_prompt=last_passage,
                ctx_ids=full_last_ids,
                out_ids=[],
                messages=[{"role": "system", "content": f"Timed Corpus Study ({last_source})"}],
                output_text=f"NLL {last_nll:.4f} nats/tok (PPL {math.exp(min(10.0, max(0.0, last_nll))):.2f})",
                untrimmed_count=len(tok.encode(last_passage)) if last_passage else 0,
            )

            saved_disk = None
            exported = None
            now_ts = time.time()
            if finalize or (now_ts - float(getattr(self, "_last_diloco_export_ts", 0.0)) >= 12.0):
                exported = self._export_online_diloco_delta_unlocked()
                self._last_diloco_export_ts = now_ts
            if finalize:
                saved_disk = self._save_sleep_tensors_to_disk_unlocked()

            ema_v = float(st["ema_nll"] or last_nll or 0.0)
            return {
                "ok": True,
                "corpus": ckey,
                "source_badge": last_source,
                "elapsed_s": round(elapsed_s, 4),
                "passages_in_slice": passages_in_slice,
                "tokens_in_slice": tokens_in_slice,
                "tokens_per_sec": round(tokens_in_slice / elapsed_s, 1),
                "total_seconds_trained": round(float(st["seconds_trained"]), 2),
                "total_passages_trained": int(st["passages_trained"]),
                "total_tokens_trained": int(st["tokens_trained"]),
                "initial_nll": st["initial_nll"],
                "ema_nll": st["ema_nll"],
                "last_nll": round(last_nll, 4),
                "perplexity": round(math.exp(min(10.0, max(0.0, ema_v))), 2) if ema_v > 0 else None,
                "last_passage": last_passage[:460],
                "slice_traces": slice_traces,
                "update_count": int(self._update_count),
                "delta_w_frobenius": self._last_mech.get("delta_w_frobenius", 0.0),
                "auto_sleep_evicted": auto_sleep_evicted,
                "finalized_sleep_saved": bool(saved_disk),
                "exported_diloco": exported,
            }

    def health(self) -> Dict[str, Any]:
        with self._lock:
            if not getattr(self, "_override_npz", None):
                self.pg.maybe_hot_reload(force=False)
            n_p = self.pg.active_param_count()
            persona = "Biggest-Lily" if n_p >= 500_000_000 else ("Hyper-Lily" if n_p >= 300_000_000 else self.pg.persona_title())
            return {
                "status": "ok",
                "provider": "bigbabytalk",
                "persona": persona,
                "active_model": self._canonical_model_id_unlocked(),
                "parameters": self.pg.active_param_count(),
                "context_tokens": int(self.pg.spec.L),
                "active_inference_context_tokens": int(self._effective_inference_context_limit_unlocked()),
                "context_chars_approx": int(self.pg.spec.L * 4),
                "layers": int(self.pg.spec.NL),
                "checkpoint_path": str(getattr(self, "_active_ckpt_path", None) or self.pg.mac_npz),
                "checkpoint_diloco_round": int(getattr(self, "_loaded_hub_round", 0)),
                "mac_checkpoint_mtime": self.pg.mac_mtime,
            }

    def embed(self, inputs: Sequence[str]) -> Tuple[List[List[float]], int]:
        with self._lock:
            tok_w = np.asarray(
                self.pg.params.get("tok_emb.W", next(iter(self.pg.params.values()))),
                dtype=np.float32,
            )
            vectors: List[List[float]] = []
            tot_tok = 0
            for text in inputs:
                ids = self.pg.tokenizer.encode(text or " ")[: self.pg.spec.L] or [0]
                tot_tok += len(ids)
                valid_ids = [tid % tok_w.shape[0] for tid in ids]
                vec = tok_w[valid_ids].mean(axis=0)
                norm = float(np.linalg.norm(vec))
                if norm > 1e-8:
                    vec = vec / norm
                vectors.append([round(float(x), 6) for x in vec])
            return vectors, tot_tok

    def _record_context_snapshot_unlocked(
        self,
        *,
        kind: str,
        model: str,
        context_limit: int,
        tight_kv: int,
        raw_prompt: str,
        ctx_ids: Sequence[int],
        out_ids: Sequence[int],
        messages: Sequence[Dict[str, Any]],
        output_text: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 0,
        scored_options: Optional[List[Dict[str, Any]]] = None,
        untrimmed_count: Optional[int] = None,
    ) -> None:
        tok = self.pg.tokenizer
        c_list = [int(x) for x in ctx_ids]
        o_list = [int(x) for x in out_ids]
        full_n = int(untrimmed_count) if untrimmed_count is not None else len(c_list)
        active_txt = tok.decode(c_list) if c_list else ""
        self._context_seq = int(getattr(self, "_context_seq", 0)) + 1
        entry: Dict[str, Any] = {
            "seq_id": self._context_seq,
            "kind": kind,
            "timestamp_ms": int(time.time() * 1000),
            "model": model,
            "context_limit_tokens": int(context_limit),
            "context_limit_chars_approx": int(context_limit * 4),
            "tight_kv_capacity": int(tight_kv),
            "prompt_tokens": len(c_list),
            "untrimmed_prompt_tokens": full_n,
            "truncated_tokens": max(0, full_n - len(c_list)),
            "output_tokens": len(o_list),
            "prompt_chars": len(active_txt),
            "temperature": round(float(temperature), 4),
            "top_p": round(float(top_p), 4),
            "max_new_tokens": int(max_new_tokens),
            "messages": [
                {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
                for m in (messages or [])
            ],
            "raw_bpe_prompt": raw_prompt,
            "active_window_text": active_txt,
            "output_text": output_text,
            "scored_options": scored_options or [],
            "prompt_bpe_tokens": [{"id": tid, "text": tok.decode([tid])} for tid in c_list],
            "output_bpe_tokens": [{"id": tid, "text": tok.decode([tid])} for tid in o_list],
        }
        hist = getattr(self, "_context_history", None)
        if hist is None:
            hist = []
            self._context_history = hist
        hist.append(entry)
        if len(hist) > 16:
            del hist[:-16]

    def get_context_inspector(self) -> Dict[str, Any]:
        with self._lock:
            hist = list(getattr(self, "_context_history", []) or [])
            L = int(self.pg.spec.L)
            return {
                "ok": True,
                "model": self._canonical_model_id_unlocked(),
                "persona": "Biggest-Lily" if self.pg.active_param_count() >= 500_000_000 else self.pg.persona_title(),
                "total_parameters": int(self.pg.active_param_count()),
                "context_limit_tokens": L,
                "context_limit_chars_approx": L * 4,
                "call_count": int(getattr(self, "_context_seq", len(hist))),
                "latest": hist[-1] if hist else None,
                "history": list(reversed(hist)),
            }

    def _get_shared_kv_decoder_unlocked(
        self,
        params: Dict[str, np.ndarray],
        L: int,
        canonical_model: str,
        token_ids: Optional[Sequence[int]] = None,
    ) -> BpeSelKVCacheDecoder:
        """Return the best-matching KV-cache slot from a 3-slot zero-copy weight pool (Sam + Twin + Lily never evict each other!)."""
        decs = getattr(self, "_shared_kv_decoders", None)
        if not isinstance(decs, dict):
            decs = {}
            self._shared_kv_decoders = decs
        ckpt_sig = (
            int(getattr(self, "_loaded_hub_round", 0)),
            float(getattr(self, "_override_mtime", 0.0)),
            len(getattr(self, "_edit_anchors", None) or {}),
        )
        prev_sig = getattr(self, "_shared_kv_ckpt_sig", None)
        if prev_sig != ckpt_sig:
            decs.clear()
            self._shared_kv_ckpt_sig = ckpt_sig
        slots = decs.get(canonical_model)
        if not isinstance(slots, list) or not slots or slots[0].max_seq < L:
            root_dec = BpeSelKVCacheDecoder(params, max_seq=L, dtype=np.float32)
            slots = [root_dec, root_dec.clone_kv_slot_sharing_weights(), root_dec.clone_kv_slot_sharing_weights()]
            decs[canonical_model] = slots
        else:
            slots[0].sync_readout_weights(params)
            for sl in slots[1:]:
                sl.Wo_out = slots[0].Wo_out
                sl.W2 = slots[0].W2
        sv_now = self._current_somatic_layer0_vec_unlocked(slots[0].dm)
        for sl in slots:
            sl.set_somatic_bias(sv_now)
        if token_ids is not None:
            best_slot = max(slots, key=lambda sl: (sl.prefix_match_len(token_ids), -int(sl._cached_ids.shape[0])))
            return best_slot
        return slots[0]

    def score_options(
        self,
        prompt_text: str,
        options: Sequence[str],
        *,
        requested_model: str = "biggest-lily-943m",
        temperature: float = 0.68,
    ) -> Dict[str, Any]:
        """Prefill `prompt_text` once and score/sample candidate continuations via shared-prefix KV cache."""
        clean_opts = [str(o) for o in options if str(o).strip()]
        if not clean_opts:
            return {"ok": False, "best_option": "", "best_index": -1, "scores": []}
        with self._lock:
            self._refresh_anchors_if_reloaded_unlocked()
            params, L, canonical_model = self._select_params_and_limit(requested_model)
            tok = self.pg.tokenizer
            if canonical_model.startswith(("biggest-lily", "bigger-lily", "big-lily")):
                now_p = time.time()
                if self._last_nf is None or (now_p - float(getattr(self, "_last_probe_ts", 0.0)) >= 0.45):
                    self._capture_probe_unlocked(prompt_text)
                    self._last_probe_ts = now_p

            p_ids = list(tok.encode(prompt_text))
            opt_ids = [list(tok.encode(" " + o.lstrip()))[:12] for o in clean_opts]
            max_opt = max((len(ids) for ids in opt_ids), default=1)
            L_use = min(L, max(48, len(p_ids) + max_opt + 4))
            max_p_keep = L_use - max_opt - 2
            if getattr(self, "_auto_sleep_enabled", True) and len(p_ids) > max_p_keep:
                ev_slice = tok.decode(p_ids[: len(p_ids) - max_p_keep])
                self._consolidate_evicted_text_unlocked(ev_slice, reason="score_options_window_slide")
            p_trim = p_ids[-max_p_keep:] or [0]

            dec = self._get_shared_kv_decoder_unlocked(params, L, canonical_model, p_trim)
            root_logits = np.asarray(dec.prefill_cached(p_trim), dtype=np.float64)
            root_pos = int(dec.pos)
            root_k = [kc[:, :root_pos, :].copy() for kc in dec.k_cache]
            root_v = [vc[:, :root_pos, :].copy() for vc in dec.v_cache]

            def _log_softmax(row: np.ndarray) -> np.ndarray:
                m = float(np.max(row))
                return row - (m + float(np.log(np.sum(np.exp(row - m)))))

            root_lp = _log_softmax(root_logits)
            # Prefix-trie cache: tuple(prefix_token_ids) -> (log_probs_after_prefix, k_slices, v_slices)
            trie_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]] = {
                (): (root_lp, root_k, root_v)
            }

            scores: List[float] = []
            for c_ids in opt_ids:
                if not c_ids:
                    scores.append(-1e30)
                    continue
                ll = float(root_lp[c_ids[0]])
                for depth_idx in range(1, len(c_ids)):
                    pref = tuple(c_ids[:depth_idx])
                    if pref not in trie_cache:
                        parent_pref = pref[:-1]
                        _, pk, pv = trie_cache[parent_pref]
                        p_len = root_pos + len(parent_pref)
                        dec.pos = p_len
                        for li in range(dec.nl):
                            dec.k_cache[li][:, :p_len, :] = pk[li]
                            dec.v_cache[li][:, :p_len, :] = pv[li]
                        nxt_lg = np.asarray(dec.step_token(int(pref[-1])), dtype=np.float64)
                        new_len = int(dec.pos)
                        trie_cache[pref] = (
                            _log_softmax(nxt_lg),
                            [kc[:, :new_len, :].copy() for kc in dec.k_cache],
                            [vc[:, :new_len, :].copy() for vc in dec.v_cache],
                        )
                    lp_vec, _, _ = trie_cache[pref]
                    ll += float(lp_vec[c_ids[depth_idx]])
                scores.append(ll / float(len(c_ids)))
            # Restore prompt prefix K/V after trie scratch mutations
            for li in range(dec.nl):
                dec.k_cache[li][:, :root_pos, :] = root_k[li]
                dec.v_cache[li][:, :root_pos, :] = root_v[li]
            dec._cached_ids = np.asarray(p_trim, dtype=np.int64).copy()

            arr_sc = np.asarray(scores, dtype=np.float64)
            # Apply anti-repeat penalty to options recently picked across turns so she doesn't lock onto 1 static move!
            recent_opts = list(getattr(self, "_recent_scored_picks", []) or [])
            ov_opt = getattr(self, "_temperature_override", None)
            eff_opt_temp = float(temperature if ov_opt is None else ov_opt)
            adj_sc = arr_sc.copy()
            if eff_opt_temp > 1e-4 and len(clean_opts) > 1:
                for idx_o, opt_txt in enumerate(clean_opts):
                    rep_cnt = sum(1 for prev_o in recent_opts[-5:] if prev_o == opt_txt)
                    if rep_cnt > 0:
                        adj_sc[idx_o] -= 0.48 * rep_cnt
                scaled = (adj_sc - np.max(adj_sc)) / max(0.08, eff_opt_temp)
                probs_o = np.exp(np.clip(scaled, -40.0, 0.0))
                probs_o /= np.sum(probs_o)
                # Top-p 0.90 nucleus filter so implausible garbage options stay masked out while strong options vary!
                order_o = np.argsort(-probs_o)
                csum_o = np.cumsum(probs_o[order_o])
                cut_o = max(1, int(np.searchsorted(csum_o, 0.90)) + 1)
                mask_o = np.zeros_like(probs_o)
                mask_o[order_o[:cut_o]] = probs_o[order_o[:cut_o]]
                probs_o = mask_o / np.sum(mask_o)
                best_idx = int(np.random.default_rng().choice(len(clean_opts), p=probs_o))
            else:
                best_idx = int(np.argmax(arr_sc))
            recent_opts.append(clean_opts[best_idx])
            self._recent_scored_picks = recent_opts[-10:]
            self._last_gen_ids = opt_ids[best_idx]
            ranked_opts = [
                {
                    "index": i,
                    "option": clean_opts[i],
                    "logprob": round(float(scores[i]), 5),
                    "tokens": len(opt_ids[i]),
                    "picked": i == best_idx,
                }
                for i in range(len(clean_opts))
            ]
            self._record_context_snapshot_unlocked(
                kind="score_options",
                model=canonical_model,
                context_limit=L,
                tight_kv=L_use,
                raw_prompt=prompt_text,
                ctx_ids=p_trim,
                out_ids=opt_ids[best_idx],
                messages=[{"role": "user", "content": prompt_text}],
                output_text=clean_opts[best_idx],
                temperature=0.0,
                top_p=1.0,
                max_new_tokens=max_opt,
                scored_options=ranked_opts,
                untrimmed_count=len(p_ids),
            )
            return {
                "ok": True,
                "model": canonical_model,
                "best_option": clean_opts[best_idx],
                "best_index": best_idx,
                "scores": [round(float(s), 5) for s in scores],
            }

    def generate_tokens(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        requested_model: str = "bigger-lily-202m",
        max_new_tokens: int = 160,
        temperature: float = 0.40,
        top_p: float = 0.90,
        rep_penalty: float = 1.18,
    ) -> Tuple[str, int, Iterable[str]]:
        """Prefill and stream decoded BPE pieces under the engine lock."""
        with self._lock:
            self._refresh_anchors_if_reloaded_unlocked()
            params, L, canonical_model = self._select_params_and_limit(requested_model)
            cap_new = max(16, min(int(max_new_tokens or 160), min(224, max(128, int(L * 0.45)))))
            prompt_str, evicted_msg_text = _format_kindera_messages_with_eviction(
                messages,
                self.pg.tokenizer.encode,
                context_limit=L,
                reserve_new_tokens=cap_new,
            )
            tok = self.pg.tokenizer
            all_prompt_ids = tok.encode(prompt_str)
            evicted_msg_tok_n = len(tok.encode(evicted_msg_text)) if evicted_msg_text else 0
            last_user_txt = ""
            for m in reversed(messages):
                if str(m.get("role", "")) == "user":
                    last_user_txt = str(m.get("content", "") or "")
                    break

            is_auto_game_prompt = bool(
                re.search(
                    r"\[(Offer|Door|Exhibit|Fact|Answer note)|\b(Referee note:|Say one short|Hand and Brain|Four doors|Courtroom trial|Detective case|Game Theory)\b",
                    last_user_txt,
                    flags=re.I,
                )
            )
            max_ctx_keep = L - cap_new - 2
            extra_evicted = ""
            if len(all_prompt_ids) > max_ctx_keep:
                extra_evicted = tok.decode(all_prompt_ids[: len(all_prompt_ids) - max_ctx_keep])
                # Preserve initial persona / few-shot header (~160 tokens) so sliding windows don't chop mid-word without context!
                keep_head = min(160, max_ctx_keep // 4)
                keep_tail = max_ctx_keep - keep_head
                ctx_ids = list(all_prompt_ids[:keep_head]) + list(all_prompt_ids[-keep_tail:])
            else:
                ctx_ids = list(all_prompt_ids)

            combined_evicted = f"{evicted_msg_text}\n{extra_evicted}".strip()
            if getattr(self, "_auto_sleep_enabled", True) and combined_evicted and not is_auto_game_prompt:
                import hashlib as _hl
                ev_hash = _hl.md5(combined_evicted.encode("utf-8", errors="ignore")).hexdigest()
                seen_ev = getattr(self, "_seen_evicted_hashes", None)
                if not isinstance(seen_ev, set):
                    seen_ev = set()
                    self._seen_evicted_hashes = seen_ev
                if ev_hash not in seen_ev:
                    if len(seen_ev) > 256:
                        seen_ev.clear()
                    seen_ev.add(ev_hash)
                    self._consolidate_evicted_text_unlocked(combined_evicted, reason="chat_kv_window_slide")
            if canonical_model.startswith(("biggest-lily", "bigger-lily", "big-lily", "a2-80m", "hyper-lily")) and self._last_nf is None:
                last_turn_probe = prompt_str.strip().split("\n")[-2:]
                self._capture_probe_unlocked("\n".join(last_turn_probe) or prompt_str)
            prompt_tokens = len(ctx_ids)
            tight_seq = min(L, max(64, prompt_tokens + cap_new + 4))

            dec = self._get_shared_kv_decoder_unlocked(params, L, canonical_model, ctx_ids)
            prefill_logits = dec.prefill_cached(ctx_ids)
            prefill_pos = int(dec.pos)
            rng = np.random.default_rng()

            em_mat = np.asarray(params.get("embed0.Em", next(iter(params.values()))), dtype=np.float32)
            stop_words = {
                "the", "and", "for", "you", "are", "with", "that", "this", "what", "who",
                "how", "why", "can", "tell", "about", "your", "have", "from", "like", "just",
            }
            content_words = [
                w for w in re.findall(r"[A-Za-z]{3,}", last_user_txt.lower()) if w not in stop_words
            ]
            q_vec: Optional[np.ndarray] = None
            if content_words and em_mat.ndim == 2:
                q_ids = tok.encode(" " + " ".join(content_words[:16]))
                if q_ids:
                    qv = em_mat[[tid % em_mat.shape[0] for tid in q_ids]].mean(axis=0)
                    qn = float(np.linalg.norm(qv))
                    if qn > 1e-8:
                        q_vec = qv / qn

            is_echo_or_extract = bool(re.search(r"^\s*(repeat after me|word bag\b)", last_user_txt, flags=re.I))
            is_structured_game = is_echo_or_extract or bool(
                re.search(r"\[(Offer|Door|Exhibit|Fact)|\b(Say one short|Hand and Brain|Four doors|Courtroom trial|Detective case)\b", last_user_txt, flags=re.I)
            )
            is_open_chat = (
                temperature > 1e-4
                and len(messages) >= 2
                and not is_structured_game
            )
            eff_rep_penalty = 1.05 if is_echo_or_extract else (1.08 if is_structured_game else rep_penalty)
            # Cross-turn self-repetition guard: collect prior assistant utterances & token bigrams so Lily doesn't repeat herself across turns!
            prior_asst_texts: List[str] = []
            prior_asst_bigrams: Dict[int, Dict[int, int]] = {}
            prior_asst_openers: Dict[int, int] = {}
            if not is_echo_or_extract:
                asst_msgs = [
                    str(m.get("content", "") or "").strip()
                    for m in messages
                    if str(m.get("role", "")) == "assistant" and str(m.get("content", "") or "").strip()
                ]
                for prev_a in asst_msgs[-4:]:
                    low_pa = re.sub(r"\s+", " ", prev_a.lower()).strip()
                    if len(low_pa) >= 6:
                        prior_asst_texts.append(low_pa)
                        for variant_pa in (prev_a, " " + prev_a):
                            pa_ids = list(tok.encode(variant_pa))
                            if pa_ids:
                                prior_asst_openers[int(pa_ids[0])] = prior_asst_openers.get(int(pa_ids[0]), 0) + 1
                            for bi in range(len(pa_ids) - 1):
                                t_a, t_b = int(pa_ids[bi]), int(pa_ids[bi + 1])
                                sub_d = prior_asst_bigrams.setdefault(t_a, {})
                                sub_d[t_b] = sub_d.get(t_b, 0) + 1

            override_t = getattr(self, "_temperature_override", None)
            allow_code_gen = bool(getattr(self, "_corpus_include_code", False))
            binary_ban_ids = getattr(self, "_cached_binary_ban_ids", None)
            if binary_ban_ids is None:
                v_sz_b = int(params["out0.Wo"].shape[0]) if "out0.Wo" in params else 4096
                b_ban: List[int] = []
                for tid_b in range(v_sz_b):
                    try:
                        bs = tok.decode([tid_b])
                    except Exception:
                        b_ban.append(tid_b)
                        continue
                    if (
                        not bs
                        or "\ufffd" in bs
                        or any((ord(ch) < 32 and ch not in ("\n", "\t")) or ord(ch) == 127 for ch in bs)
                    ):
                        b_ban.append(tid_b)
                binary_ban_ids = np.asarray(b_ban, dtype=np.int64)
                self._cached_binary_ban_ids = binary_ban_ids

            code_ban_ids = getattr(self, "_cached_code_ban_ids", None)
            if code_ban_ids is None:
                v_sz = int(params["out0.Wo"].shape[0]) if "out0.Wo" in params else 4096
                ban_list: List[int] = []
                code_sub_re = re.compile(r"(?:`|>>|<<|\{\}|\[\]|::|;\s*$|embed|ffn|posenc|layernorm|SEL\b|compil|stage\s*width|d_model|def\s|function\s|#include)", re.I)
                for tid_chk in range(v_sz):
                    try:
                        p_s = tok.decode([tid_chk])
                    except Exception:
                        continue
                    if any(ch in p_s for ch in ("`", "{", "}", "<", ">", ";", "_", "\\", "@", "|", "~", "^", "\t")) or code_sub_re.search(p_s):
                        ban_list.append(tid_chk)
                code_ban_ids = np.asarray(ban_list, dtype=np.int64)
                self._cached_code_ban_ids = code_ban_ids

            lex_cache = getattr(self, "_cached_bpe_lexicon_guards", None)
            if lex_cache is None:
                v_sz_l = int(params["out0.Wo"].shape[0]) if "out0.Wo" in params else 4096
                words_set: set[str] = {
                    "i", "a", "ok", "hi", "oh", "ah", "no", "so", "to", "go", "do", "we", "me", "my",
                    "he", "be", "up", "in", "on", "at", "it", "is", "as", "or", "by", "of", "an", "am",
                    "if", "us", "yes", "hey", "bye", "yay", "hmm", "mom", "dad", "sam", "lily", "james",
                    "nana", "rose", "zork", "okay", "yeah", "nope", "goodbye", "hello",
                }
                for dp in ("/usr/share/dict/words", "/usr/share/dict/connectives"):
                    if os.path.isfile(dp):
                        try:
                            with open(dp, "r", encoding="utf-8", errors="ignore") as fh:
                                for ln_w in fh:
                                    w_c = ln_w.strip().lower()
                                    if w_c:
                                        words_set.add(w_c)
                        except Exception:
                            pass
                faker_p = REPO_ROOT.parent / "kindera" / "src" / "games" / "faker-names.txt"
                supp_p = REPO_ROOT.parent / "kindera" / "src" / "games" / "supplemental-dictionary.txt"
                for extra_p in (faker_p, supp_p):
                    if extra_p.is_file():
                        try:
                            for ln_e in extra_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                                w_e = ln_e.strip().lower()
                                if w_e and not w_e.startswith("#"):
                                    words_set.add(w_e)
                        except Exception:
                            pass
                prefixes_set: set[str] = set()
                for w_item in words_set:
                    if len(w_item) >= 3 and w_item.isalpha():
                        for k_i in range(1, min(len(w_item), 14)):
                            prefixes_set.add(w_item[:k_i])
                bad_openers: List[int] = []
                word_boundary_ids: List[int] = []
                tok_str_table: List[str] = []
                for tid_l in range(v_sz_l):
                    try:
                        ts = tok.decode([tid_l])
                    except Exception:
                        ts = ""
                    tok_str_table.append(ts)
                    if ts and (ts[0] in (" ", "\n", '"', ".", ",", "!", "?", ";", ":")):
                        word_boundary_ids.append(tid_l)
                    stripped = ts.lstrip(" ")
                    m_lead = re.match(r"^([A-Za-z]+)", stripped)
                    if m_lead:
                        lead_w = m_lead.group(1).lower()
                        # If token starts with lowercase letters without a leading space (mid-word suffix like 'drobe', 'aghet', 'uddenly')
                        # or is neither a valid word nor a valid English word prefix, block it as an utterance opener!
                        is_complete_tok = len(m_lead.group(1)) < len(stripped) and stripped[len(m_lead.group(1))] != "'"
                        if (is_complete_tok and lead_w not in words_set) or (not is_complete_tok and lead_w not in words_set and lead_w not in prefixes_set):
                            bad_openers.append(tid_l)
                        elif not ts.startswith(" ") and ts[0].islower() and lead_w not in words_set:
                            bad_openers.append(tid_l)
                lex_cache = (
                    words_set,
                    prefixes_set,
                    np.asarray(bad_openers, dtype=np.int64),
                    np.asarray(word_boundary_ids, dtype=np.int64),
                    tok_str_table,
                )
                self._cached_bpe_lexicon_guards = lex_cache
            dict_words_set, dict_prefixes_set, bad_opener_arr, word_boundary_arr, _ = lex_cache

            prem_stop_arr = getattr(self, "_cached_premature_stop_arr", None)
            if prem_stop_arr is None:
                v_sz_s = int(params["out0.Wo"].shape[0]) if "out0.Wo" in params else 4096
                ps_list: List[int] = []
                for tid_s in range(v_sz_s):
                    try:
                        ds = tok.decode([tid_s])
                    except Exception:
                        continue
                    if ("\n" in ds or '"' in ds) and not re.search(r"[A-Za-z0-9]", ds):
                        ps_list.append(tid_s)
                prem_stop_arr = np.asarray(ps_list, dtype=np.int64)
                self._cached_premature_stop_arr = prem_stop_arr

            eff_temp = (
                0.0
                if (is_echo_or_extract or temperature <= 1e-4)
                else float(temperature if override_t is None else override_t)
            )
            temps = (
                [0.0]
                if eff_temp <= 1e-4
                else (
                    [max(0.20, eff_temp * 0.60), min(0.42, eff_temp), min(0.56, max(0.48, eff_temp * 1.10))]
                    if (is_open_chat or prior_asst_texts or eff_temp >= 0.45)
                    else [min(0.42, eff_temp)]
                )
            )
            step_budget = cap_new

            best_score = -1e9
            best_pieces: List[str] = []
            best_gen_ids: List[int] = []
            best_has_words = False

            for cand_temp in temps:
                dec.pos = prefill_pos
                logits = prefill_logits
                # NEVER seed `seen` with `ctx_ids`! Penalizing `ctx_ids` actively forbade Lily from repeating words in the prompt!
                seen: List[int] = []
                gen_ids: List[int] = []
                pieces: List[str] = []
                first_piece = True
                has_spoken_alnum = False
                logprob_sum = 0.0
                sent_endings = 0

                for _ in range(step_budget):
                    if dec.pos >= tight_seq:
                        break
                    lg = np.asarray(logits, dtype=np.float64).copy()
                    if binary_ban_ids.size > 0:
                        lg[binary_ban_ids] -= 25.0
                    if not allow_code_gen and code_ban_ids.size > 0:
                        lg[code_ban_ids] -= 11.0
                    # Anti-silence pre-speech guard: strongly inhibit premature quote/newline stop tokens until >=1 word character is emitted!
                    if not has_spoken_alnum:
                        if prem_stop_arr.size > 0:
                            lg[prem_stop_arr] -= 6.5
                        if bad_opener_arr.size > 0:
                            lg[bad_opener_arr] -= 12.0
                    elif pieces:
                        # Prevent chopping incomplete BPE word prefixes ('banan', 'lollip', 'underst') with a premature space/stop!
                        joined_so_far = "".join(pieces)
                        m_tail_w = re.search(r"([A-Za-z']+)$", joined_so_far)
                        if m_tail_w:
                            cur_stem = m_tail_w.group(1).strip("'").lower()
                            if (
                                len(cur_stem) >= 2
                                and cur_stem.isalpha()
                                and cur_stem not in dict_words_set
                                and not (cur_stem.endswith("s") and cur_stem[:-1] in dict_words_set)
                                and not (cur_stem.endswith("ed") and (cur_stem[:-2] in dict_words_set or cur_stem[:-1] in dict_words_set))
                                and not (cur_stem.endswith("ing") and (cur_stem[:-3] in dict_words_set or (cur_stem[:-3] + "e") in dict_words_set))
                                and cur_stem in dict_prefixes_set
                            ):
                                lg[word_boundary_arr] -= 10.5
                    if eff_rep_penalty > 1.0 and seen:
                        recent = seen[-32:]
                        for tid in set(recent):
                            cnt = min(6, recent.count(tid))
                            pen = eff_rep_penalty ** cnt
                            lg[tid] = (lg[tid] / pen) if lg[tid] > 0 else (lg[tid] * pen)
                    if not gen_ids and prior_asst_openers and cand_temp >= 0.40:
                        for op_tid, op_cnt in prior_asst_openers.items():
                            op_pen = 1.32 ** min(4, op_cnt)
                            lg[op_tid] = (lg[op_tid] / op_pen) if lg[op_tid] > 0 else (lg[op_tid] * op_pen)
                    if gen_ids and prior_asst_bigrams:
                        nxt_counts = prior_asst_bigrams.get(gen_ids[-1])
                        if nxt_counts:
                            for n_tid, b_cnt in nxt_counts.items():
                                b_pen = 1.48 ** min(4, b_cnt)
                                lg[n_tid] = (lg[n_tid] / b_pen) if lg[n_tid] > 0 else (lg[n_tid] * b_pen)
                    base_probs = np.exp(lg - np.max(lg))
                    base_probs /= np.sum(base_probs)
                    if cand_temp <= 1e-4:
                        nxt = int(np.argmax(lg))
                    else:
                        scaled = (lg - np.max(lg)) / float(cand_temp)
                        probs = np.exp(scaled)
                        probs /= np.sum(probs)
                        if 0.0 < top_p < 1.0:
                            order = np.argsort(-probs)
                            csum = np.cumsum(probs[order])
                            cut = int(np.searchsorted(csum, top_p)) + 1
                            mask = np.zeros_like(probs)
                            mask[order[:cut]] = probs[order[:cut]]
                            probs = mask / np.sum(mask)
                        nxt = int(rng.choice(len(probs), p=probs))
                    logprob_sum += float(np.log(max(1e-12, float(base_probs[nxt]))))
                    seen.append(nxt)
                    gen_ids.append(nxt)
                    piece = tok.decode([nxt])
                    if first_piece:
                        piece = piece.lstrip(" ")
                        first_piece = False
                    if "\n" in piece or '"' in piece:
                        cut_p = piece.split("\n", 1)[0].split('"', 1)[0]
                        if cut_p.endswith(","):
                            cut_p = cut_p[:-1] + "."
                        if cut_p:
                            pieces.append(cut_p)
                        break
                    if piece:
                        pieces.append(piece)
                        if not has_spoken_alnum and re.search(r"[A-Za-z0-9]", piece):
                            has_spoken_alnum = True
                        if any(ch in piece for ch in (".", "!", "?")):
                            sent_endings += sum(piece.count(ch) for ch in (".", "!", "?"))
                            if (is_echo_or_extract and sent_endings >= 1) or (is_open_chat and sent_endings >= 4):
                                break
                    if dec.pos < tight_seq:
                        logits = dec.step_token(nxt)

                cand_txt = "".join(pieces).strip()
                low_c = cand_txt.lower()
                mean_lp = logprob_sum / float(max(1, len(gen_ids)))
                sim_bonus = 0.0
                if q_vec is not None and gen_ids and em_mat.ndim == 2:
                    cv = em_mat[[tid % em_mat.shape[0] for tid in gen_ids]].mean(axis=0)
                    cn = float(np.linalg.norm(cv))
                    if cn > 1e-8:
                        # Gentle topic-relevance tie-breaker (0.18 instead of 1.45 so high-temp parroting never overrides trained ToM likelihood!)
                        sim_bonus = 0.18 * float(np.dot(q_vec, cv / cn))
                dyadic_bonus = 0.35 if re.search(r"\b(i|my|me|we|you|your)\b", low_c) else 0.0
                storybook_pen = (
                    2.6
                    if re.search(
                        r"\b(once upon a time|one day,|lily walked|lily went|lily saw|her mom|mom said|said lily)\b",
                        low_c,
                    )
                    else 0.0
                )
                melodrama_boilerplate_pen = (
                    4.8
                    if re.search(
                        r"(why are you crying|who are you and why|what's the matter with you|what is the matter with you|sure,\s*here(?:'s| is)\b|i'm sorry,\s*but i\b|provide more context|not ethical for me|beg your pardon)",
                        low_c,
                    )
                    else 0.0
                )
                cand_has_words = bool(re.search(r"[A-Za-z0-9]", cand_txt))
                len_pen = 22.0 if not cand_has_words else (0.8 if len(cand_txt) < 6 else 0.0)
                cross_turn_rep_pen = 0.0
                if prior_asst_texts and low_c:
                    import difflib as _dl
                    norm_c = re.sub(r"[^a-z0-9\s]", "", low_c).strip()
                    words_c = norm_c.split()
                    for prev_pa in prior_asst_texts:
                        norm_pa = re.sub(r"[^a-z0-9\s]", "", prev_pa).strip()
                        words_pa = norm_pa.split()
                        if norm_c and norm_pa:
                            ratio = _dl.SequenceMatcher(None, norm_c, norm_pa).ratio()
                            if ratio >= 0.56:
                                cross_turn_rep_pen += 4.5 * ratio
                            if len(words_c) >= 4 and len(words_pa) >= 4 and words_c[:4] == words_pa[:4]:
                                cross_turn_rep_pen += 3.8
                code_drift_pen = (
                    6.5
                    if (not allow_code_gen and (self._looks_like_code_passage(cand_txt) or re.search(r"\b(sel|compile|compiles|pipeline|width|widths|embed|ffn)\b", low_c)))
                    else 0.0
                )
                oov_cand_pen = 0.0
                for cw_m in re.findall(r"[A-Za-z]{2,}", low_c):
                    if (
                        cw_m not in dict_words_set
                        and not (cw_m.endswith("s") and cw_m[:-1] in dict_words_set)
                        and not (cw_m.endswith("ed") and (cw_m[:-2] in dict_words_set or cw_m[:-1] in dict_words_set))
                        and not (cw_m.endswith("ing") and (cw_m[:-3] in dict_words_set or (cw_m[:-3] + "e") in dict_words_set))
                        and not (cw_m.endswith("ly") and cw_m[:-2] in dict_words_set)
                    ):
                        oov_cand_pen += 3.5
                score = mean_lp + sim_bonus + dyadic_bonus - storybook_pen - melodrama_boilerplate_pen - len_pen - cross_turn_rep_pen - code_drift_pen - oov_cand_pen
                if (cand_has_words and not best_has_words) or (cand_has_words == best_has_words and (score > best_score or not best_gen_ids)):
                    best_score = score
                    best_pieces = pieces
                    best_gen_ids = gen_ids
                    best_has_words = cand_has_words

            out_text_joined = "".join(best_pieces)
            if canonical_model.startswith(("biggest-lily", "bigger-lily", "big-lily", "a2-80m", "hyper-lily")):
                # Update live activation & attention maps so `_last_nf` always matches the exact context!
                tail_lines = prompt_str.strip().split("\n")[-2:]
                live_turn_full = (
                    ("\n".join(tail_lines) + out_text_joined + '"').strip()
                    if out_text_joined.strip()
                    else ("\n".join(tail_lines) or prompt_str)
                )
                self._capture_probe_unlocked(live_turn_full)
                self._last_probe_ts = time.time()

            # Record ONLY the active messages that actually fit inside the 2,048-token KV window (excluding already-evicted older turns!)
            kept_msgs_tail: List[Dict[str, Any]] = []
            acc_m_tok = 0
            for m_rev in reversed(list(messages or [])):
                m_txt = str(m_rev.get("content", "") or "")
                m_t = len(tok.encode(m_txt)) + 6
                if kept_msgs_tail and (acc_m_tok + m_t > L):
                    break
                kept_msgs_tail.append(m_rev)
                acc_m_tok += m_t
            kept_msgs_tail.reverse()

            self._last_gen_ids = best_gen_ids
            self._record_context_snapshot_unlocked(
                kind="chat_completions",
                model=canonical_model,
                context_limit=L,
                tight_kv=tight_seq,
                raw_prompt=prompt_str,
                ctx_ids=ctx_ids,
                out_ids=best_gen_ids,
                messages=kept_msgs_tail,
                output_text=out_text_joined,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=cap_new,
                scored_options=None,
                untrimmed_count=len(all_prompt_ids) + evicted_msg_tok_n,
            )
            return canonical_model, prompt_tokens, best_pieces


def make_handler(engine: BigBabyTalkKinderaEngine):
    class KinderaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[kindera-bbt] {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            route = parsed.path
            if route == "/v1/proprioception":
                with engine._lock:
                    self._send_json(200, {"ok": True, "proprio_readout": engine._proprio_snapshot_unlocked()})
                return
            if route == "/v1/world/state":
                qs_w = parse_qs(parsed.query)
                obs = (qs_w.get("observer") or ["lily"])[0].strip() or "lily"
                self._send_json(200, engine.get_world_state(observer=obs))
                return
            if route == "/v1/fast_readout":
                qs_f = parse_qs(parsed.query)
                ph = (qs_f.get("probe") or [""])[0].strip()
                self._send_json(200, engine.get_fast_readout_snapshot(probe_hint=ph))
                return
            if route == "/v1/weights/catalog":
                self._send_json(200, engine.get_weights_catalog())
                return
            if route == "/v1/weights/sparse_network":
                qs_s = parse_qs(parsed.query)
                t_nm = (qs_s.get("name") or [""])[0].strip()
                r_i = int((qs_s.get("r") or ["0"])[0])
                c_i = int((qs_s.get("c") or ["0"])[0])
                sig_f = float((qs_s.get("sigma") or ["2.0"])[0])
                self._send_json(200, engine.extract_sparse_subnetwork(t_nm, r=r_i, c=c_i, min_sigma=sig_f))
                return
            if route == "/v1/weights/concept_probe":
                qs_p = parse_qs(parsed.query)
                p_txt = (qs_p.get("prompt") or ["The golden dragon guarded a glowing lantern by the sea."])[0]
                b_txt = (qs_p.get("baseline") or ["The thing was there today."])[0]
                sig_p = float((qs_p.get("sigma") or ["2.5"])[0])
                contr_p = (qs_p.get("contrastive") or ["1"])[0].lower() not in ("0", "false", "no")
                self._send_json(
                    200,
                    engine.probe_concept_activations(
                        p_txt,
                        baseline_prompt=b_txt,
                        threshold_sigma=sig_p,
                        contrastive=contr_p,
                    ),
                )
                return
            if route == "/v1/weights/slice":
                qs = parse_qs(parsed.query)
                t_name = (qs.get("name") or [""])[0].strip()
                if not t_name:
                    self._send_json(400, {"error": "Missing ?name= query parameter"})
                    return
                try:
                    head_i = int((qs.get("head") or ["-1"])[0])
                    stride_i = int((qs.get("stride") or ["1"])[0])
                    mode_s = (qs.get("mode") or ["w"])[0].strip().lower()
                    plane_s = (qs.get("plane") or ["axial"])[0].strip().lower()
                    coord_i = int((qs.get("coord") or ["-1"])[0])
                    raw_bytes, meta = engine.get_weight_slice_bytes(
                        t_name,
                        head=head_i,
                        stride=stride_i,
                        mode=mode_s,
                        plane=plane_s,
                        coord=coord_i,
                    )
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Tensor-Meta", json.dumps(meta))
                self.send_header("Access-Control-Expose-Headers", "X-Tensor-Meta")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw_bytes)
                self.wfile.flush()
                return
            if route == "/v1/corpora":
                self._send_json(200, engine.get_corpora_catalog())
                return
            if route == "/v1/context":
                self._send_json(200, engine.get_context_inspector())
                return
            if route.startswith("/v1/mech_interp"):
                self._send_json(200, engine.get_mech_interp())
                return
            if route.startswith("/health") or route == "/v1/models":
                info = engine.health()
                if route == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {"id": "biggest-lily-943m", "object": "model", "owned_by": "bigbabytalk"},
                                {"id": "bigger-lily-202m", "object": "model", "owned_by": "bigbabytalk"},
                                {"id": "big-lily-104m", "object": "model", "owned_by": "bigbabytalk"},
                                {"id": "lily-23m", "object": "model", "owned_by": "bigbabytalk"},
                            ],
                        },
                    )
                else:
                    self._send_json(200, info)
                return
            self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if self.path.startswith("/v1/corpora/train_slice"):
                inc_raw = body.get("include_code", None)
                out = engine.train_corpus_time_slice(
                    str(body.get("corpus", "corpus_blended") or "corpus_blended"),
                    slice_ms=float(body.get("slice_ms", 160.0)),
                    max_passages=int(body.get("max_passages", 1)),
                    lr=float(body.get("lr", 1.6e-4)),
                    finalize=bool(body.get("finalize", False)),
                    include_code=bool(inc_raw) if inc_raw is not None else None,
                )
                self._send_json(200, out)
                return

            if self.path.startswith("/v1/corpora/settings"):
                with engine._lock:
                    if "include_code" in body:
                        engine._corpus_include_code = bool(body.get("include_code"))
                    if "temperature" in body:
                        t_in = body.get("temperature")
                        engine._temperature_override = None if t_in is None else float(np.clip(float(t_in), 0.0, 1.50))
                    if "force_cpu" in body:
                        engine._force_cpu = bool(body.get("force_cpu"))
                        os.environ["KINDERA_FORCE_CPU"] = "1" if engine._force_cpu else "0"
                    cur_inc = bool(getattr(engine, "_corpus_include_code", False))
                    cur_fcpu = bool(getattr(engine, "_force_cpu", False))
                    ov_cur = getattr(engine, "_temperature_override", None)
                    cur_temp = 0.72 if ov_cur is None else float(ov_cur)
                self._send_json(200, {
                    "ok": True,
                    "include_code": cur_inc,
                    "temperature": round(cur_temp, 2),
                    "force_cpu": cur_fcpu,
                    "compute_backend": "cpu-numpy-accelerate (forced)" if cur_fcpu else "auto",
                })
                return

            if self.path.startswith("/v1/proprioception/step"):
                out = engine.step_proprioception_pathway(
                    spindle_vector=body.get("spindle_vector") or [],
                    posture=str(body.get("posture", "") or ""),
                )
                self._send_json(200, out)
                return

            if self.path.startswith("/v1/world/step"):
                out = engine.step_world_and_vision(
                    agent=str(body.get("agent", "lily") or "lily"),
                    action=str(body.get("action", "look") or "look"),
                    step_dist=float(body.get("step_dist", 0.82)),
                )
                self._send_json(200, out)
                return

            if self.path.startswith("/v1/vision/frame"):
                out = engine.ingest_dropped_eye_image(str(body.get("image", "") or ""))
                self._send_json(200, out)
                return

            if self.path.startswith("/v1/motor/step"):
                out = engine.step_motor_pathway(
                    cue_text=str(body.get("cue_text", "") or ""),
                    target_gesture=str(body.get("target_gesture", "") or ""),
                    reward=float(body.get("reward", 2.5)),
                )
                self._send_json(200, out)
                return

            if self.path.startswith("/v1/context/flush"):
                out = engine.flush_kv_window(
                    reason=str(body.get("reason", "manual_flush_kv") or "manual_flush_kv"),
                )
                self._send_json(200, out)
                return

            if self.path.startswith("/v1/sleep"):
                out = engine.force_sleep_consolidate(
                    sleep=bool(body.get("sleep", True)),
                    evicted_text=str(body.get("evicted_text", "") or ""),
                    reason=str(body.get("reason", "manual_force_sleep") or "manual_force_sleep"),
                    flush_kv=bool(body.get("flush_kv", False)),
                )
                self._send_json(200, out)
                return

            if self.path.startswith("/v1/weights/paint"):
                try:
                    out = engine.paint_weight_strokes(
                        str(body.get("name", "")).strip(),
                        plane=str(body.get("plane", "axial")),
                        coord=int(body.get("coord", -1)),
                        head=int(body.get("head", -1)),
                        polarity=int(body.get("polarity", 1)),
                        radius_r=int(body.get("radius_r", body.get("radius", 16))),
                        radius_c=int(body.get("radius_c", body.get("radius", 16))),
                        delta=float(body.get("delta", 0.005)),
                        falloff=str(body.get("falloff", "smooth")),
                        points=body.get("points") or [],
                    )
                    self._send_json(200, out)
                except KeyError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if self.path.startswith("/v1/weights/filter"):
                try:
                    out = engine.apply_weight_filter(
                        name=str(body.get("name", "")).strip(),
                        filter_kind=str(body.get("filter", "contrast")),
                        strength=float(body.get("strength", 0.45)),
                        radius=int(body.get("radius", 2)),
                        scope=str(body.get("scope", "tensor")),
                        preserve_norm=bool(body.get("preserve_norm", True)),
                    )
                    self._send_json(200, out)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if self.path.startswith("/v1/weights/concept_probe"):
                try:
                    out = engine.probe_concept_activations(
                        str(body.get("prompt", "") or "The golden dragon guarded a glowing lantern by the sea."),
                        baseline_prompt=str(body.get("baseline_prompt", body.get("baselinePrompt", "The thing was there today.")) or "The thing was there today."),
                        threshold_sigma=float(body.get("threshold_sigma", body.get("thresholdSigma", 2.5))),
                        contrastive=bool(body.get("contrastive", True)),
                        max_per_layer=int(body.get("max_per_layer", body.get("maxPerLayer", 24))),
                    )
                    self._send_json(200, out)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if self.path.startswith("/v1/weights/concept_steer"):
                try:
                    out = engine.steer_concept_circuit(
                        str(body.get("prompt", "") or "The golden dragon guarded a glowing lantern by the sea."),
                        baseline_prompt=str(body.get("baseline_prompt", body.get("baselinePrompt", "The thing was there today.")) or "The thing was there today."),
                        threshold_sigma=float(body.get("threshold_sigma", body.get("thresholdSigma", 2.5))),
                        gain=float(body.get("gain", 0.65)),
                        contrastive=bool(body.get("contrastive", True)),
                        max_neurons_per_layer=int(body.get("max_neurons_per_layer", body.get("maxNeuronsPerLayer", 32))),
                    )
                    self._send_json(200, out)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if self.path.startswith("/v1/weights/revert"):
                out = engine.revert_edited_weights(
                    name=str(body.get("name", "")).strip(),
                    revert_all=bool(body.get("all", False)),
                    reload_checkpoint=bool(body.get("reload_checkpoint", False)),
                )
                self._send_json(200, out)
                return

            if self.path.startswith("/v1/checkpoint/swap"):
                try:
                    out = engine.hot_swap_checkpoint(str(body.get("npz_path", "")).strip())
                    self._send_json(200, out)
                except FileNotFoundError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if self.path.startswith("/v1/mech_interp/impact_tracking"):
                en_raw = body.get("enabled", None)
                out = engine.set_impact_tracking(
                    enabled=bool(en_raw) if en_raw is not None else None,
                    reset_counters=bool(body.get("reset_counters", False)),
                )
                self._send_json(200, out)
                return

            if self.path.startswith("/v1/mech_interp/update"):
                raw_f = body.get("factor", None)
                out = engine.apply_reward_weight_update(
                    reward=float(body.get("reward", 0.0)),
                    action_text=str(body.get("action_text", "")),
                    lr=float(body.get("lr", 3.5e-4)),
                    reset_weights=bool(body.get("reset_weights", False)),
                    target_text=str(body.get("target_text", "")),
                    factor=float(raw_f) if raw_f is not None else None,
                )
                self._send_json(200, out)
                return

            if self.path.startswith("/v1/embeddings"):
                inp = body.get("input", "")
                texts = [inp] if isinstance(inp, str) else [str(x) for x in inp]
                vecs, n_tok = engine.embed(texts)
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"object": "embedding", "index": i, "embedding": v}
                            for i, v in enumerate(vecs)
                        ],
                        "model": "bigger-lily-202m",
                        "usage": {"prompt_tokens": n_tok, "total_tokens": n_tok},
                    },
                )
                return

            if self.path.startswith("/v1/score_options"):
                prompt_s = str(body.get("prompt", ""))
                opts_in = body.get("options") or []
                opts_list = [str(x) for x in opts_in] if isinstance(opts_in, list) else []
                req_m = str(body.get("model", "biggest-lily-943m"))
                opt_t = float(body.get("temperature", 0.68))
                self._send_json(200, engine.score_options(prompt_s, opts_list, requested_model=req_m, temperature=opt_t))
                return

            if not self.path.startswith("/v1/chat/completions"):
                self._send_json(404, {"error": f"Unknown endpoint {self.path}"})
                return

            messages = body.get("messages", [])
            req_model = str(body.get("model", "bigger-lily-202m"))
            stream = bool(body.get("stream", False))
            temp = float(body.get("temperature", 0.72))
            top_p = float(body.get("top_p", 0.90))
            max_tok = int(body.get("max_tokens", 160) or 160)

            model_id, prompt_tok, pieces_iter = engine.generate_tokens(
                messages,
                requested_model=req_model,
                max_new_tokens=max_tok,
                temperature=temp,
                top_p=top_p,
            )
            pieces = list(pieces_iter)
            full_raw = "".join(pieces).strip()
            clean_text, tool_calls = parse_inline_tool_calls(full_raw)
            comp_tok = max(1, len(pieces))
            req_id = f"bbt-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not stream:
                msg_out: Dict[str, Any] = {"role": "assistant", "content": clean_text}
                if tool_calls:
                    msg_out["tool_calls"] = tool_calls
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": msg_out,
                                "finish_reason": "tool_calls" if tool_calls else "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tok,
                            "completion_tokens": comp_tok,
                            "total_tokens": prompt_tok + comp_tok,
                        },
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _emit(chunk: Dict[str, Any]) -> None:
                line = f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

            if tool_calls:
                if clean_text:
                    _emit(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": clean_text}, "finish_reason": None}],
                        }
                    )
                for idx_tc, tc in enumerate(tool_calls):
                    _emit(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": idx_tc,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": tc["function"],
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
            else:
                for p in pieces:
                    _emit(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}],
                        }
                    )

            _emit(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "tool_calls" if tool_calls else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": comp_tok,
                        "total_tokens": prompt_tok + comp_tok,
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return KinderaHandler


class ReuseAddrThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> int:
    ap = argparse.ArgumentParser(description="Local BigBabyTalk HTTP+SSE loopback server for Kindera.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8421)
    ap.add_argument("--bundle", default=str(DEFAULT_BIG_BUNDLE))
    ap.add_argument("--npz", default="", help="Optional override .npz checkpoint (e.g. Biggest-Lily 943.41M)")
    args = ap.parse_args()

    engine = BigBabyTalkKinderaEngine(
        Path(args.bundle),
        override_npz=Path(args.npz) if args.npz.strip() else None,
    )
    info = engine.health()
    print(
        f"[kindera-bbt] Serving {info['persona']} ({info['parameters']/1e6:.2f}M params, "
        f"L={info['context_tokens']} [~{info['context_chars_approx']:,} chars]) on http://{args.host}:{args.port}",
        flush=True,
    )
    server = ReuseAddrThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
