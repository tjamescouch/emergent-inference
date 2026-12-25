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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple
import uuid

import numpy as np

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[1]
for cand_pkg_root in (REPO_ROOT, REPO_ROOT / "src"):
    if (cand_pkg_root / "emergent_inference").is_dir() and str(cand_pkg_root) not in sys.path:
        sys.path.insert(0, str(cand_pkg_root))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from emergent_inference.menagerie import BpeSelKVCacheDecoder  # noqa: E402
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


def format_kindera_messages_to_bpe_prompt(
    messages: Sequence[Dict[str, Any]],
    encode_fn: Callable[[str], Sequence[int]],
    *,
    context_limit: int = 2048,
    reserve_new_tokens: int = 96,
    speaker_name: str = "James",
) -> str:
    """Translate Kindera `[system, user, assistant, tool]` messages into BigBabyTalk native-BPE turns.

    - Strips markdown runtime headers (`role == "system"`) so zero untrained markdown boilerplate
      pollutes her storybook / modern-play / schoolhouse attention heads.
    - Preserves Turn-0 bare opening `"` (`0` persona-name tokens leaked on Turn 0!) and Turn-1+
      pre-quote `Lily said, "` (`stop_on_quote=True`), matching `chat_big_kid.py` 1-to-1.
    - Folds workspace `role == "tool"` results into compact dialogue lines so she can inspect
      file listings, `.sel` snippets, and `check_sel` verdicts inside her native register.
    """
    turns: List[Tuple[str, str, str | None]] = []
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

        if role == "system":
            # Ignore Layer-1/2/3 markdown headers; keep only explicit `[Earlier: ...]` self-notes if present
            if content.startswith("[Earlier:") and len(content) <= 220:
                note = _normalize_chat_utterance(content.strip("[]"))
                turns.append((note, "said", "Okay, I remember."))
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
                turns.append((pending_user, pending_verb, "Let me check that."))
            pending_user = obs
            pending_verb = "said"
        elif role == "assistant":
            clean_a = " ".join(content.replace('"', "'").split())
            if pending_user is not None:
                if clean_a:
                    turns.append((pending_user, pending_verb, clean_a))
                    pending_user = None
            elif clean_a:
                turns.append(("Go on.", "said", clean_a))

    if pending_user is None:
        pending_user = "Hello."
        pending_verb = "said"

    lead_cue = '"' if len(turns) == 0 else 'Lily said, "'
    cur = f'"{pending_user}" {pending_verb} {speaker_name}.\n{lead_cue}'
    budget = max(128, int(context_limit) - int(reserve_new_tokens) - 8)
    used = len(encode_fn(cur))
    kept: List[str] = []
    n_hist = len(turns)
    for rev_i, (pu, pv, pk) in enumerate(reversed(turns)):
        orig_idx = n_hist - 1 - rev_i
        pk_txt = pk or "Okay."
        lily_turn = f'"{pk_txt}" said Lily.\n' if orig_idx == 0 else f'Lily said, "{pk_txt}"\n'
        seg = f'"{pu}" {pv} {speaker_name}.\n{lily_turn}'
        sl = len(encode_fn(seg))
        if used + sl > budget:
            break
        kept.append(seg)
        used += sl
    kept.reverse()
    return "".join(kept) + cur


class BigBabyTalkKinderaEngine:
    """Thread-safe local BigBabyTalk inference engine backing `Kindera`."""

    def __init__(self, bundle_dir: Path = DEFAULT_BIG_BUNDLE) -> None:
        self._lock = threading.Lock()
        self.pg = BigLilyPlayground(bundle_dir)

    def _select_params_and_limit(self, requested_model: str) -> Tuple[Dict[str, np.ndarray], int, str]:
        low = (requested_model or "").strip().lower()
        if low in ("lily-23m", "sam-23m", "lily", "sam") and self.pg.sam_params:
            s_L = int(self.pg.sam_params["posenc0.P"].shape[0])
            return self.pg.sam_params, s_L, "lily-23m"
        return self.pg.params, int(self.pg.spec.L), (
            "bigger-lily-202m" if self.pg.spec.L >= 2048 else "big-lily-104m"
        )

    def health(self) -> Dict[str, Any]:
        with self._lock:
            self.pg.maybe_hot_reload(force=False)
            return {
                "status": "ok",
                "provider": "bigbabytalk",
                "persona": self.pg.persona_title(),
                "active_model": "bigger-lily-202m" if self.pg.spec.L >= 2048 else "big-lily-104m",
                "parameters": self.pg.active_param_count(),
                "context_tokens": int(self.pg.spec.L),
                "context_chars_approx": int(self.pg.spec.L * 4),
                "layers": int(self.pg.spec.NL),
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

    def generate_tokens(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        requested_model: str = "bigger-lily-202m",
        max_new_tokens: int = 80,
        temperature: float = 0.40,
        top_p: float = 0.90,
        rep_penalty: float = 1.18,
    ) -> Tuple[str, int, Iterable[str]]:
        """Prefill and stream decoded BPE pieces under the engine lock."""
        with self._lock:
            self.pg.maybe_hot_reload(force=False)
            params, L, canonical_model = self._select_params_and_limit(requested_model)
            cap_new = max(16, min(int(max_new_tokens or 80), min(128, L // 3)))
            prompt_str = format_kindera_messages_to_bpe_prompt(
                messages,
                self.pg.tokenizer.encode,
                context_limit=L,
                reserve_new_tokens=cap_new,
            )
            tok = self.pg.tokenizer
            ctx_ids = tok.encode(prompt_str)[-(L - cap_new - 2) :]
            prompt_tokens = len(ctx_ids)

            dec = BpeSelKVCacheDecoder(params, max_seq=L, dtype=np.float32)
            logits = dec.prefill(ctx_ids)
            seen: List[int] = list(ctx_ids)
            rng = np.random.default_rng()
            pieces: List[str] = []
            first_piece = True

            for _ in range(cap_new):
                if dec.pos >= L:
                    break
                lg = np.asarray(logits, dtype=np.float64).copy()
                if rep_penalty > 1.0:
                    recent = seen[-64:]
                    for tid in set(recent):
                        cnt = min(6, recent.count(tid))
                        pen = rep_penalty ** cnt
                        lg[tid] = (lg[tid] / pen) if lg[tid] > 0 else (lg[tid] * pen)
                if temperature <= 1e-4:
                    nxt = int(np.argmax(lg))
                else:
                    scaled = (lg - np.max(lg)) / float(temperature)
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
                seen.append(nxt)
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
                if dec.pos < L:
                    logits = dec.step_token(nxt)

            return canonical_model, prompt_tokens, pieces


def make_handler(engine: BigBabyTalkKinderaEngine):
    class KinderaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[kindera-bbt] {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/health") or self.path == "/v1/models":
                info = engine.health()
                if self.path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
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

            if not self.path.startswith("/v1/chat/completions"):
                self._send_json(404, {"error": f"Unknown endpoint {self.path}"})
                return

            messages = body.get("messages", [])
            req_model = str(body.get("model", "bigger-lily-202m"))
            stream = bool(body.get("stream", False))
            temp = float(body.get("temperature", 0.40))
            top_p = float(body.get("top_p", 0.90))
            max_tok = int(body.get("max_tokens", 80) or 80)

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


def main() -> int:
    ap = argparse.ArgumentParser(description="Local BigBabyTalk HTTP+SSE loopback server for Kindera.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8421)
    ap.add_argument("--bundle", default=str(DEFAULT_BIG_BUNDLE))
    args = ap.parse_args()

    engine = BigBabyTalkKinderaEngine(Path(args.bundle))
    info = engine.health()
    print(
        f"[kindera-bbt] Serving {info['persona']} ({info['parameters']/1e6:.2f}M params, "
        f"L={info['context_tokens']} [~{info['context_chars_approx']:,} chars]) on http://{args.host}:{args.port}",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
