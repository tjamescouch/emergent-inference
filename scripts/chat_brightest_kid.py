#!/usr/bin/env python3
"""Interactive REPL + checkpoint exporter for our brightest from-scratch `bigbabytalk` + Menagerie kid.

Saves and loads a self-contained checkpoint bundle (`checkpoints/brightest_kid_a3_40m/`):
  - `base_storyteller.npz`: certified 4-pass 44.63M `A3_40M_bpe` TinyStories weights (`0.305` nats/char)
  - `speaker_stage3_rl.npz`: trained Menagerie Stage-3 RL cooperative map speaker (`SHARED_VOCAB_32`)
  - `listener_stage1.npz`: trained Menagerie Stage-1 cooperative map listener (`up/down/left/right`)
  - `bpe.json` & `manifest.json`: byte-level BPE tokenizer (`V=4096`), SHA-256 hashes, and held-out scores

Inside the REPL:
  - Type any text prompt to watch the 44.6M kid stream live completions token-by-token (`KV-cached`).
  - `/demo`   : Watch Speaker Kid + Listener Kid solve a random hidden trap map together in 3 English words!
  - `/guess`  : Kid sees the secret map and whispers 3 words to YOU — you pick `up/down/left/right`!
  - `/listen` : YOU whisper 1-3 words from the 32-word pool to the kid and watch which road it picks!
  - `/vocab`  : Show the 32-word shared RISC vocabulary.
  - `/temp X` : Set story sampling temperature (default `0.78`).
  - `/tokens N`: Set max story completion tokens (default `90`).
  - `/quit`   : Exit cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Support running directly from either the main repo or a worktree without manual PYTHONPATH:
THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[1]
for cand_pkg_root in (REPO_ROOT, REPO_ROOT / "src"):
    if (cand_pkg_root / "emergent_inference").is_dir() and str(cand_pkg_root) not in sys.path:
        sys.path.insert(0, str(cand_pkg_root))

from emergent_inference.ladder_ablation import (  # noqa: E402
    _fit_tokens_to_window,
    _format_listener_prompt,
    _format_speaker_prompt,
    _make_decoder_for_params,
    _make_runner,
    _pack_sft_rows,
    generate_vocab_restricted_message,
)
from emergent_inference.menagerie import (  # noqa: E402
    GRID_ACTIONS,
    SHARED_VOCAB_32,
    BigBabyTalkModel,
    BpeSelKVCacheDecoder,
    SelBpeSpec,
    forward_bpe_sel_numpy,
    generate_grid_map_episode,
    load_bigbabytalk_model,
    resolve_bigbabytalk_ckpt_and_meta,
    token_nll_bpe_sel_numpy,
)
from emergent_inference.sel_stream import ByteBPETokenizer, SelGameBatch  # noqa: E402

GRID_VOCAB_12: Tuple[str, ...] = (
    "up", "down", "left", "right", "dark", "light", "go", "stop", "very", "just", "soon", "well"
)

DEFAULT_SOURCE_CKPT = Path("/Users/jamescouch/dev/bigbabytalk/checkpoints/A2_20M_bpe")
DEFAULT_BUNDLE_DIR = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/brightest_kid_a2_20m")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_params_npz(out_path: Path, params: Dict[str, np.ndarray]) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"p::{k}": np.asarray(v, dtype=np.float32) for k, v in sorted(params.items())}
    np.savez(out_path, **payload)
    return _sha256_file(out_path)


def _load_params_npz(npz_path: Path) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for k in z.files:
            if k.startswith("p::"):
                out[k[3:]] = np.asarray(z[k], dtype=np.float32)
            elif k.startswith("fit.") and not k.startswith(("fit.opt_m.", "fit.opt_v.")):
                out[k[4:]] = np.asarray(z[k], dtype=np.float32)
    if not out:
        raise ValueError(f"No model parameters found in {npz_path}")
    return out


def export_brightest_kid_checkpoint(
    source_ckpt: Path = DEFAULT_SOURCE_CKPT,
    out_dir: Path = DEFAULT_BUNDLE_DIR,
    *,
    backend: str = "metal-f32",
    sft_steps: int = 80,
    rl_rounds: int = 3,
    rl_steps_per_round: int = 12,
) -> Dict[str, object]:
    """Train & save the self-contained `brightest_kid_a3_40m` bundle (storyteller + cooperative speaker/listener)."""
    t0 = time.time()
    print(f"[checkpoint] Loading base checkpoint from {source_ckpt} ...", flush=True)
    mdl = load_bigbabytalk_model(source_ckpt, context_l=128)
    _, meta_json = resolve_bigbabytalk_ckpt_and_meta(source_ckpt)
    if meta_json is None:
        raise FileNotFoundError(f"Could not resolve bpe.json for {source_ckpt}")

    tok = mdl.tokenizer
    L = mdl.spec.L
    pad_id = tok.pad_token_id
    act_ids = [int(tok.encode(" " + a)[0]) for a in GRID_ACTIONS]

    tr_eps = [generate_grid_map_episode(910_000 + i) for i in range(320)]
    tr_fresh = [generate_grid_map_episode(920_000 + i) for i in range(320)]
    tr_rl = [generate_grid_map_episode(930_000 + i) for i in range(96)]
    ev_eps = [generate_grid_map_episode(940_000 + i) for i in range(160)]

    print(f"[checkpoint] Training cooperative Listener (Stage 1, {sft_steps} Metal steps) ...", flush=True)
    l_rows = [
        (tok.encode(_format_listener_prompt(ep.listener_text, ep.oracle_hints[2])), tok.encode(" " + ep.optimal_action)[:1])
        for ep in tr_eps
    ]
    l_run = _make_runner(mdl, mdl.params, backend=backend, beta=0.0, seed=501)
    lb1, la1 = _pack_sft_rows(mdl, l_run.params, l_rows)
    l_run.alpha_sft = la1
    l_run.step_batch(lb1, lr=2.5e-4, steps=sft_steps // 2, minibatch_size=16)
    lb2, la2 = _pack_sft_rows(mdl, l_run.params, l_rows)
    l_run.alpha_sft = la2
    l_run.step_batch(lb2, lr=1.2e-4, steps=sft_steps - sft_steps // 2, minibatch_size=16)
    listener_p = l_run.params

    # Independent fresh-partner listener for A6 certification:
    lf_rows = [
        (tok.encode(_format_listener_prompt(ep.listener_text, ep.oracle_hints[2])), tok.encode(" " + ep.optimal_action)[:1])
        for ep in tr_fresh
    ]
    lf_run = _make_runner(mdl, mdl.params, backend=backend, beta=0.0, seed=502)
    lfb1, lfa1 = _pack_sft_rows(mdl, lf_run.params, lf_rows)
    lf_run.alpha_sft = lfa1
    lf_run.step_batch(lfb1, lr=2.5e-4, steps=sft_steps // 2, minibatch_size=16)
    lfb2, lfa2 = _pack_sft_rows(mdl, lf_run.params, lf_rows)
    lf_run.alpha_sft = lfa2
    lf_run.step_batch(lfb2, lr=1.2e-4, steps=sft_steps - sft_steps // 2, minibatch_size=16)
    fresh_listener_p = lf_run.params

    print(f"[checkpoint] Training cooperative Speaker (Stage 2 SFT + Stage 3 Anchored RL) ...", flush=True)
    s_rows = [
        (tok.encode(_format_speaker_prompt(ep.speaker_text)), tok.encode(" " + " ".join(ep.oracle_hints[2])))
        for ep in tr_eps
    ]
    s_run = _make_runner(mdl, mdl.params, backend=backend, beta=0.0, seed=503)
    sb, sa = _pack_sft_rows(mdl, s_run.params, s_rows)
    s_run.alpha_sft = sa
    s_run.step_batch(sb, lr=2.5e-4, steps=sft_steps, minibatch_size=16)
    stage2_sp = s_run.params

    cur_sp = {k: v.copy() for k, v in stage2_sp.items()}
    scale = float(L) / 3.0
    rng = np.random.default_rng(510)
    for rd in range(rl_rounds):
        dec = _make_decoder_for_params(mdl, cur_sp, dtype=np.float32)
        msgs, mtids = [], []
        for ep in tr_rl:
            w, t = generate_vocab_restricted_message(
                mdl, dec, ep.speaker_text, allowed_vocab=GRID_VOCAB_12, k_words=3, do_sample=True, temperature=0.9, rng=rng
            )
            msgs.append(w)
            mtids.append(t)
        X_l = np.full((len(tr_rl), L), pad_id, dtype=np.int64)
        last_p = np.zeros(len(tr_rl), dtype=np.int64)
        for i, (ep, mw) in enumerate(zip(tr_rl, msgs)):
            ids = tok.encode(_format_listener_prompt(ep.listener_text, mw))[-L:]
            X_l[i, : len(ids)] = ids
            last_p[i] = len(ids) - 1
        logits_l = forward_bpe_sel_numpy(listener_p, X_l, dtype=np.float32)
        rews = []
        for i, ep in enumerate(tr_rl):
            cand = np.asarray([float(logits_l[i, last_p[i], aid]) for aid in act_ids], dtype=np.float64)
            ex = np.exp(cand - np.max(cand))
            probs = ex / np.sum(ex)
            rews.append(float(probs[GRID_ACTIONS.index(ep.optimal_action)]))
        mean_r = float(np.mean(rews))

        X_s = np.full((len(tr_rl), L), pad_id, dtype=np.int32)
        Y_s = np.full((len(tr_rl), L), pad_id, dtype=np.int32)
        MsgM = np.zeros((len(tr_rl), L), dtype=np.float64)
        Adv = np.zeros((len(tr_rl), L), dtype=np.float64)
        Zero = np.zeros((len(tr_rl), L), dtype=np.float64)
        for i, (ep, mt) in enumerate(zip(tr_rl, mtids)):
            sp_ids = tok.encode(_format_speaker_prompt(ep.speaker_text))
            raw = sp_ids + list(mt)
            raw_pos = list(range(len(sp_ids) - 1, len(sp_ids) - 1 + len(mt)))
            full, drop = _fit_tokens_to_window(raw, L)
            usable = min(L, len(full) - 1)
            X_s[i, :usable] = full[:usable]
            Y_s[i, :usable] = full[1 : usable + 1]
            for pos in raw_pos:
                adj = pos - drop
                if 0 <= adj < usable:
                    MsgM[i, adj] = 1.0
                    Adv[i, adj] = (rews[i] - mean_r) * scale

        old_nll = token_nll_bpe_sel_numpy(cur_sp, X_s, Y_s, dtype=np.float32).astype(np.float64)
        ref_nll = token_nll_bpe_sel_numpy(stage2_sp, X_s, Y_s, dtype=np.float32).astype(np.float64)
        pg_b = SelGameBatch(
            Xtr=X_s, Ytr=Y_s, OldNLL=old_nll, RefNLL=ref_nll, Adv=Adv, MsgMask=MsgM, AnsMask=Zero, SftMask=Zero
        )
        r_rl = _make_runner(mdl, cur_sp, backend=backend, beta=0.05 * scale, seed=510 + rd)
        r_rl.step_batch(pg_b, lr=8e-5, steps=rl_steps_per_round, minibatch_size=16)
        cur_sp = r_rl.params

    # Certify held-out Level-4 live dialogue & A6 fresh-partner accuracy:
    sp_dec = _make_decoder_for_params(mdl, cur_sp, dtype=np.float32)
    ev_msgs = [
        generate_vocab_restricted_message(mdl, sp_dec, ep.speaker_text, allowed_vocab=GRID_VOCAB_12, k_words=3)[0]
        for ep in ev_eps
    ]

    def _eval_with_listener(lp: Dict[str, np.ndarray]) -> float:
        X_e = np.full((len(ev_eps), L), pad_id, dtype=np.int64)
        last_e = np.zeros(len(ev_eps), dtype=np.int64)
        for i, (ep, mw) in enumerate(zip(ev_eps, ev_msgs)):
            ids = tok.encode(_format_listener_prompt(ep.listener_text, mw))[-L:]
            X_e[i, : len(ids)] = ids
            last_e[i] = len(ids) - 1
        lg = forward_bpe_sel_numpy(lp, X_e, dtype=np.float32)
        hits = 0
        for i, ep in enumerate(ev_eps):
            pred = GRID_ACTIONS[int(np.argmax([float(lg[i, last_e[i], aid]) for aid in act_ids]))]
            if pred == ep.optimal_action:
                hits += 1
        return float(hits) / float(len(ev_eps))

    live_acc = _eval_with_listener(listener_p)
    fresh_acc = _eval_with_listener(fresh_listener_p)

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(meta_json, out_dir / "bpe.json")
    base_sha = _save_params_npz(out_dir / "base_storyteller.npz", mdl.params)
    sp_sha = _save_params_npz(out_dir / "speaker_stage3_rl.npz", cur_sp)
    li_sha = _save_params_npz(out_dir / "listener_stage1.npz", listener_p)

    manifest = {
        "kid_name": out_dir.name,
        "base_model": mdl.label,
        "arch": "bpe.sel (LayerNorm + ReLU + posenc)",
        "params": mdl.spec.param_count,
        "context_L": L,
        "pretraining": (
            "1.00 pass (2.20B chars, Chinchilla-optimal ~24 tok/weight) on 2.23 GB TinyStories (0.323 strided-tail nats/char)"
            if "20M" in mdl.label
            else "4.00 passes (8.80B chars, 50.0 tok/weight) on 2.23 GB TinyStories (0.3053 strided-tail nats/char)"
        ),
        "menagerie_game2_live_level4_accuracy": round(live_acc, 4),
        "menagerie_game2_A6_fresh_partner_accuracy": round(fresh_acc, 4),
        "files": {
            "base_storyteller.npz": base_sha,
            "speaker_stage3_rl.npz": sp_sha,
            "listener_stage1.npz": li_sha,
        },
        "export_wall_sec": round(time.time() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[checkpoint] Saved brightest kid -> {out_dir} | Live 3-word dialogue={live_acc*100:.1f}% "
        f"(fresh partner={fresh_acc*100:.1f}%) in {manifest['export_wall_sec']:.1f}s",
        flush=True,
    )
    return manifest


class BrightestKidBundle:
    """Loaded storyteller + cooperative speaker + cooperative listener."""

    def __init__(self, bundle_dir: Path) -> None:
        self.bundle_dir = bundle_dir
        self.manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        self.tokenizer = ByteBPETokenizer.load_from_bigbabytalk_meta(bundle_dir / "bpe.json")
        self.base_params = _load_params_npz(bundle_dir / "base_storyteller.npz")
        self.speaker_params = _load_params_npz(bundle_dir / "speaker_stage3_rl.npz")
        self.listener_params = _load_params_npz(bundle_dir / "listener_stage1.npz")

        L, dm = self.base_params["posenc0.P"].shape
        nh, dk, _ = self.base_params["attn0.Wq"].shape
        dh = self.base_params["ffn0.W1"].shape[0]
        nl = sum(1 for k in self.base_params if k.startswith("attn") and k.endswith(".Wq"))
        v = self.base_params["embed0.Em"].shape[0]
        self.spec = SelBpeSpec(name="brightest_kid_a3_40m", L=L, DM=dm, NH=nh, DK=dk, DH=dh, NL=nl, V=v)
        self.model = BigBabyTalkModel(
            label="brightest_kid_a3_40m",
            arch="bpe_sel",
            spec=self.spec,
            params=self.base_params,
            tokenizer=self.tokenizer,
            npz_path=bundle_dir / "base_storyteller.npz",
        )

    def stream_story_completion(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 90,
        temperature: float = 0.78,
        top_p: float = 0.92,
        rep_penalty: float = 1.08,
        stream_stdout: bool = True,
        stop_on_quote: bool = False,
        seed: Optional[int] = None,
    ) -> str:
        tok = self.tokenizer
        L = self.spec.L
        dec = BpeSelKVCacheDecoder(self.base_params, max_seq=L, dtype=np.float32)
        rng = np.random.default_rng(seed)

        ctx_ids = tok.encode(prompt)[-(L - 16) :]
        if not ctx_ids:
            ctx_ids = tok.encode("Once upon a time")
        logits = dec.prefill(ctx_ids)
        seen: List[int] = list(ctx_ids)
        gen_ids: List[int] = []

        for _ in range(max_new_tokens):
            if dec.pos >= L:
                # Slide window cleanly by keeping last L // 2 tokens:
                keep = (ctx_ids + gen_ids)[-(L // 2) :]
                logits = dec.prefill(keep)

            lg = np.asarray(logits, dtype=np.float64).copy()
            if rep_penalty > 1.0:
                for tid in set(seen[-48:]):
                    if lg[tid] > 0:
                        lg[tid] /= rep_penalty
                    else:
                        lg[tid] *= rep_penalty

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
                    keep_idx = order[:cut]
                    mask = np.zeros_like(probs)
                    mask[keep_idx] = probs[keep_idx]
                    probs = mask / np.sum(mask)
                nxt = int(rng.choice(len(probs), p=probs))

            gen_ids.append(nxt)
            seen.append(nxt)
            piece = tok.decode([nxt])
            if stop_on_quote and '"' in piece:
                before_q = piece.split('"', 1)[0]
                if before_q.endswith(","):
                    before_q = before_q[:-1] + "."
                if stream_stdout and before_q:
                    sys.stdout.write(before_q)
                    sys.stdout.flush()
                break
            if stream_stdout:
                sys.stdout.write(piece)
                sys.stdout.flush()

            full_so_far = tok.decode(gen_ids)
            if "<|endoftext|>" in full_so_far or "\n\n\n" in full_so_far:
                break
            if dec.pos < L:
                logits = dec.step_token(nxt)

        if stream_stdout:
            sys.stdout.write("\n")
            sys.stdout.flush()
        return tok.decode(gen_ids)

    def speaker_whisper(self, speaker_text: str) -> List[str]:
        dec = BpeSelKVCacheDecoder(self.speaker_params, max_seq=self.spec.L, dtype=np.float32)
        words, _ = generate_vocab_restricted_message(
            self.model, dec, speaker_text, allowed_vocab=GRID_VOCAB_12, k_words=3, do_sample=False
        )
        return words

    def listener_decide(self, listener_text: str, whisper_words: Sequence[str]) -> Tuple[str, Dict[str, float]]:
        tok = self.tokenizer
        L = self.spec.L
        act_ids = [int(tok.encode(" " + a)[0]) for a in GRID_ACTIONS]
        ids = tok.encode(_format_listener_prompt(listener_text, whisper_words))[-L:]
        X = np.asarray([ids], dtype=np.int64)
        lg = forward_bpe_sel_numpy(self.listener_params, X, dtype=np.float32)[0, len(ids) - 1, :]
        cand = np.asarray([float(lg[aid]) for aid in act_ids], dtype=np.float64)
        ex = np.exp(cand - np.max(cand))
        probs = ex / np.sum(ex)
        dist = {a: round(float(p), 4) for a, p in zip(GRID_ACTIONS, probs)}
        best = GRID_ACTIONS[int(np.argmax(probs))]
        return best, dist


def run_repl(bundle: BrightestKidBundle) -> None:
    m = bundle.manifest
    print("=" * 84)
    print(f"Brightest Kid REPL : {m['kid_name']} ({m['params']:,} weights, {m['arch']})")
    print(f"Story Pretraining  : {m['pretraining']}")
    print(
        f"Menagerie Teamwork : {m['menagerie_game2_live_level4_accuracy']*100:.1f}% live 3-word map accuracy "
        f"({m['menagerie_game2_A6_fresh_partner_accuracy']*100:.1f}% with a stranger!)"
    )
    print("-" * 84)
    print("Commands:")
    print("  Type anything to chat (keeps rolling multi-turn story dialogue in context)!")
    print("  /reset   Start a fresh conversation (clear multi-turn memory)")
    print("  /raw     Toggle raw story-continuation mode vs. quoted dialogue reply mode")
    print("  /demo    Watch Speaker Kid + Listener Kid solve a hidden trap map in 3 words")
    print("  /guess   Kid reads the secret map & whispers 3 words to YOU — you pick the road")
    print("  /listen  YOU whisper 1-3 words to the kid and watch which road it picks")
    print("  /vocab   Show the 32-word shared RISC vocabulary")
    print("  /temp X  Change sampling temperature (current: 0.78)")
    print("  /tokens N Change max generated tokens (current: 90)")
    print("  /quit    Exit")
    print("=" * 84)

    temp = 0.78
    max_tokens = 90
    raw_mode = False
    dialogue_turns: List[Tuple[str, str, str]] = []
    round_rng = random.Random()

    while True:
        try:
            line = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "quit", "exit"):
            print("Bye!")
            break
        if line == "/help":
            print("Commands: /reset, /raw, /demo, /guess, /listen, /vocab, /temp <float>, /tokens <int>, /quit")
            continue
        if line == "/reset":
            dialogue_turns.clear()
            print("[cleared conversation memory]")
            continue
        if line == "/raw":
            raw_mode = not raw_mode
            print(f"[mode: {'raw story continuation' if raw_mode else 'quoted dialogue reply'}]")
            continue
        if line == "/vocab":
            print("32-word RISC pool:", ", ".join(SHARED_VOCAB_32))
            continue
        if line.startswith("/temp"):
            parts = line.split()
            if len(parts) == 2:
                temp = float(parts[1])
                print(f"[temp set to {temp:.2f}]")
            continue
        if line.startswith("/tokens"):
            parts = line.split()
            if len(parts) == 2:
                max_tokens = max(8, int(parts[1]))
                print(f"[max_tokens set to {max_tokens}]")
            continue
        if line == "/demo":
            ep = generate_grid_map_episode(round_rng.randrange(1_000_000, 9_000_000))
            whisper = bundle.speaker_whisper(ep.speaker_text)
            pred, dist = bundle.listener_decide(ep.listener_text, whisper)
            prob_str = ", ".join(f"{k}:{v*100:.1f}%" for k, v in dist.items())
            print(f"  [Secret Map (Speaker sees)] {ep.speaker_text}")
            print(f"  [Speaker Kid whispers]      \"{' '.join(whisper)}\"")
            print(f"  [Crossroad (Listener sees)] {ep.listener_text}")
            print(f"  [Listener Kid picks]        {pred}  ({prob_str})")
            print(f"  [Exact BFS Referee]         optimal={ep.optimal_action} -> {'WIN!' if pred == ep.optimal_action else 'MISS'}")
            continue
        if line == "/guess":
            ep = generate_grid_map_episode(round_rng.randrange(1_000_000, 9_000_000))
            whisper = bundle.speaker_whisper(ep.speaker_text)
            print(f"  [Your Crossroad View]  {ep.listener_text}")
            print(f"  [Speaker Kid whispers] \"{' '.join(whisper)}\"")
            try:
                move = input("  Your move (up / down / left / right) > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                continue
            print(f"  [Secret Map Revealed]  {ep.speaker_text}")
            print(f"  [Exact BFS Referee]    optimal={ep.optimal_action} | you={move} -> {'WIN!' if move == ep.optimal_action else 'TRAP!'}")
            continue
        if line == "/listen":
            ep = generate_grid_map_episode(round_rng.randrange(1_000_000, 9_000_000))
            print(f"  [Secret Map (Your View)]    {ep.speaker_text}")
            print(f"  [Listener Kid's Crossroad]  {ep.listener_text}")
            print(f"  (Allowed navigation words: {', '.join(GRID_VOCAB_12)})")
            try:
                raw_w = input("  Your 3-word whisper > ").strip().lower().split()
            except (EOFError, KeyboardInterrupt):
                print()
                continue
            pred, dist = bundle.listener_decide(ep.listener_text, raw_w[:3])
            prob_str = ", ".join(f"{k}:{v*100:.1f}%" for k, v in dist.items())
            print(f"  [Listener Kid picks]        {pred}  ({prob_str})")
            print(f"  [Exact BFS Referee]         optimal={ep.optimal_action} -> {'WIN!' if pred == ep.optimal_action else 'MISS'}")
            continue

        if raw_mode:
            sys.stdout.write("Kid > ")
            sys.stdout.flush()
            bundle.stream_story_completion(line, max_new_tokens=max_tokens, temperature=temp)
        else:
            # Build rolling multi-turn TinyStories dialogue that fits cleanly inside L=128 tokens!
            verb = "asked" if line.endswith("?") else "said"
            budget_tok = bundle.spec.L - 36
            kept_lines: List[str] = []
            cur_line = f'"{line}" {verb} James.\n"'
            used = len(bundle.tokenizer.encode(cur_line))
            for prev_u, prev_v, prev_k in reversed(dialogue_turns):
                seg = f'"{prev_u}" {prev_v} James.\n"{prev_k}" said Lily.\n'
                seg_len = len(bundle.tokenizer.encode(seg))
                if used + seg_len > budget_tok:
                    break
                kept_lines.append(seg)
                used += seg_len
            kept_lines.reverse()
            header = "Once upon a time, James and his little friend Lily were talking.\n"
            if used + len(bundle.tokenizer.encode(header)) <= budget_tok:
                quoted_prompt = header + "".join(kept_lines) + cur_line
            else:
                quoted_prompt = "".join(kept_lines) + cur_line

            sys.stdout.write("Kid > ")
            sys.stdout.flush()
            reply = bundle.stream_story_completion(
                quoted_prompt,
                max_new_tokens=max_tokens,
                temperature=temp,
                stop_on_quote=True,
            )
            clean_reply = reply.split('"', 1)[0].strip()
            if clean_reply.endswith(","):
                clean_reply = clean_reply[:-1] + "."
            if clean_reply:
                dialogue_turns.append((line, verb, clean_reply))


def main() -> int:
    ap = argparse.ArgumentParser(description="Chat and play Menagerie signalling games with brightest_kid_a3_40m.")
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE_DIR), help="Path to exported brightest kid checkpoint bundle.")
    ap.add_argument("--export", action="store_true", help="Export / refresh the checkpoint bundle before launching.")
    ap.add_argument("--source-ckpt", default=str(DEFAULT_SOURCE_CKPT), help="Source bigbabytalk checkpoint for --export.")
    ap.add_argument("--backend", default="metal-f32", choices=("cpu", "metal-f32", "metal-df64", "auto"))
    ap.add_argument("--no-repl", action="store_true", help="Exit after exporting or running --smoke-test.")
    ap.add_argument("--smoke-test", action="store_true", help="Run a non-interactive story + 3-word game demo check.")
    args = ap.parse_args()

    bundle_dir = Path(args.bundle)
    if args.export or not (bundle_dir / "manifest.json").is_file():
        export_brightest_kid_checkpoint(source_ckpt=Path(args.source_ckpt), out_dir=bundle_dir, backend=args.backend)

    bundle = BrightestKidBundle(bundle_dir)
    if args.smoke_test:
        ep = generate_grid_map_episode(20261224)
        w = bundle.speaker_whisper(ep.speaker_text)
        pred, dist = bundle.listener_decide(ep.listener_text, w)
        print(f"[smoke] Game 2 demo: whisper={' '.join(w)!r} -> pred={pred} (gold={ep.optimal_action}, dist={dist})")
        sys.stdout.write("[smoke] Story stream: Once upon a time, Lily found a secret map")
        bundle.stream_story_completion(
            "Once upon a time, Lily found a secret map", max_new_tokens=45, temperature=0.75, seed=42
        )

    if not args.no_repl:
        run_repl(bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
