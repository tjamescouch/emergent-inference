#!/usr/bin/env python3
"""Interactive `L = 512` REPL for `Big-Lily` (`104,181,504` parameters, upscaled `4.53x` from `23.01M` `Lily`).

Demonstrates:
  - Weight-baked self-name (`"My name is Lily."`, `0` system-prompt hints) preserved across `23M -> 104.18M` upscaling,
  - `4x` longer rolling multi-turn conversation memory (`L = 512` tokens = `~2,020` characters!),
  - `/dialect` : Live 5-Round In-Context Village Codebook game (`~272` tokens, unseen `A15` words — impossible at `L=128`!),
  - `/fog`     : Live 4-Round Fog-Liar Reputation game (`~282` tokens, unseen `A15` speaker names, NO lantern in Round 4!),
  - `/demo`    : Preserved 3-Word Trap-Map navigation (`Sam 23M` whispers -> `Big-Lily 104.18M` picks the safe road!).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[1]
for cand_pkg_root in (REPO_ROOT, REPO_ROOT / "src"):
    if (cand_pkg_root / "emergent_inference").is_dir() and str(cand_pkg_root) not in sys.path:
        sys.path.insert(0, str(cand_pkg_root))

from emergent_inference.ladder_ablation import (  # noqa: E402
    _format_listener_prompt,
    generate_vocab_restricted_message,
)
from emergent_inference.menagerie import (  # noqa: E402
    GRID_ACTIONS,
    BigBabyTalkModel,
    BpeSelKVCacheDecoder,
    SelBpeSpec,
    generate_grid_map_episode,
)
from emergent_inference.sel_stream import ByteBPETokenizer  # noqa: E402
from emergent_inference.twin_kids import GRID_VOCAB_12, score_candidate_answers  # noqa: E402
from emergent_inference.upscale_incontext import (  # noqa: E402
    generate_incontext_dialect_episode,
    generate_incontext_reputation_tom_episode,
)
from emergent_inference.wake_sleep_village import VILLAGE_ROOMS  # noqa: E402

DEFAULT_BIG_BUNDLE = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_104m_L512")
DEFAULT_TWINS_BUNDLE = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/twin_kids_lily_sam")


class BigLilyPlayground:
    def __init__(self, bundle_dir: Path = DEFAULT_BIG_BUNDLE, twins_dir: Path = DEFAULT_TWINS_BUNDLE) -> None:
        self.bundle_dir = Path(bundle_dir).expanduser().resolve()
        self.twins_dir = Path(twins_dir).expanduser().resolve()
        self.manifest = json.loads((self.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        g = self.manifest["upscale_receipt"]["big_geometry"]
        self.spec = SelBpeSpec(
            name="big_lily_104m_L512",
            L=int(g["L"]),
            DM=int(g["DM"]),
            NH=int(g["NH"]),
            DK=int(g["DK"]),
            DH=int(g["DH"]),
            NL=int(g["NL"]),
            V=4096,
            batch=16,
        )
        self.tokenizer = ByteBPETokenizer.load_from_bigbabytalk_meta(self.bundle_dir / "bpe.json")
        with np.load(self.bundle_dir / "big_lily_104m_L512.npz", allow_pickle=False) as z:
            self.params = {k[3:]: np.asarray(z[k], dtype=np.float32) for k in z.files if k.startswith("p::")}
        self.model = BigBabyTalkModel(
            label="big_lily_104m_L512",
            arch="bpe_sel",
            spec=self.spec,
            params=self.params,
            tokenizer=self.tokenizer,
            npz_path=self.bundle_dir / "big_lily_104m_L512.npz",
        )

        self.sam_params: Dict[str, np.ndarray] = {}
        self.sam_model: BigBabyTalkModel | None = None
        if (self.twins_dir / "sam_unified.npz").is_file():
            sg = self.manifest["upscale_receipt"]["small_geometry"]
            s_spec = SelBpeSpec(
                name="sam_23m_L128",
                L=int(sg["L"]),
                DM=int(sg["DM"]),
                NH=int(sg["NH"]),
                DK=int(sg["DK"]),
                DH=int(sg["DH"]),
                NL=int(sg["NL"]),
                V=4096,
                batch=16,
            )
            with np.load(self.twins_dir / "sam_unified.npz", allow_pickle=False) as z:
                self.sam_params = {k[3:]: np.asarray(z[k], dtype=np.float32) for k in z.files if k.startswith("p::")}
            self.sam_model = BigBabyTalkModel(
                label="sam_23m_L128",
                arch="bpe_sel",
                spec=s_spec,
                params=self.sam_params,
                tokenizer=self.tokenizer,
                npz_path=self.twins_dir / "sam_unified.npz",
            )

    def stream_reply(
        self,
        prompt_str: str,
        *,
        max_new_tokens: int = 80,
        temperature: float = 0.45,
        top_p: float = 0.90,
        rep_penalty: float = 1.18,
    ) -> str:
        dec = BpeSelKVCacheDecoder(self.params, max_seq=self.spec.L, dtype=np.float32)
        tok = self.tokenizer
        L = self.spec.L
        ctx_ids = tok.encode(prompt_str)[-(L - max_new_tokens - 2) :]
        logits = dec.prefill(ctx_ids)
        gen_ids: List[int] = []
        seen: List[int] = list(ctx_ids)
        rng = np.random.default_rng()

        for _ in range(max_new_tokens):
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
            gen_ids.append(nxt)
            seen.append(nxt)
            piece = tok.decode([nxt])
            if '"' in piece or "\n" in piece:
                cut_p = piece.split('"', 1)[0].split("\n", 1)[0]
                if cut_p.endswith(","):
                    cut_p = cut_p[:-1] + "."
                if cut_p:
                    sys.stdout.write(cut_p)
                    sys.stdout.flush()
                break
            sys.stdout.write(piece)
            sys.stdout.flush()
            if dec.pos < L:
                logits = dec.step_token(nxt)
        sys.stdout.write("\n")
        sys.stdout.flush()
        return tok.decode(gen_ids).split('"', 1)[0].strip()


def run_repl(pg: BigLilyPlayground) -> None:
    rec = pg.manifest["upscale_receipt"]
    sp = pg.manifest["skill_preservation"]
    ic_d = pg.manifest["incontext_5round_dialect_A15_unseen_words"]
    ic_r = pg.manifest["incontext_4round_fog_liar_reputation_A15_unseen_names"]

    print("=" * 90)
    print(
        f"Big-Lily L=512 REPL   : {rec['small_params']:,} -> {rec['big_params']:,} weights "
        f"({rec['scale_factor']}x HyperClone + Interleaved Depth, L=512 [~2,020 chars])"
    )
    print(
        f"Step-0 Exact Parity   : max|d_logit|_f64 = {rec['step0_max_abs_logit_diff_f64']:.2e} | "
        f"Self-Name={sp['post_stage2_self_name_accuracy']*100:.0f}% (0 prompt hints!) | "
        f"3-Word Map={sp['post_stage2_grid_map_3word_accuracy']*100:.1f}%"
    )
    print(
        f"5-Round Village Code  : 23M@L128={ic_d['small_23M_L128_truncated']*100:.1f}% -> "
        f"104M@L512={ic_d['big_104M_L512_post_incontext_training']*100:.1f}% (A15 Unseen Words!)"
    )
    print(
        f"4-Round Fog-Liar ToM  : 23M@L128={ic_r['small_23M_L128_truncated']*100:.1f}% -> "
        f"104M@L512={ic_r['big_104M_L512_post_incontext_training']*100:.1f}% (A15 Unseen Names, NO lantern!)"
    )
    print("-" * 90)
    print("Commands:")
    print("  Type anything to chat with 104.18M Big-Lily (rolling 512-token memory, zero persona prompt!)")
    print("  /dialect  Watch Big-Lily learn a fresh 4-word village dialect live in-context (Rounds 1..5)")
    print("  /fog      Watch Big-Lily catch an unseen liar in thick fog by remembering Rounds 1..3!")
    print("  /demo     Watch 23M Sam whisper 3 map words to 104.18M Big-Lily")
    print("  /reset    Clear 512-token conversation memory          /quit     Exit")
    print("=" * 90)

    history: List[Tuple[str, str, str]] = []
    rng = random.Random()

    while True:
        try:
            line = input("\nYou (to Big-Lily 104M) > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "quit", "exit"):
            print("Bye!")
            break
        if line == "/reset":
            history.clear()
            print("[cleared 512-token conversation memory]")
            continue
        if line == "/dialect":
            ep = generate_incontext_dialect_episode(rng.randrange(1_000_000, 9_000_000), heldout_words=True)
            pred = score_candidate_answers(pg.model, pg.params, [ep.prompt_text], VILLAGE_ROOMS, [ep.optimal_action])["predictions"][0]
            print(f"  [5-Round In-Context Village Dialect | {len(pg.tokenizer.encode(ep.prompt_text))} BPE tokens | Unseen A15 Words]")
            for ln in ep.prompt_text.splitlines()[:-1]:
                print("   ", ln)
            print(f"  [Big-Lily 104M picks] {pred}  (gold={ep.optimal_action}) -> {'WIN!' if pred == ep.optimal_action else 'MISS'}")
            continue
        if line == "/fog":
            ep = generate_incontext_reputation_tom_episode(rng.randrange(1_000_000, 9_000_000), heldout_names=True)
            pred = score_candidate_answers(pg.model, pg.params, [ep.prompt_text], GRID_ACTIONS, [ep.optimal_action])["predictions"][0]
            print(f"  [4-Round Fog-Liar Reputation | {len(pg.tokenizer.encode(ep.prompt_text))} BPE tokens | Unseen A15 Speakers, NO Lantern!]")
            for ln in ep.prompt_text.splitlines()[:-1]:
                print("   ", ln)
            print(f"  [Big-Lily 104M picks] {pred}  (gold={ep.optimal_action}, honest={ep.metadata['honest_name']}) -> {'WIN!' if pred == ep.optimal_action else 'MISS'}")
            continue
        if line == "/demo" and pg.sam_model is not None:
            ep = generate_grid_map_episode(rng.randrange(1_000_000, 9_000_000))
            s_dec = BpeSelKVCacheDecoder(pg.sam_params, max_seq=128, dtype=np.float32)
            w, _ = generate_vocab_restricted_message(pg.sam_model, s_dec, ep.speaker_text, allowed_vocab=GRID_VOCAB_12, k_words=3)
            pred = score_candidate_answers(pg.model, pg.params, [_format_listener_prompt(ep.listener_text, w)], GRID_ACTIONS, [ep.optimal_action])["predictions"][0]
            print(f"  [Sam 23M sees map]      {ep.speaker_text}")
            print(f"  [Sam 23M whispers]      \"{' '.join(w)}\"")
            print(f"  [Big-Lily 104M hears]   {ep.listener_text}")
            print(f"  [Big-Lily 104M picks]   {pred}  (exact BFS={ep.optimal_action}) -> {'WIN!' if pred == ep.optimal_action else 'MISS'}")
            continue

        verb = "asked" if line.endswith("?") else "said"
        cur = f'"{line}" {verb} James.\n"'
        budget = pg.spec.L - 84
        used = len(pg.tokenizer.encode(cur))
        kept: List[str] = []
        for pu, pv, pk in reversed(history):
            seg = f'"{pu}" {pv} James.\n"{pk}" said the friend.\n'
            sl = len(pg.tokenizer.encode(seg))
            if used + sl > budget:
                break
            kept.append(seg)
            used += sl
        kept.reverse()
        sys.stdout.write("Big-Lily (104M) > ")
        sys.stdout.flush()
        rep = pg.stream_reply("".join(kept) + cur)
        if rep:
            history.append((line, verb, rep))


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive L=512 REPL for upscaled 104.18M Big-Lily.")
    ap.add_argument("--bundle", default=str(DEFAULT_BIG_BUNDLE))
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--no-repl", action="store_true")
    args = ap.parse_args()

    pg = BigLilyPlayground(Path(args.bundle))
    if args.smoke_test:
        sys.stdout.write("[smoke] Unprompted Big-Lily (104.18M, L=512): ")
        pg.stream_reply('"What is your name?" asked James.\n"', temperature=0.0)
        ep_d = generate_incontext_dialect_episode(42, heldout_words=True)
        pd = score_candidate_answers(pg.model, pg.params, [ep_d.prompt_text], VILLAGE_ROOMS, [ep_d.optimal_action])["predictions"][0]
        print(f"[smoke] 5-Round A15 In-Context Dialect ({len(pg.tokenizer.encode(ep_d.prompt_text))} tok): pred={pd} (gold={ep_d.optimal_action})")
        ep_r = generate_incontext_reputation_tom_episode(42, heldout_names=True)
        pr = score_candidate_answers(pg.model, pg.params, [ep_r.prompt_text], GRID_ACTIONS, [ep_r.optimal_action])["predictions"][0]
        print(f"[smoke] 4-Round A15 Fog-Liar Reputation ({len(pg.tokenizer.encode(ep_r.prompt_text))} tok): pred={pr} (gold={ep_r.optimal_action})")
    if not args.no_repl:
        run_repl(pg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
