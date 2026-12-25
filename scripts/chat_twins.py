#!/usr/bin/env python3
"""Interactive REPL for our TWO unified persistent kids: `Lily` (`lily_unified.npz`) and `Sam` (`sam_unified.npz`).

Each kid has **ONE single `.npz` weight matrix** (zero split Speaker/Listener/Chat heads!) that:
  - Knows its own fixed name in its weights with **zero** system-prompt hint (`"What is your name?"` ->
    `Lily` says `"My name is Lily."`, `Sam` says `"My name is Sam."` on character-identical input tokens!),
  - Holds rolling multi-turn conversation in its own voice,
  - Resolves first/second/third-person pronouns (`I / you / my / your / he / she`) in live two-kid dialogues,
  - Solves two-step Split-Basket Mental Arithmetic (`sum`, `difference`, `more / less / same`), and
  - Solves 3-word Trap-Map Navigation (`up / down / left / right`) in both directions (`Lily <-> Sam`)!

Commands:
  Type any message to chat with the active kid (`Lily >` or `Sam >`, with rolling multi-turn memory)!
  /lily     Switch active chat partner to Lily (`lily_unified.npz`)
  /sam      Switch active chat partner to Sam (`sam_unified.npz`)
  /both     Ask BOTH Lily and Sam your next message on 100% character-identical tokens (zero name hints!)
  /math     Watch Lily & Sam solve a live Split-Basket Math Puzzle together (including unseen A15 pairs!)
  /pronoun  Watch Lily & Sam solve a live Pronoun & De-Se Identity Puzzle ("How many do I have now?")
  /demo     Watch Lily & Sam solve a 3-word Trap-Map round (alternates who speaks!)
  /guess    Active kid reads the secret map & whispers 3 words to YOU — you pick the safe road!
  /reset    Clear rolling conversation memory
  /quit     Exit cleanly
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Dict, List, Literal, Optional, Sequence, Tuple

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
from emergent_inference.twin_kids import (  # noqa: E402
    GRID_VOCAB_12,
    PRONOUN_MATH_VOCAB_18,
    SHARED_VOCAB_48,
    KidName,
    generate_pronoun_episode,
    generate_split_math_episode,
    other_kid,
    score_candidate_answers,
)

DEFAULT_TWINS_DIR = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/twin_kids_lily_sam")


def _load_params_npz(npz_path: Path) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for k in z.files:
            if k.startswith("p::"):
                out[k[3:]] = np.asarray(z[k], dtype=np.float32)
            elif k.startswith("fit.") and not k.startswith(("fit.opt_m.", "fit.opt_v.")):
                out[k[4:]] = np.asarray(z[k], dtype=np.float32)
    if not out:
        raise ValueError(f"No parameters found in {npz_path}")
    return out


class TwinKidsPlayground:
    """Holds `lily_unified.npz` and `sam_unified.npz` — each ONE unified transformer brain."""

    def __init__(self, bundle_dir: Path = DEFAULT_TWINS_DIR) -> None:
        self.bundle_dir = bundle_dir
        self.manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        self.tokenizer = ByteBPETokenizer.load_from_bigbabytalk_meta(bundle_dir / "bpe.json")
        self.params: Dict[KidName, Dict[str, np.ndarray]] = {
            "Lily": _load_params_npz(bundle_dir / "lily_unified.npz"),
            "Sam": _load_params_npz(bundle_dir / "sam_unified.npz"),
        }
        self.sam_math_dream = (
            _load_params_npz(bundle_dir / "sam_math_dream.npz")
            if (bundle_dir / "sam_math_dream.npz").is_file()
            else self.params["Sam"]
        )
        self.lily_village = (
            _load_params_npz(bundle_dir / "lily_village_day3.npz")
            if (bundle_dir / "lily_village_day3.npz").is_file()
            else self.params["Lily"]
        )
        self.sam_village = (
            _load_params_npz(bundle_dir / "sam_village_day3.npz")
            if (bundle_dir / "sam_village_day3.npz").is_file()
            else self.params["Sam"]
        )
        self.tom_epistemic = (
            _load_params_npz(bundle_dir / "tom_epistemic.npz")
            if (bundle_dir / "tom_epistemic.npz").is_file()
            else None
        )
        self.village_pool: List[str] = (
            list(json.loads((bundle_dir / "village_vocab.json").read_text(encoding="utf-8"))["active_pool"])
            if (bundle_dir / "village_vocab.json").is_file()
            else list(GRID_VOCAB_12)
        )
        p0 = self.params["Lily"]
        L, dm = p0["posenc0.P"].shape
        nh, dk, _ = p0["attn0.Wq"].shape
        dh = p0["ffn0.W1"].shape[0]
        nl = sum(1 for k in p0 if k.startswith("attn") and k.endswith(".Wq"))
        v = p0["embed0.Em"].shape[0]
        self.spec = SelBpeSpec(name="twin_kids_unified", L=L, DM=dm, NH=nh, DK=dk, DH=dh, NL=nl, V=v)
        self.model = BigBabyTalkModel(
            label="twin_kids_unified",
            arch="bpe_sel",
            spec=self.spec,
            params=p0,
            tokenizer=self.tokenizer,
            npz_path=bundle_dir / "lily_unified.npz",
        )

    def stream_reply(
        self,
        kid: KidName,
        prompt: str,
        *,
        max_new_tokens: int = 70,
        temperature: float = 0.65,
        top_p: float = 0.90,
        rep_penalty: float = 1.08,
        stop_on_quote: bool = True,
        stream_stdout: bool = True,
    ) -> str:
        tok = self.tokenizer
        L = self.spec.L
        dec = BpeSelKVCacheDecoder(self.params[kid], max_seq=L, dtype=np.float32)
        rng = np.random.default_rng()

        ctx_ids = tok.encode(prompt)[-(L - 16) :]
        logits = dec.prefill(ctx_ids)
        seen: List[int] = list(ctx_ids)
        gen_ids: List[int] = []

        for _ in range(max_new_tokens):
            if dec.pos >= L:
                keep = (ctx_ids + gen_ids)[-(L // 2) :]
                logits = dec.prefill(keep)

            lg = np.asarray(logits, dtype=np.float64).copy()
            if rep_penalty > 1.0:
                recent = seen[-48:]
                for tid in set(recent):
                    cnt = min(6, recent.count(tid))
                    pen = rep_penalty ** cnt
                    if lg[tid] > 0:
                        lg[tid] /= pen
                    else:
                        lg[tid] *= pen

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
            if stop_on_quote and ('"' in piece or "\n" in piece):
                cut_piece = piece.split('"', 1)[0].split("\n", 1)[0]
                if cut_piece.endswith(","):
                    cut_piece = cut_piece[:-1] + "."
                if stream_stdout and cut_piece:
                    sys.stdout.write(cut_piece)
                    sys.stdout.flush()
                break
            if stream_stdout:
                sys.stdout.write(piece)
                sys.stdout.flush()
            if dec.pos < L:
                logits = dec.step_token(nxt)

        if stream_stdout:
            sys.stdout.write("\n")
            sys.stdout.flush()
        return tok.decode(gen_ids).split('"', 1)[0].strip()

    def whisper(self, speaker: KidName, speaker_text: str, vocab: Sequence[str], k_words: int) -> List[str]:
        dec = BpeSelKVCacheDecoder(self.params[speaker], max_seq=self.spec.L, dtype=np.float32)
        words, _ = generate_vocab_restricted_message(
            self.model, dec, speaker_text, allowed_vocab=vocab, k_words=k_words, do_sample=False
        )
        return words

    def answer_choice(self, listener: KidName, listener_text: str, whisper_words: Sequence[str], actions: Sequence[str]) -> str:
        p_str = _format_listener_prompt(listener_text, whisper_words)
        return score_candidate_answers(self.model, self.params[listener], [p_str], actions, [actions[0]])["predictions"][0]


def run_twins_repl(pg: TwinKidsPlayground) -> None:
    res = pg.manifest["results"]
    id_res = res["self_identity_zero_prompt_hint"]
    math_ho = res["animal9_split_math"]["A15_unseen_pairs"]
    pron_res = res["animal8_pronouns"]
    grid_res = res["animal2_grid_map_bidirectional"]

    print("=" * 88)
    print(f"Unified Twin Kids REPL : Lily (lily_unified.npz) & Sam (sam_unified.npz)")
    print(f"Architecture           : ONE unified {pg.manifest['params_per_kid']:,}-weight bpe.sel brain per kid (zero split heads!)")
    print(
        f"Weight-Baked Self-Name : Lily={id_res['lily_identity_accuracy']*100:.0f}% | Sam={id_res['sam_identity_accuracy']*100:.0f}% "
        "(0 system-prompt name hints!)"
    )
    print(
        f"Pronouns (I/you/he/she): Lily->Sam={pron_res['lily_to_sam']['live']*100:.1f}% | "
        f"Sam->Lily={pron_res['sam_to_lily']['live']*100:.1f}% | Unseen Names={pron_res['A15_unseen_bystander_names']['live']*100:.1f}%"
    )
    print(
        f"Split-Math (A15 Unseen): Sum={math_ho['sum']['live_two_kid_accuracy']*100:.1f}% | "
        f"Diff={math_ho['diff']['live_two_kid_accuracy']*100:.1f}% | Compare={math_ho['compare']['live_two_kid_accuracy']*100:.1f}%"
    )
    print(
        f"3-Word Map (Unified)   : Lily->Sam={grid_res['lily_speaks_sam_listens']*100:.1f}% | "
        f"Sam->Lily={grid_res['sam_speaks_lily_listens']*100:.1f}%"
    )
    print("-" * 88)
    print("Commands:")
    print("  Type anything to chat! (Notice: NO system prompt tells the kid its name!)")
    print("  /lily     Talk to Lily (lily_unified.npz)     /sam      Talk to Sam (sam_unified.npz)")
    print("  /both     Ask BOTH Lily & Sam your next line on 100% identical input tokens!")
    print("  /math     Watch Lily & Sam solve a live Split-Basket Math Puzzle (unseen A15 pairs!)")
    print("  /count    Watch Sam finger-count & Dream-answer an UNSEEN A15 addition pair!")
    print("  /village  Watch Sam & Lily solve a 4-Room Open-World Village quest with unlocked words!")
    print("  /liar     Watch 2-Rung Theory-of-Mind catch who lied about the room light (unseen names!)")
    print("  /pronoun  Watch Lily & Sam solve a live Pronoun & De-Se 'I/you/he/she' Puzzle")
    print("  /demo     Watch Lily & Sam solve a 3-word Trap-Map round (swaps roles each time!)")
    print("  /guess    Active kid whispers 3 map words to YOU — you pick up/down/left/right")
    print("  /vocab    Show the 48-word shared RISC + Pronoun + Math pool")
    print("  /reset    Clear conversation memory           /quit     Exit")
    print("=" * 88)

    active: KidName = "Lily"
    histories: Dict[KidName, List[Tuple[str, str, str]]] = {"Lily": [], "Sam": []}
    ask_both_next = False
    rng = random.Random()
    turn_idx = 0

    def _build_unbiased_chat_prompt(kid: KidName, user_line: str) -> Tuple[str, str]:
        # Zero name leak in prompt! Uses `"..." said James.\n"` so ONLY the weights know whether this is Lily or Sam!
        verb = "asked" if user_line.endswith("?") else "said"
        cur = f'"{user_line}" {verb} James.\n"'
        budget = pg.spec.L - 36
        used = len(pg.tokenizer.encode(cur))
        kept: List[str] = []
        for pu, pv, pk in reversed(histories[kid]):
            seg = f'"{pu}" {pv} James.\n"{pk}" said the friend.\n'
            sl = len(pg.tokenizer.encode(seg))
            if used + sl > budget:
                break
            kept.append(seg)
            used += sl
        kept.reverse()
        return "".join(kept) + cur, verb

    while True:
        prompt_tag = "Both" if ask_both_next else active
        try:
            line = input(f"\nYou (to {prompt_tag}) > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "quit", "exit"):
            print("Bye!")
            break
        if line == "/lily":
            active = "Lily"
            ask_both_next = False
            print("[switched to Lily (lily_unified.npz)]")
            continue
        if line == "/sam":
            active = "Sam"
            ask_both_next = False
            print("[switched to Sam (sam_unified.npz)]")
            continue
        if line == "/both":
            ask_both_next = True
            print("[next message will go to BOTH Lily and Sam with 100% character-identical tokens!]")
            continue
        if line.startswith("/both "):
            msg = line[len("/both ") :].strip()
            for k in ("Lily", "Sam"):
                p_str, vb = _build_unbiased_chat_prompt(k, msg)  # type: ignore[arg-type]
                sys.stdout.write(f"{k} > ")
                sys.stdout.flush()
                rep = pg.stream_reply(k, p_str)  # type: ignore[arg-type]
                if rep:
                    histories[k].append((msg, vb, rep))  # type: ignore[index]
            continue
        if line == "/reset":
            histories["Lily"].clear()
            histories["Sam"].clear()
            print("[cleared conversation memory for both Lily and Sam]")
            continue
        if line == "/vocab":
            print("48-word RISC + Pronoun + Math pool:", ", ".join(SHARED_VOCAB_48))
            continue
        if line == "/count":
            from emergent_inference.wake_sleep_village import (
                format_scratchpad_listener_prompt,
                greedy_generate_until_answer_cue,
            )

            ep = generate_split_math_episode(
                rng.randrange(1_000_000, 9_000_000), listener_kid="Sam", op_filter="sum", split="eval_A15_heldout_pairs"
            )
            w = pg.whisper("Lily", ep.speaker_text, PRONOUN_MATH_VOCAB_18, 2)
            pred_scratch, trace_str, _ = greedy_generate_until_answer_cue(
                pg.model, pg.sam_math_dream, format_scratchpad_listener_prompt(ep.listener_text, w), ep.actions, max_scratchpad_tokens=56
            )
            pred_dream_1tok = score_candidate_answers(
                pg.model, pg.sam_math_dream, [_format_listener_prompt(ep.listener_text, w)], ep.actions, [ep.optimal_action]
            )["predictions"][0]
            print(f"  [Unseen A15 Addition Pair: ({ep.metadata['x']}, {ep.metadata['y']}) — NEVER shown in training!]")
            print(f"  [Lily sees & reduces]         {ep.speaker_text} -> whispers \"{' '.join(w)}\"")
            print(f"  [Sam's private basket]        {ep.listener_text}")
            print(f"  [Sam Finger-Counting Trace]   {trace_str.strip()} -> {pred_scratch}")
            print(f"  [Sam Post-Sleep 1-Tok Dream!] {pred_dream_1tok}  (exact gold={ep.optimal_action})")
            continue
        if line == "/village":
            from emergent_inference.wake_sleep_village import VILLAGE_ROOMS, generate_village_quest_episode

            ep = generate_village_quest_episode(rng.randrange(1_000_000, 9_000_000))
            sam_dec = BpeSelKVCacheDecoder(pg.sam_village, max_seq=pg.spec.L, dtype=np.float32)
            w, _ = generate_vocab_restricted_message(
                pg.model, sam_dec, ep.speaker_text, allowed_vocab=pg.village_pool, k_words=2, do_sample=False
            )
            pred_room = score_candidate_answers(
                pg.model, pg.lily_village, [_format_listener_prompt(ep.listener_text, w)], VILLAGE_ROOMS, [ep.optimal_action]
            )["predictions"][0]
            print(f"  [Open-World Village Quest | Active Vocab Pool: {len(pg.village_pool)} words]")
            print(f"  [Sam in Kitchen] {ep.speaker_text}")
            print(f"  [Sam requests]   \"{' '.join(w)}\"")
            print(f"  [Lily in Field]  {ep.listener_text}")
            print(f"  [Lily harvests]  {pred_room}  (exact room={ep.optimal_action}) -> {'WIN!' if pred_room == ep.optimal_action else 'MISS'}")
            continue
        if line == "/liar":
            from emergent_inference.menagerie_push import generate_honest_traitor_episode
            from emergent_inference.wake_sleep_village import (
                format_tom_think_prompt,
                greedy_generate_until_answer_cue,
            )

            if pg.tom_epistemic is None:
                print("  [ToM checkpoint still training — try again in a minute!]")
                continue
            ep = generate_honest_traitor_episode(rng.randrange(1_000_000, 9_000_000), heldout_names=True)
            rp = str(ep.metadata["prompt_with_whispers"])
            pred_m, think_str, _ = greedy_generate_until_answer_cue(
                pg.model, pg.tom_epistemic, format_tom_think_prompt(rp), GRID_ACTIONS, max_scratchpad_tokens=36
            )
            print(f"  [Honest Brain vs. Traitor Brain — UNSEEN A15 Speaker Names!]")
            print(f"  [Scene]       {ep.listener_text}")
            print(f"  [Whispers]    {ep.metadata['whispers_text']}")
            print(f"  [Epistemic]   Think: {think_str.strip()}")
            print(f"  [Move Chosen] {pred_m}  (exact safe road={ep.optimal_action}, honest={ep.metadata['honest_name']}) -> {'WIN!' if pred_m == ep.optimal_action else 'MISS'}")
            continue
        if line == "/math":
            turn_idx += 1
            li_kid: KidName = "Sam" if (turn_idx % 2 == 1) else "Lily"
            sp_kid = other_kid(li_kid)
            split_choice = "eval_A15_heldout_pairs" if (turn_idx % 2 == 1) else "eval_seen"
            ep = generate_split_math_episode(rng.randrange(1_000_000, 9_000_000), listener_kid=li_kid, split=split_choice)  # type: ignore[arg-type]
            w = pg.whisper(sp_kid, ep.speaker_text, PRONOUN_MATH_VOCAB_18, 2)
            pred = pg.answer_choice(li_kid, ep.listener_text, w, ep.actions)
            print(f"  [Split-Math ({ep.metadata['op']}, split={split_choice})]")
            print(f"  [{sp_kid} sees & does Step-1 math] {ep.speaker_text}  (net x={ep.metadata['x']})")
            print(f"  [{sp_kid} whispers 2 words]        \"{' '.join(w)}\"")
            print(f"  [{li_kid} sees private basket]     {ep.listener_text}  (y={ep.metadata['y']})")
            print(f"  [{li_kid} computes answer]         {pred}  (exact gold={ep.optimal_action}) -> {'WIN!' if pred == ep.optimal_action else 'MISS'}")
            continue
        if line == "/pronoun":
            turn_idx += 1
            li_kid = "Sam" if (turn_idx % 2 == 1) else "Lily"
            sp_kid = other_kid(li_kid)
            ep = generate_pronoun_episode(rng.randrange(1_000_000, 9_000_000), listener_kid=li_kid)
            w = pg.whisper(sp_kid, ep.speaker_text, PRONOUN_MATH_VOCAB_18, 4)
            pred = pg.answer_choice(li_kid, ep.listener_text, w, ep.actions)
            mode_lbl = "De-Se 1st/2nd-person ('I/my/your', zero name prompt!)" if ep.metadata["mode_dese"] else "3rd-person ('he/she')"
            print(f"  [Pronoun Game — {mode_lbl}]")
            print(f"  [{sp_kid} sees]                {ep.speaker_text}")
            print(f"  [{sp_kid} whispers pronouns]   \"{' '.join(w)}\"")
            print(f"  [{li_kid} hears (no ID hint!)] {ep.listener_text}")
            print(f"  [{li_kid} answers]             {pred}  (exact gold={ep.optimal_action}) -> {'WIN!' if pred == ep.optimal_action else 'MISS'}")
            continue
        if line == "/demo":
            turn_idx += 1
            sp_kid = "Lily" if (turn_idx % 2 == 1) else "Sam"
            li_kid = other_kid(sp_kid)
            ep = generate_grid_map_episode(rng.randrange(1_000_000, 9_000_000))
            w = pg.whisper(sp_kid, ep.speaker_text, GRID_VOCAB_12, 3)
            pred = pg.answer_choice(li_kid, ep.listener_text, w, GRID_ACTIONS)
            print(f"  [Secret Map ({sp_kid} sees)] {ep.speaker_text}")
            print(f"  [{sp_kid} whispers 3 words]  \"{' '.join(w)}\"")
            print(f"  [Crossroad ({li_kid} sees)]  {ep.listener_text}")
            print(f"  [{li_kid} picks road]        {pred}  (exact BFS={ep.optimal_action}) -> {'WIN!' if pred == ep.optimal_action else 'MISS'}")
            continue
        if line == "/guess":
            ep = generate_grid_map_episode(rng.randrange(1_000_000, 9_000_000))
            w = pg.whisper(active, ep.speaker_text, GRID_VOCAB_12, 3)
            print(f"  [Your Crossroad View]  {ep.listener_text}")
            print(f"  [{active} whispers]    \"{' '.join(w)}\"")
            try:
                mv = input("  Your move (up / down / left / right) > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                continue
            print(f"  [Secret Map Revealed]  {ep.speaker_text}")
            print(f"  [Exact BFS Referee]    optimal={ep.optimal_action} | you={mv} -> {'WIN!' if mv == ep.optimal_action else 'TRAP!'}")
            continue

        if ask_both_next:
            ask_both_next = False
            for k in ("Lily", "Sam"):
                p_str, vb = _build_unbiased_chat_prompt(k, line)  # type: ignore[arg-type]
                sys.stdout.write(f"{k} > ")
                sys.stdout.flush()
                rep = pg.stream_reply(k, p_str)  # type: ignore[arg-type]
                if rep:
                    histories[k].append((line, vb, rep))  # type: ignore[index]
        else:
            p_str, vb = _build_unbiased_chat_prompt(active, line)
            sys.stdout.write(f"{active} > ")
            sys.stdout.flush()
            rep = pg.stream_reply(active, p_str)
            if rep:
                histories[active].append((line, vb, rep))


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive REPL for unified persistent Twin Kids (Lily & Sam).")
    ap.add_argument("--bundle", default=str(DEFAULT_TWINS_DIR))
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--no-repl", action="store_true")
    args = ap.parse_args()

    pg = TwinKidsPlayground(Path(args.bundle))
    if args.smoke_test:
        probe = '"What is your name?" asked James.\n"'
        sys.stdout.write("[smoke] Unprompted Lily: ")
        pg.stream_reply("Lily", probe, temperature=0.0)
        sys.stdout.write("[smoke] Unprompted Sam : ")
        pg.stream_reply("Sam", probe, temperature=0.0)
        ep_m = generate_split_math_episode(42, listener_kid="Sam", op_filter="sum", split="eval_A15_heldout_pairs")
        wm = pg.whisper("Lily", ep_m.speaker_text, PRONOUN_MATH_VOCAB_18, 2)
        pm = pg.answer_choice("Sam", ep_m.listener_text, wm, ep_m.actions)
        pm_dream = score_candidate_answers(
            pg.model, pg.sam_math_dream, [_format_listener_prompt(ep_m.listener_text, wm)], ep_m.actions, [ep_m.optimal_action]
        )["predictions"][0]
        print(
            f"[smoke] A15 Unseen Split-Math: x={ep_m.metadata['x']} + y={ep_m.metadata['y']} | Lily={wm} -> "
            f"Pre-Dream 1-tok={pm} vs Post-Dream 1-tok={pm_dream} (gold={ep_m.optimal_action})"
        )
        if pg.tom_epistemic is not None:
            from emergent_inference.menagerie_push import generate_honest_traitor_episode
            from emergent_inference.wake_sleep_village import format_tom_think_prompt, greedy_generate_until_answer_cue

            ep_t = generate_honest_traitor_episode(42, heldout_names=True)
            pt_m, pt_tr, _ = greedy_generate_until_answer_cue(
                pg.model, pg.tom_epistemic, format_tom_think_prompt(str(ep_t.metadata["prompt_with_whispers"])), GRID_ACTIONS, max_scratchpad_tokens=36
            )
            print(f"[smoke] A15 Unseen-Name ToM : Think: {pt_tr.strip()} -> {pt_m} (gold={ep_t.optimal_action})")

    if not args.no_repl:
        run_twins_repl(pg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
