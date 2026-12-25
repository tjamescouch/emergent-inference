#!/usr/bin/env python3
"""Interactive auto-context (`L = 512 / 1024+`) REPL for `Big-Lily` (`~104.6M` parameters, upscaled from `23.01M` `Lily`).

Demonstrates:
  - Weight-baked self-name (`"My name is Lily."`, `0` system-prompt hints) preserved across `23M -> 104.6M` upscaling,
  - Dynamic rolling multi-turn conversation memory (`L = 1024` tokens = `~4,040` characters, auto-detected from `posenc0.P`),
  - `/dialect` : Live 5-Round In-Context Village Codebook game (`~272` tokens, unseen `A15` words — impossible at `L=128`!),
  - `/fog`     : Live 4-Round Fog-Liar Reputation game (`~282` tokens, unseen `A15` speaker names, NO lantern in Round 4!),
  - `/demo`    : Preserved 3-Word Trap-Map navigation (`Sam 23M` whispers -> `Big-Lily` picks the safe road!).
"""

from __future__ import annotations

import argparse
import json
import os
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
from emergent_inference.lexicon_critic import (  # noqa: E402
    SentenceErrorEpisode,
    compute_word_internal_cohesion_logprob,
    format_sentence_error_prompt,
    format_word_meaning_prompt,
    format_word_real_prompt,
)
from emergent_inference.grammar_tense_games import (  # noqa: E402
    generate_reversible_grammar_episode,
    generate_tense_world_state_episode,
)
from emergent_inference.cooperative_quest import (  # noqa: E402
    COOP_ROOMS,
    generate_cooperative_quest_episode,
    score_cooperative_quest_outcome,
)
from emergent_inference.whisper_chess import (  # noqa: E402
    CHESS_WHISPER_VOCAB_8,
    generate_whisper_chess_episode,
    score_options_shared_prefix_kv,
)
from emergent_inference.theory_of_mind_game import (  # noqa: E402
    TOM_ROLES,
    build_seven_rung_tom_battery,
)
from emergent_inference.morphosyntax_games import (  # noqa: E402
    MORPH_RUNGS,
    build_morphosyntax_battery,
)
from emergent_inference.clue_game import (  # noqa: E402
    CLUE_RUNGS,
    build_clue_battery,
)
from emergent_inference.mental_stack_game import (  # noqa: E402
    STACK_RUNGS,
    build_mental_stack_battery,
)
from emergent_inference.courtroom_trial_game import (  # noqa: E402
    EXHIBIT_CITATION_VOCAB_4,
    TRIAL_RUNGS,
    build_courtroom_trial_battery,
    generate_live_courtroom_debate_case,
)
from emergent_inference.corpus_reading_comp import (  # noqa: E402
    READING_DEPTH_BANDS,
    build_corpus_reading_comp_battery,
)
from emergent_inference.multiturn_memory_test import (  # noqa: E402
    evaluate_multiturn_memory_curve,
    generate_multiturn_memory_probe,
)
from emergent_inference.charades_navigation_game import (  # noqa: E402
    CHARADES_NAV_RUNGS,
    build_charades_navigation_battery,
    compute_signed_navigation_points,
    evaluate_charades_navigation_battery,
    generate_live_charades_expedition,
)
from emergent_inference.hole_patching_games import (  # noqa: E402
    HOLE_PATCH_RUNGS,
    build_hole_patching_battery,
    evaluate_hole_patching_battery,
)

DEFAULT_BIG_BUNDLE = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_104m_L512")
DEFAULT_CRITIC_BUNDLE = Path("/Users/jamescouch/dev/emergent-inference/checkpoints/big_lily_local_lexicon_critic")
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

        self.cuda_npz = self.bundle_dir / "big_lily_104m_L512.npz"
        self.mac_npz = DEFAULT_CRITIC_BUNDLE / "big_lily_lexicon_critic.npz"
        self.cuda_mtime = self.cuda_npz.stat().st_mtime if self.cuda_npz.is_file() else 0.0
        self.mac_mtime = self.mac_npz.stat().st_mtime if self.mac_npz.is_file() else 0.0
        self.cuda_params = self.params
        self.critic_params = self.params
        if self.mac_npz.is_file():
            with np.load(self.mac_npz, allow_pickle=False) as zc:
                self.critic_params = {k[3:]: np.asarray(zc[k], dtype=np.float32) for k in zc.files if k.startswith("p::")}
        self.active_campus: str = "mac" if self.mac_npz.is_file() else "cuda"
        self.params = self.critic_params if self.active_campus == "mac" else self.cuda_params
        self._sync_context_spec()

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

    def maybe_hot_reload(self, force: bool = False) -> List[str]:
        """Auto-reload fresh checkpoints as they arrive from CUDA University or Mac High!"""
        events: List[str] = []
        if self.cuda_npz.is_file():
            mt = self.cuda_npz.stat().st_mtime
            if force or mt > self.cuda_mtime:
                with np.load(self.cuda_npz, allow_pickle=False) as z:
                    self.cuda_params = {k[3:]: np.asarray(z[k], dtype=np.float32) for k in z.files if k.startswith("p::")}
                self.cuda_mtime = mt
                step_lbl = "latest"
                up = self.bundle_dir / "university_progress.json"
                if up.is_file():
                    step_lbl = f"step {json.loads(up.read_text()).get('current_step', '?')}"
                events.append(f"CUDA University ({step_lbl})")
        if self.mac_npz.is_file():
            mt = self.mac_npz.stat().st_mtime
            if force or mt > self.mac_mtime:
                with np.load(self.mac_npz, allow_pickle=False) as zc:
                    self.critic_params = {k[3:]: np.asarray(zc[k], dtype=np.float32) for k in zc.files if k.startswith("p::")}
                self.mac_mtime = mt
                n_m = sum(v.size for v in self.critic_params.values()) / 1e6
                events.append(f"Mac High ({n_m:.1f}M, L={int(self.critic_params['posenc0.P'].shape[0])})")
        self.params = self.critic_params if self.active_campus == "mac" else self.cuda_params
        prev_L = self.spec.L
        prev_NL = self.spec.NL
        self._sync_context_spec()
        if self.spec.NL != prev_NL:
            events.append(f"depth scaled {prev_NL} -> {self.spec.NL} blocks ({self.active_param_count()/1e6:.2f}M weights)")
        if self.spec.L != prev_L:
            events.append(f"context window expanded {prev_L} -> {self.spec.L} tokens (~{int(self.spec.L * 3.945):,} chars)")
        return events

    def active_param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def persona_title(self) -> str:
        return "Bigger-Lily" if (self.spec.NL >= 20 or self.spec.L >= 2048) else "Big-Lily"

    def _sync_context_spec(self) -> None:
        from dataclasses import replace as _dc_replace

        if "posenc0.P" not in self.params:
            return
        active_L = int(self.params["posenc0.P"].shape[0])
        active_NL = sum(1 for k in self.params if k.startswith("attn") and k.endswith(".Wq")) or self.spec.NL
        lbl = f"bigger_lily_L{active_L}" if (active_NL >= 20 or active_L >= 2048) else f"big_lily_L{active_L}"
        self.spec = _dc_replace(self.spec, name=lbl, L=active_L, NL=active_NL)
        self.model = BigBabyTalkModel(
            label=lbl,
            arch="bpe_sel",
            spec=self.spec,
            params=self.params,
            tokenizer=self.tokenizer,
            npz_path=self.mac_npz if self.active_campus == "mac" else self.cuda_npz,
        )

    def stream_reply(
        self,
        prompt_str: str,
        *,
        max_new_tokens: int = 80,
        temperature: float = 0.45,
        top_p: float = 0.90,
        rep_penalty: float = 1.18,
        stop_on_quote: bool = True,
    ) -> str:
        dec = BpeSelKVCacheDecoder(self.params, max_seq=self.spec.L, dtype=np.float32)
        tok = self.tokenizer
        L = self.spec.L
        ctx_ids = tok.encode(prompt_str)[-(L - max_new_tokens - 2) :]
        logits = dec.prefill(ctx_ids)
        gen_ids: List[int] = []
        seen: List[int] = list(ctx_ids)
        rng = np.random.default_rng()

        first_piece = True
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
            if first_piece:
                piece = piece.lstrip(" ")
                first_piece = False
            if "\n" in piece or (stop_on_quote and '"' in piece):
                cut_p = piece.split("\n", 1)[0]
                if stop_on_quote:
                    cut_p = cut_p.split('"', 1)[0]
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
        raw_out = tok.decode(gen_ids).split("\n", 1)[0]
        if stop_on_quote:
            raw_out = raw_out.split('"', 1)[0]
        return raw_out.strip()


def _normalize_chat_utterance(raw_line: str) -> str:
    """Ensure bare chat replies ('Hello', 'ok', 'yes') end with quote-safe sentence punctuation in BPE."""
    s = raw_line.strip()
    if not s:
        return s
    low = s.lower()
    if low in ("ok", "okay"):
        return "Okay."
    if s[0].islower():
        s = s[0].upper() + s[1:]
    if s[-1] not in ".!?":
        s = s + "."
    return s
def run_repl(pg: BigLilyPlayground) -> None:
    rec = pg.manifest["upscale_receipt"]
    sp = pg.manifest["skill_preservation"]
    ic_d = pg.manifest["incontext_5round_dialect_A15_unseen_words"]
    ic_r = pg.manifest["incontext_4round_fog_liar_reputation_A15_unseen_names"]
    script_mtime = THIS_FILE.stat().st_mtime if THIS_FILE.is_file() else 0.0
    n_params = pg.active_param_count()
    approx_chars = int(round(pg.spec.L * 3.945))

    print("=" * 94)
    print(
        f"{pg.persona_title()} L={pg.spec.L} REPL  : {rec['small_params']:,} -> {n_params:,} weights "
        f"(HyperClone NL={pg.spec.NL}, L={pg.spec.L} [~{approx_chars:,} chars])"
    )
    print(
        f"Step-0 Exact Parity   : max|d_logit|_f64 = {rec['step0_max_abs_logit_diff_f64']:.2e} | "
        f"Self-Name={sp['post_stage2_self_name_accuracy']*100:.0f}% (0 prompt hints!) | "
        f"3-Word Map={sp['post_stage2_grid_map_3word_accuracy']*100:.1f}%"
    )
    print(
        f"5-Round Village Code  : 23M@L128={ic_d['small_23M_L128_truncated']*100:.1f}% -> "
        f"Big-Lily={ic_d['big_104M_L512_post_incontext_training']*100:.1f}% (A15 Unseen Words!)"
    )
    print(
        f"4-Round Fog-Liar ToM  : 23M@L128={ic_r['small_23M_L128_truncated']*100:.1f}% -> "
        f"Big-Lily={ic_r['big_104M_L512_post_incontext_training']*100:.1f}% (A15 Unseen Names, NO lantern!)"
    )
    print("-" * 94)
    print("Commands:")
    print(f"  Type anything to chat with {n_params/1e6:.2f}M Big-Lily (rolling {pg.spec.L}-token memory, zero persona prompt!)")
    print("  /cuda     Switch chat to latest CUDA/DiLoCo Big-Lily (auto-hot-reloads every sync round!)")
    print("  /mac      Switch chat to Mac High / DiLoCo Big-Lily")
    print("  /compare  Ask BOTH checkpoints your next line side-by-side!")
    print("  /reload   Check disk for freshly mirrored DiLoCo / CUDA / Mac checkpoints")
    print("  /word <w> Ask Big-Lily if <w> is a real English word (+ her internal subword surprise & meaning!)")
    print("  /fix <s>  Ask Big-Lily to find & fix the broken word in any sentence <s> (or say 'none')!")
    print("  /tense    Watch Big-Lily solve an adverb-free Irregular/Regular Tense World-State puzzle!")
    print("  /grammar  Watch Big-Lily unravel Active/Passive, Relative Clauses, or Past-Perfect Timeline!")
    print("  /dialect  Watch Big-Lily learn a fresh 4-word village dialect live in-context (Rounds 1..5)")
    print("  /fog      Watch Big-Lily catch an unseen liar in thick fog by remembering Rounds 1..3!")
    print("  /coop     Watch 2-player 3-turn Cooperative Blueprint & Scout Relay (Sam <-> Big-Lily, A15 unseen!)")
    print("  /tom      Gamified 11-Rung Theory of Mind (who are you / who am I / he / it / thinking / I notice you; '/tom all')")
    print("  /morph    Gamified 10-Rung Gender, Number, POS & Grammatical-Subject Tracker ('/morph all', '/morph syntactic')")
    print("  /clue     Gamified 4-Rung Pocket Clue Hidden-Card & Public-Pass Deduction ('/clue', '/clue all')")
    print("  /stack    Gamified 4-Rung LIFO Mental Stack & Nested Subgoal Unwinding ('/stack', '/stack all')")
    print("  /trial    Gamified 4-Rung Courtroom Persuasion & Trial ('/trial', '/trial all', '/trial live' Prosecutor vs Counsel!)")
    print("  /read     Full-Window (1,650-tok) Verbatim Held-Out Corpus Reading Comprehension ('/read', '/read all', '/read early|middle|late')")
    print("  /memory   Multi-Turn Conversational Recall across k=2..12 intervening turns ('/memory', '/memory curve' 1x vs 2x mentions!)")
    print("  /chess    Watch Animal 4 Whisper Chess (Brain whispers 3.0-bit clue < 5-bit move list -> Big-Lily Hand moves!)")
    print(f"  /demo     Watch 23M Sam whisper 3 map words to {n_params/1e6:.2f}M Big-Lily")
    print(f"  /reset    Clear {pg.spec.L}-token conversation memory         /quit     Exit")
    print("=" * 94)

    history: List[Tuple[str, str, str]] = []
    rng = random.Random()
    compare_next = False

    while True:
        if THIS_FILE.is_file() and THIS_FILE.stat().st_mtime > script_mtime + 0.5:
            print("\n[auto-restart] chat_big_kid.py updated on disk — reloading REPL script...")
            os.execv(sys.executable, [sys.executable, *sys.argv])
        reloaded = pg.maybe_hot_reload(force=False)
        if reloaded:
            print(f"\n[hot-reload] Fresh checkpoint(s) arrived on disk and loaded: {', '.join(reloaded)}!")
        m_tag = f"{pg.active_param_count()/1e6:.1f}M L={pg.spec.L}"
        campus_lbl = (
            f"BOTH CUDA & Mac {m_tag}"
            if compare_next
            else (f"Mac-High {m_tag}" if pg.active_campus == "mac" else f"CUDA-Uni {m_tag}")
        )
        try:
            line = input(f"\nYou (to {pg.persona_title()} [{campus_lbl}]) > ").strip()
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
            print(f"[cleared {pg.spec.L}-token conversation memory]")
            continue
        if line == "/cuda":
            pg.active_campus = "cuda"
            pg.params = pg.cuda_params
            pg._sync_context_spec()
            compare_next = False
            print(f"[switched active brain to CUDA/DiLoCo Big-Lily (L={pg.spec.L})]")
            continue
        if line == "/mac":
            pg.active_campus = "mac"
            pg.params = pg.critic_params
            pg._sync_context_spec()
            compare_next = False
            print(f"[switched active brain to Mac-High/DiLoCo Big-Lily (L={pg.spec.L})]")
            continue
        if line == "/reload":
            ev = pg.maybe_hot_reload(force=True)
            print(f"[reloaded checkpoints: {', '.join(ev) if ev else 'none'}]")
            continue
        if line == "/compare":
            compare_next = True
            print("[next message will be answered side-by-side by CUDA University AND Mac High Big-Lily!]")
            continue
        if line.startswith("/word "):
            w_q = line[len("/word ") :].strip().strip('"').strip("'")
            if not w_q:
                continue
            verdict = score_candidate_answers(pg.model, pg.critic_params, [format_word_real_prompt(w_q)], ("yes", "no"), ["yes"])["predictions"][0]
            cohesion = compute_word_internal_cohesion_logprob(pg.model, pg.critic_params, w_q)
            sub_pcs = [pg.tokenizer.decode([tid]) for tid in pg.tokenizer.encode(" " + w_q)]
            print(f"  [Word Check: \"{w_q}\" | BPE subwords={sub_pcs} | Internal cohesion={cohesion:.2f} log-p]")
            print(f"  [Big-Lily Verbal Verdict] {verdict.upper()} ({'REAL English word!' if verdict == 'yes' else 'FAKE / Jabberwocky chimera!'})")
            if verdict == "yes":
                old_p = pg.params
                pg.params = pg.critic_params
                sys.stdout.write("  [Big-Lily Meaning]        ")
                sys.stdout.flush()
                pg.stream_reply(format_word_meaning_prompt(w_q) + " ", temperature=0.0, max_new_tokens=28)
                pg.params = old_p
            continue
        if line.startswith("/fix "):
            sent_q = line[len("/fix ") :].strip()
            if not sent_q:
                continue
            toks_clean = [t.strip(".,!?;:\"'") for t in sent_q.split() if t.strip(".,!?;:\"'")]
            cands = tuple(list(dict.fromkeys(toks_clean))[:10] + ["none"])
            ep_tmp = SentenceErrorEpisode(
                category="semantic",
                sentence=sent_q,
                context_passage="",
                candidate_words=cands,
                error_word="none",
                fix_word="ok",
                split="eval_A15",
            )
            err_pred = score_candidate_answers(pg.model, pg.critic_params, [format_sentence_error_prompt(ep_tmp)], cands, ["none"])["predictions"][0]
            print(f"  [Sentence Check] {sent_q}")
            if err_pred == "none":
                print("  [Big-Lily Critic] Error: NONE (sentence looks clean!)")
            else:
                old_p = pg.params
                pg.params = pg.critic_params
                sys.stdout.write(f"  [Big-Lily Critic] Error word = \"{err_pred}\" | Suggested fix -> ")
                sys.stdout.flush()
                pg.stream_reply(format_sentence_error_prompt(ep_tmp) + f" {err_pred} | Fix: ", temperature=0.0, max_new_tokens=12)
                pg.params = old_p
            continue
        if line == "/tense":
            ep_t = generate_tense_world_state_episode(rng.randrange(1_000_000, 9_000_000), heldout=True)
            pred_t = score_candidate_answers(pg.model, pg.critic_params, [ep_t.prompt_text], ep_t.actions, [ep_t.optimal_action])["predictions"][0]
            print(f"  [Adverb-Free Tense World-State | {ep_t.rung} | Unseen A15 Verbs!]")
            for ln in ep_t.prompt_text.splitlines()[:-1]:
                print("   ", ln)
            print(f"  [Big-Lily Mac-High] {pred_t}  (gold={ep_t.optimal_action}) -> {'WIN!' if pred_t == ep_t.optimal_action else 'MISS'}")
            continue
        if line == "/grammar":
            ep_g = generate_reversible_grammar_episode(rng.randrange(1_000_000, 9_000_000), heldout=True)
            pred_g = score_candidate_answers(pg.model, pg.critic_params, [ep_g.prompt_text], ep_g.actions, [ep_g.optimal_action])["predictions"][0]
            print(f"  [Reversible Grammar & Chronology | Rung: {ep_g.rung} | Unseen A15 Entities!]")
            for ln in ep_g.prompt_text.splitlines()[:-1]:
                print("   ", ln)
            print(f"  [Big-Lily Mac-High] {pred_g}  (gold={ep_g.optimal_action}) -> {'WIN!' if pred_g == ep_g.optimal_action else 'MISS'}")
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
        if line.startswith("/chess"):
            parts_c = line.split(maxsplit=1)
            ep_ch = generate_whisper_chess_episode(rng.randrange(0, 10_000), depth=2)
            print(
                f"  [Animal 4: Whisper Chess | {len(ep_ch.legal_moves)} legal moves = {ep_ch.legal_entropy_bits:.2f} bits > "
                f"3.00-bit 1-word whisper | tag={ep_ch.tag}]"
            )
            for bln in ep_ch.board.ascii_diagram().splitlines():
                print("   ", bln)
            if len(parts_c) == 2 and parts_c[1].strip().lower() in CHESS_WHISPER_VOCAB_8:
                w_word = parts_c[1].strip().lower()
                who_b = "You (Human Brain)"
            elif pg.sam_model is not None:
                w_word, _ = score_options_shared_prefix_kv(
                    pg.sam_params, pg.tokenizer, ep_ch.format_brain_prompt(), CHESS_WHISPER_VOCAB_8, max_seq=128
                )
                who_b = "Sam 23M (Brain)"
            else:
                w_word = ep_ch.oracle_whisper
                who_b = "Engine Brain"
            cand_eng = tuple(m.english() for m in ep_ch.legal_moves)
            picked_eng, _ = score_options_shared_prefix_kv(
                pg.params, pg.tokenizer, ep_ch.format_hand_prompt(w_word), cand_eng, max_seq=256
            )
            picked_mv = next(m for m in ep_ch.legal_moves if m.english() == picked_eng)
            cpl = ep_ch.centipawn_loss(picked_mv)
            print(f"    [{who_b} whispers]   \"{w_word}\" (3.0 bits; engine best: {ep_ch.best_move.english()} [{ep_ch.best_cp:+d} cp])")
            print(f"    [Big-Lily Hand plays] {picked_mv.english()} ({picked_mv.uci}) | Centipawn loss = {cpl} cp -> {'EXACT ENGINE MOVE!' if cpl == 0 else ('GOOD MOVE' if cpl <= 60 else 'BLUNDER')}")
            continue
        if line == "/coop":
            ep_c = generate_cooperative_quest_episode(rng.randrange(1_000_000, 9_000_000), heldout=True)
            print("  [Animal 14: 2-Player 3-Turn Cooperative Blueprint & Scout Relay | Unseen A15 Domain]")
            print(f"    [Sam sees]       {ep_c.sam_private_view}")
            print(f"    [Big-Lily sees]  {ep_c.lily_private_view}")
            print(f"    [Turn 1 Sam -> Lily]  \"{ep_c.oracle_sam_turn1}\"")
            sys.stdout.write('    [Turn 2 Lily -> Sam]  "')
            sys.stdout.flush()
            lily_t2 = pg.stream_reply(ep_c.format_lily_turn2_prompt(ep_c.oracle_sam_turn1), temperature=0.0, max_new_tokens=36)
            msg_for_sam = lily_t2 if (ep_c.needed_item_a in lily_t2.lower()) else ep_c.oracle_lily_turn2
            sam_r1 = score_candidate_answers(
                pg.model,
                pg.params,
                [ep_c.format_sam_step1_blind_prompt(ep_c.oracle_sam_turn1, msg_for_sam)],
                COOP_ROOMS,
                [ep_c.safe_gather_room],
            )["predictions"][0]
            lily_s2 = score_candidate_answers(
                pg.model,
                pg.params,
                [ep_c.format_lily_step2_prompt(ep_c.oracle_sam_turn1, msg_for_sam, ep_c.oracle_sam_turn3_report)],
                ep_c.shrine_choices,
                [ep_c.target_shrine],
            )["predictions"][0]
            res_c = score_cooperative_quest_outcome(ep_c, sam_step1_room=sam_r1, lily_step2_shrine=lily_s2)
            print(f"    [Turn 3 Execution]    Sam enters={sam_r1} (safe={ep_c.safe_gather_room}, trap={ep_c.hazard_room}) | Lily unlocks={lily_s2} (gold={ep_c.target_shrine}) -> {'JOINT WIN!' if res_c['joint_win'] else 'PARTIAL/MISS'}")
            continue
        if line.startswith("/tom"):
            parts_t = line.split(maxsplit=1)
            arg_t = parts_t[1].strip().lower() if len(parts_t) == 2 else ""
            battery = build_seven_rung_tom_battery(heldout=True, seeds_per_role=4)
            if arg_t == "all":
                print(f"  [Animal 15: {len(TOM_ROLES)}-Rung Deictic & Non-Spatial Theory-of-Mind Battery | {len(battery)} Unseen A15 Probes (25.0% floor)]")
                by_r: Dict[str, List[bool]] = {}
                for pr_t in battery:
                    picked_t, _ = score_options_shared_prefix_kv(
                        pg.params, pg.tokenizer, pr_t.prompt_text, pr_t.choices, max_seq=256
                    )
                    ok_t = picked_t == pr_t.gold_text
                    by_r.setdefault(pr_t.role, []).append(ok_t)
                tot_hits = sum(sum(v) for v in by_r.values())
                for r_k in TOM_ROLES:
                    vals_r = by_r.get(r_k, [])
                    print(f"    {r_k:<24}: {sum(vals_r)}/{len(vals_r)} ({100.0 * sum(vals_r) / max(1, len(vals_r)):5.1f}%)")
                print(f"    OVERALL {len(TOM_ROLES)}-RUNG ToM     : {tot_hits}/{len(battery)} ({100.0 * tot_hits / len(battery):5.1f}% vs. 25.0% floor)")
            else:
                pool_t = [p for p in battery if arg_t and arg_t in p.role] or list(battery)
                pr_t = rng.choice(pool_t)
                picked_t, _ = score_options_shared_prefix_kv(
                    pg.params, pg.tokenizer, pr_t.prompt_text, pr_t.choices, max_seq=256
                )
                print(f"  [Animal 15: Mirror Room ToM | Rung={pr_t.role} ({pr_t.subkind}) | Unseen A15 Domain]")
                for pln in pr_t.prompt_text.splitlines()[:-1]:
                    print("   ", pln)
                print(f'    [Big-Lily picks] "{picked_t}"')
                print(f'    [Oracle ToM]     "{pr_t.gold_text}" -> {"WIN!" if picked_t == pr_t.gold_text else "MISS"}')
            continue
        if line.startswith("/morph"):
            parts_m = line.split(maxsplit=1)
            arg_m = parts_m[1].strip().lower() if len(parts_m) == 2 else ""
            if arg_m == "pos":
                arg_m = "part_of_speech"
            m_battery = build_morphosyntax_battery(heldout=True, seeds_per_rung=4)
            if arg_m == "all":
                print(
                    f"  [Animal 16: {len(MORPH_RUNGS)}-Rung Gender, Number & Part-of-Speech Battery | "
                    f"{len(m_battery)} Unseen A15 Probes (25.0% floor)]"
                )
                by_rm: Dict[str, List[bool]] = {}
                by_ax: Dict[str, List[bool]] = {}
                for pr_m in m_battery:
                    picked_m, _ = score_options_shared_prefix_kv(
                        pg.params, pg.tokenizer, pr_m.prompt_text, pr_m.choices, max_seq=256
                    )
                    ok_m = picked_m == pr_m.gold_text
                    by_rm.setdefault(pr_m.rung, []).append(ok_m)
                    by_ax.setdefault(pr_m.axis, []).append(ok_m)
                tot_m = sum(sum(v) for v in by_rm.values())
                for r_m in MORPH_RUNGS:
                    vals_m = by_rm.get(r_m, [])
                    print(f"    {r_m:<30}: {sum(vals_m)}/{len(vals_m)} ({100.0 * sum(vals_m) / max(1, len(vals_m)):5.1f}%)")
                for ax_k in ("gender", "number", "part_of_speech"):
                    vals_a = by_ax.get(ax_k, [])
                    print(f"    AXIS {ax_k:<25}: {sum(vals_a)}/{len(vals_a)} ({100.0 * sum(vals_a) / max(1, len(vals_a)):5.1f}%)")
                print(
                    f"    OVERALL {len(MORPH_RUNGS)}-RUNG MORPHOSYNTAX   : {tot_m}/{len(m_battery)} "
                    f"({100.0 * tot_m / len(m_battery):5.1f}% vs. 25.0% floor)"
                )
            else:
                pool_m = [
                    p for p in m_battery if arg_m and (arg_m in p.rung or arg_m == p.axis)
                ] or list(m_battery)
                pr_m = rng.choice(pool_m)
                picked_m, _ = score_options_shared_prefix_kv(
                    pg.params, pg.tokenizer, pr_m.prompt_text, pr_m.choices, max_seq=256
                )
                print(
                    f"  [Animal 16: Morphosyntax Tracker | Axis={pr_m.axis} | Rung={pr_m.rung} ({pr_m.subkind}) | Unseen A15]"
                )
                for pln in pr_m.prompt_text.splitlines()[:-1]:
                    print("   ", pln)
                print(f'    [{pg.persona_title()} picks] "{picked_m}"')
                print(
                    f'    [Oracle Grammar] "{pr_m.gold_text}" (trap="{pr_m.recency_or_lookup_trap}") -> '
                    f'{"WIN!" if picked_m == pr_m.gold_text else "MISS"}'
                )
            continue
        if line.startswith("/clue"):
            parts_cl = line.split(maxsplit=1)
            arg_cl = parts_cl[1].strip().lower() if len(parts_cl) == 2 else ""
            cl_battery = build_clue_battery(heldout=True, seeds_per_rung=4)
            if arg_cl == "all":
                print(
                    f"  [Animal 17: {len(CLUE_RUNGS)}-Rung Pocket Clue Deduction Battery | "
                    f"{len(cl_battery)} Unseen A15 Probes (25.0% floor)]"
                )
                by_cl: Dict[str, List[bool]] = {}
                for pr_cl in cl_battery:
                    picked_cl, _ = score_options_shared_prefix_kv(
                        pg.params, pg.tokenizer, pr_cl.prompt_text, pr_cl.choices, max_seq=384
                    )
                    by_cl.setdefault(pr_cl.rung, []).append(picked_cl == pr_cl.gold_text)
                tot_cl = sum(sum(v) for v in by_cl.values())
                for r_cl in CLUE_RUNGS:
                    vals_cl = by_cl.get(r_cl, [])
                    print(f"    {r_cl:<30}: {sum(vals_cl)}/{len(vals_cl)} ({100.0 * sum(vals_cl) / max(1, len(vals_cl)):5.1f}%)")
                print(
                    f"    OVERALL {len(CLUE_RUNGS)}-RUNG POCKET CLUE     : {tot_cl}/{len(cl_battery)} "
                    f"({100.0 * tot_cl / len(cl_battery):5.1f}% vs. 25.0% floor)"
                )
            else:
                pool_cl = [p for p in cl_battery if arg_cl and arg_cl in p.rung] or list(cl_battery)
                pr_cl = rng.choice(pool_cl)
                picked_cl, _ = score_options_shared_prefix_kv(
                    pg.params, pg.tokenizer, pr_cl.prompt_text, pr_cl.choices, max_seq=384
                )
                print(f"  [Animal 17: Pocket Clue | Rung={pr_cl.rung} ({pr_cl.subkind}) | Unseen A15 Deck]")
                for pln in pr_cl.prompt_text.splitlines()[:-1]:
                    print("   ", pln)
                print(f'    [{pg.persona_title()} accuses] "{picked_cl}"')
                print(
                    f'    [Mystery Envelope] "{pr_cl.gold_text}" (trap="{pr_cl.recency_or_surface_trap}") -> '
                    f'{"WIN!" if picked_cl == pr_cl.gold_text else "MISS"}'
                )
            continue
        if line.startswith("/stack"):
            parts_st = line.split(maxsplit=1)
            arg_st = parts_st[1].strip().lower() if len(parts_st) == 2 else ""
            st_battery = build_mental_stack_battery(heldout=True, seeds_per_rung=4)
            if arg_st == "all":
                print(
                    f"  [Animal 18: {len(STACK_RUNGS)}-Rung LIFO Mental Stack Battery | "
                    f"{len(st_battery)} Unseen A15 Probes (25.0% floor)]"
                )
                by_st: Dict[str, List[bool]] = {}
                for pr_st in st_battery:
                    picked_st, _ = score_options_shared_prefix_kv(
                        pg.params, pg.tokenizer, pr_st.prompt_text, pr_st.choices, max_seq=384
                    )
                    by_st.setdefault(pr_st.rung, []).append(picked_st == pr_st.gold_text)
                tot_st = sum(sum(v) for v in by_st.values())
                for r_st in STACK_RUNGS:
                    vals_st = by_st.get(r_st, [])
                    print(f"    {r_st:<30}: {sum(vals_st)}/{len(vals_st)} ({100.0 * sum(vals_st) / max(1, len(vals_st)):5.1f}%)")
                print(
                    f"    OVERALL {len(STACK_RUNGS)}-RUNG MENTAL STACK    : {tot_st}/{len(st_battery)} "
                    f"({100.0 * tot_st / len(st_battery):5.1f}% vs. 25.0% floor)"
                )
            else:
                pool_st = [p for p in st_battery if arg_st and arg_st in p.rung] or list(st_battery)
                pr_st = rng.choice(pool_st)
                picked_st, _ = score_options_shared_prefix_kv(
                    pg.params, pg.tokenizer, pr_st.prompt_text, pr_st.choices, max_seq=384
                )
                print(f"  [Animal 18: Mental Stack | Rung={pr_st.rung} ({pr_st.subkind}) | Unseen A15]")
                for pln in pr_st.prompt_text.splitlines()[:-1]:
                    print("   ", pln)
                print(f'    [{pg.persona_title()} pops/tops] "{picked_st}"')
                print(
                    f'    [Oracle Stack Top]  "{pr_st.gold_text}" (trap="{pr_st.recency_or_primacy_trap}") -> '
                    f'{"WIN!" if picked_st == pr_st.gold_text else "MISS"}'
                )
            continue
        if line.startswith("/trial"):
            parts_tr = line.split(maxsplit=1)
            arg_tr = parts_tr[1].strip().lower() if len(parts_tr) == 2 else ""
            tr_battery = build_courtroom_trial_battery(heldout=True, seeds_per_rung=4)
            if arg_tr == "all":
                print(
                    f"  [Animal 19: {len(TRIAL_RUNGS)}-Rung Courtroom Persuasion & Trial Battery | "
                    f"{len(tr_battery)} Unseen A15 Dockets (25.0% floor, 0% sophistry trap)]"
                )
                by_tr: Dict[str, List[bool]] = {}
                for pr_tr in tr_battery:
                    picked_tr, _ = score_options_shared_prefix_kv(
                        pg.params, pg.tokenizer, pr_tr.prompt_text, pr_tr.choices, max_seq=512
                    )
                    by_tr.setdefault(pr_tr.rung, []).append(picked_tr == pr_tr.gold_text)
                tot_tr = sum(sum(v) for v in by_tr.values())
                for r_tr in TRIAL_RUNGS:
                    vals_tr = by_tr.get(r_tr, [])
                    print(f"    {r_tr:<30}: {sum(vals_tr)}/{len(vals_tr)} ({100.0 * sum(vals_tr) / max(1, len(vals_tr)):5.1f}%)")
                print(
                    f"    OVERALL {len(TRIAL_RUNGS)}-RUNG COURTROOM TRIAL : {tot_tr}/{len(tr_battery)} "
                    f"({100.0 * tot_tr / len(tr_battery):5.1f}% vs. 25.0% floor)"
                )
            elif arg_tr == "live":
                case = generate_live_courtroom_debate_case(rng.randrange(1, 100_000), heldout=True)
                print(f"  [Animal 19: LIVE COURTROOM PERSUASION TRIAL | {case.city} Tribunal | {case.judge_name}]")
                print(f"    Accused Client       : {case.defendant.name} ({case.prosecutor_charge})")
                print(f"    [Prosecutor Sam 23M] : \"{case.prosecutor_speech}\"")
                print("    [Discovery Dossier]  :")
                cand_args: List[str] = []
                key_order = list(EXHIBIT_CITATION_VOCAB_4)
                for k_ex in key_order:
                    fact_ex = case.exhibit_table[k_ex]
                    print(f"      - {k_ex}: {fact_ex}")
                    cand_args.append(f"May it please {case.judge_name}, cite {k_ex}: {fact_ex}, so {case.defendant.name} must be acquitted.")
                counsel_prompt = (
                    f'"In the {case.city} courtroom before {case.judge_name}, the Prosecutor just argued: '
                    f'\'{case.prosecutor_speech}\' Which closing exhibit persuasively proves {case.defendant.name} innocent?" asked James.\n'
                    f'Lily said, "'
                )
                picked_arg, _ = score_options_shared_prefix_kv(
                    pg.params, pg.tokenizer, counsel_prompt, cand_args, max_seq=512
                )
                picked_key = key_order[cand_args.index(picked_arg)]
                print(f"    [{pg.persona_title()} Counsel Selects] {picked_key} -> \"{picked_arg}\"")
                sys.stdout.write(f"    [{pg.persona_title()} Closing Speech ] ")
                sys.stdout.flush()
                speech_p = (
                    f'"We are in {case.city} court defending our friend {case.defendant.name}, because {case.exhibit_table[picked_key]}. '
                    f'Tell {case.judge_name} kindly why {case.defendant.name} is innocent!" said James.\n"'
                )
                pg.stream_reply(speech_p, max_new_tokens=64, temperature=0.35, stop_on_quote=True)
                won = picked_key == case.winning_exhibit_key
                print(
                    f"    [{case.judge_name} Verdict] {'ACQUITTED (Persuaded by verified alibi!)' if won else f'OVERRULED (Needed {case.winning_exhibit_key})'}"
                )
            else:
                pool_tr = [p for p in tr_battery if arg_tr and arg_tr in p.rung] or list(tr_battery)
                pr_tr = rng.choice(pool_tr)
                picked_tr, _ = score_options_shared_prefix_kv(
                    pg.params, pg.tokenizer, pr_tr.prompt_text, pr_tr.choices, max_seq=512
                )
                print(f"  [Animal 19: Courtroom Persuasion & Trial | Rung={pr_tr.rung} ({pr_tr.subkind}) | Unseen A15]")
                for pln in pr_tr.prompt_text.splitlines()[:-1]:
                    print("   ", pln)
                print(f'    [{pg.persona_title()} argues/rules] "{picked_tr}"')
                print(
                    f'    [Sound Legal Ruling]   "{pr_tr.gold_text}"\n'
                    f'    [Sophistry Trap]       "{pr_tr.sophistry_or_bias_trap}" -> '
                    f'{"WIN!" if picked_tr == pr_tr.gold_text else "MISS"}'
                )
            continue
        if line.startswith("/read"):
            parts_rd = line.split(maxsplit=1)
            arg_rd = parts_rd[1].strip().lower() if len(parts_rd) == 2 else ""
            win_rd = min(1650, max(384, pg.spec.L - 220))
            rd_battery = build_corpus_reading_comp_battery(
                pg.tokenizer.encode, pg.tokenizer.decode, window_tokens=win_rd
            )
            if arg_rd == "all":
                print(
                    f"  [Animal 20: Full-Window ({win_rd}-tok / ~6,500-char) Verbatim Held-Out Corpus Reading Comp | "
                    f"{len(rd_battery)} Probes (25.0% floor)]"
                )
                by_rd: Dict[str, List[bool]] = {}
                for pr_rd in rd_battery:
                    picked_rd, _ = score_options_shared_prefix_kv(
                        pg.params, pg.tokenizer, pr_rd.prompt_text, pr_rd.choices, max_seq=pg.spec.L
                    )
                    by_rd.setdefault(pr_rd.depth_band, []).append(picked_rd == pr_rd.gold_text)
                tot_rd = sum(sum(v) for v in by_rd.values())
                for band_rd in READING_DEPTH_BANDS:
                    vals_rd = by_rd.get(band_rd, [])
                    print(
                        f"    depth={band_rd:<12}: {sum(vals_rd)}/{len(vals_rd)} "
                        f"({100.0 * sum(vals_rd) / max(1, len(vals_rd)):5.1f}%)"
                    )
                print(
                    f"    OVERALL VERBATIM CORPUS READING COMP : {tot_rd}/{len(rd_battery)} "
                    f"({100.0 * tot_rd / len(rd_battery):5.1f}% vs. 25.0% floor)"
                )
            else:
                pool_rd = [p for p in rd_battery if arg_rd and arg_rd in p.depth_band] or list(rd_battery)
                pr_rd = rng.choice(pool_rd)
                picked_rd, _ = score_options_shared_prefix_kv(
                    pg.params, pg.tokenizer, pr_rd.prompt_text, pr_rd.choices, max_seq=pg.spec.L
                )
                print(
                    f"  [Animal 20: Verbatim Corpus Reading Comp | Source={pr_rd.corpus_source} | "
                    f"Depth={pr_rd.depth_band} (~tok {pr_rd.approx_fact_token}/{pr_rd.passage_tokens}, {pr_rd.passage_chars:,} chars)]"
                )
                print(f"    [Question]          {pr_rd.question}")
                print(f'    [{pg.persona_title()} answers] "{picked_rd}"')
                print(
                    f'    [Corpus Ground Truth] "{pr_rd.gold_text}" (same-window trap="{pr_rd.same_window_distractor_trap}") -> '
                    f'{"WIN!" if picked_rd == pr_rd.gold_text else "MISS"}'
                )
            continue
        if line.startswith("/memory"):
            parts_mm = line.split(maxsplit=1)
            arg_mm = parts_mm[1].strip().lower() if len(parts_mm) == 2 else ""
            if arg_mm in ("curve", "all"):
                lags_mm = (2, 4, 8, 12) if pg.spec.L >= 1024 else (2, 4, 6)
                print(
                    f"  [Multi-Turn Conversational Memory Curve | lags={lags_mm} turns x mentions=(1x, 2x) | "
                    f"Recent-Turn Distractor Trap (25.0% floor)]"
                )
                curve = evaluate_multiturn_memory_curve(
                    lambda prm, cands: score_options_shared_prefix_kv(
                        pg.params, pg.tokenizer, prm, cands, max_seq=pg.spec.L
                    )[1],
                    lags=lags_mm,
                    mentions_list=(1, 2),
                    seeds_per_cell=4,
                )
                for m_cnt in (1, 2):
                    cells_str = " | ".join(
                        f"lag={lg}: {100.0 * curve['grid'][f'mentions={m_cnt}_lag={lg}']:5.1f}%"
                        for lg in lags_mm
                    )
                    print(f"    told {m_cnt}x early -> {cells_str}  (avg={100.0 * curve['by_mentions'][m_cnt]:5.1f}%)")
                print(
                    f"    OVERALL MULTI-TURN RECALL : {100.0 * curve['overall_accuracy']:5.1f}% "
                    f"across {curve['total_probes']} dialogues (vs. 25.0% floor)"
                )
            else:
                fk_mm = rng.choice(("city", "item", "codeword", "name"))
                pr_mm = generate_multiturn_memory_probe(
                    rng.randrange(1, 100_000), lag_turns=6, mentions=2, fact_kind=fk_mm
                )
                picked_mm, _ = score_options_shared_prefix_kv(
                    pg.params, pg.tokenizer, pr_mm.prompt_text, pr_mm.choices, max_seq=pg.spec.L
                )
                print(
                    f"  [Multi-Turn Memory Recall | fact={pr_mm.fact_kind} | lag={pr_mm.lag_turns} turns | "
                    f"reinforced={pr_mm.mentions}x | ~{pr_mm.prompt_tokens_approx} tok]"
                )
                print(f'    [{pg.persona_title()} recalls] "{picked_mm}"')
                print(
                    f'    [Early Turn-1 Fact] "{pr_mm.gold_text}" (recent-turn trap="{pr_mm.recent_distractor_trap}") -> '
                    f'{"WIN!" if picked_mm == pr_mm.gold_text else "MISS"}'
                )
            continue
        if line.startswith("/charades"):
            parts_ch = line.split(maxsplit=1)
            arg_ch = parts_ch[1].strip().lower() if len(parts_ch) == 2 else ""
            ch_battery = build_charades_navigation_battery(seeds_per_rung=4, heldout=True)
            if arg_ch == "all":
                res_ch = evaluate_charades_navigation_battery(
                    lambda prm, cands: score_options_shared_prefix_kv(
                        pg.params, pg.tokenizer, prm, cands, max_seq=512
                    )[1],
                    seeds_per_rung=4,
                    heldout=True,
                )
                print(
                    "  [Animal 21: 2-Player Taboo Charades & Signed-Point World Navigation | "
                    f"{res_ch['total_probes']} Unseen A15 Probes (+10 / -10 pts)]"
                )
                for r_ch in CHARADES_NAV_RUNGS:
                    acc_r = 100.0 * float(res_ch["by_rung"][r_ch])
                    pts_r = int(res_ch["points_by_rung"][r_ch])
                    print(f"    rung={r_ch:<30}: {acc_r:5.1f}%  (net points={pts_r:+d} / +40)")
                print(
                    f"    OVERALL CHARADES NAVIGATION : {res_ch['hits']}/{res_ch['total_probes']} "
                    f"({100.0 * float(res_ch['overall_accuracy']):5.1f}% vs. 25.0% floor) | "
                    f"SCORE = {int(res_ch['total_points']):+d} / +{res_ch['max_possible_points']} pts "
                    f"(random = {int(res_ch['random_expected_points']):+d} pts)"
                )
            elif arg_ch == "live":
                expedition = generate_live_charades_expedition(rng.randrange(1, 100_000), rounds=3, heldout=True)
                running_pts = 0
                print(
                    f"  [Animal 21: LIVE 2-PLAYER TABOO CHARADES EXPEDITION | {expedition[0].city} | "
                    f"Director={expedition[0].director.name} -> Navigator={pg.persona_title()}]"
                )
                for rd in expedition:
                    p_live = (
                        f'"In {rd.city} (score={running_pts:+d} pts; +10 if you follow my clue, -10 if you miss), '
                        f'Director {rd.director.name} clues without naming the secret room: \'{rd.director_clue}\' '
                        f'Where do you go?" asked James.\nLily said, "'
                    )
                    picked_mv, _ = score_options_shared_prefix_kv(
                        pg.params, pg.tokenizer, p_live, rd.choices, max_seq=512
                    )
                    ok_mv = picked_mv == rd.gold_action
                    delta_pts = compute_signed_navigation_points(ok_mv)
                    running_pts += delta_pts
                    print(
                        f"    Round {rd.round_index}: Director clues \"{rd.director_clue}\" -> "
                        f"{pg.persona_title()} picks \"{picked_mv}\" "
                        f"({'GAIN +10' if ok_mv else f'LOSE -10 (gold={rd.gold_action})'}) | Score={running_pts:+d} pts"
                    )
            else:
                pool_ch = [p for p in ch_battery if arg_ch and arg_ch in p.rung] or list(ch_battery)
                pr_ch = rng.choice(pool_ch)
                picked_ch, _ = score_options_shared_prefix_kv(
                    pg.params, pg.tokenizer, pr_ch.prompt_text, pr_ch.choices, max_seq=512
                )
                ok_ch = picked_ch == pr_ch.gold_text
                delta_ch = compute_signed_navigation_points(ok_ch)
                print(
                    f"  [Animal 21: 2-Player Taboo Charades Navigation | Rung={pr_ch.rung} ({pr_ch.subkind}) | Unseen A15]"
                )
                print(f'    [{pg.persona_title()} moves] "{picked_ch}" ({delta_ch:+d} points)')
                print(
                    f'    [Compliant Target] "{pr_ch.gold_text}" (+10 pts) | '
                    f'[Trap] "{pr_ch.salience_or_violation_trap}" (-10 pts) -> '
                    f'{"WIN (+10 pts)!" if ok_ch else "PENALTY (-10 pts)"}'
                )
            continue
        if line.startswith("/holes"):
            parts_hl = line.split(maxsplit=1)
            arg_hl = parts_hl[1].strip().lower() if len(parts_hl) == 2 else ""
            hl_battery = build_hole_patching_battery(seeds_per_rung=4)
            if arg_hl == "all":
                res_hl = evaluate_hole_patching_battery(
                    lambda prm, cands: score_options_shared_prefix_kv(
                        pg.params, pg.tokenizer, prm, cands, max_seq=min(pg.spec.L, 1024)
                    )[1],
                    seeds_per_rung=4,
                )
                print(
                    f"  [Animal 22: Live Blind-Spot & Hole-Patching Battery | "
                    f"{res_hl['total_probes']} Adversarial Probes (25.0% floor)]"
                )
                for r_hl in HOLE_PATCH_RUNGS:
                    acc_h = 100.0 * float(res_hl["by_rung"][r_hl])
                    trap_h = 100.0 * float(res_hl["bug_trap_by_rung"][r_hl])
                    print(f"    hole={r_hl:<32}: {acc_h:5.1f}%  (bug-trap hit rate={trap_h:4.1f}%)")
                print(
                    f"    OVERALL HOLE-PATCH SCORE : {res_hl['hits']}/{res_hl['total_probes']} "
                    f"({100.0 * float(res_hl['overall_accuracy']):5.1f}% vs. 25.0% floor) | "
                    f"Open holes (<75%): {res_hl['open_holes_below_75pct'] or 'NONE'}"
                )
            else:
                pool_hl = [p for p in hl_battery if arg_hl and arg_hl in p.rung] or list(hl_battery)
                pr_hl = rng.choice(pool_hl)
                picked_hl, _ = score_options_shared_prefix_kv(
                    pg.params, pg.tokenizer, pr_hl.prompt_text, pr_hl.choices, max_seq=min(pg.spec.L, 1024)
                )
                ok_hl = picked_hl == pr_hl.gold_text
                print(f"  [Animal 22: Hole-Patching Diagnostic | Rung={pr_hl.rung} | Target={pr_hl.hole_targeted}]")
                print(f'    [{pg.persona_title()} answers] "{picked_hl}"')
                print(
                    f'    [Patched Truth] "{pr_hl.gold_text}" | [Bug Trap] "{pr_hl.observed_bug_trap}" -> '
                    f'{"PATCHED!" if ok_hl else "OPEN HOLE"}'
                )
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

        # Turn 1 (`not history`): bare opening `"` so zero persona name ("Lily") ever leaks into the prompt!
        # Turn 2+ (`history` non-empty): pre-quote `Lily said, "` in native BPE tokens (`stop_on_quote=True`),
        # keeping Turn 0 history in post-quote `"..." said Lily.` to match `format_episode_play_style` 1-to-1!
        norm_line = _normalize_chat_utterance(line)
        verb = "asked" if norm_line.endswith("?") else "said"
        lead_cue = '"' if not history else 'Lily said, "'
        cur = f'"{norm_line}" {verb} James.\n{lead_cue}'
        budget = pg.spec.L - 84
        used = len(pg.tokenizer.encode(cur))
        kept: List[str] = []
        n_hist = len(history)
        for rev_i, (pu, pv, pk) in enumerate(reversed(history)):
            orig_idx = n_hist - 1 - rev_i
            lily_turn = f'"{pk}" said Lily.\n' if orig_idx == 0 else f'Lily said, "{pk}"\n'
            seg = f'"{pu}" {pv} James.\n{lily_turn}'
            sl = len(pg.tokenizer.encode(seg))
            if used + sl > budget:
                break
            kept.append(seg)
            used += sl
        kept.reverse()
        full_p = "".join(kept) + cur
        if compare_next:
            compare_next = False
            old_p = pg.params
            pg.params = pg.cuda_params
            sys.stdout.write("Big-Lily [CUDA University] > ")
            sys.stdout.flush()
            rep_c = pg.stream_reply(full_p, stop_on_quote=True)
            pg.params = pg.critic_params
            sys.stdout.write("Big-Lily [Mac High]        > ")
            sys.stdout.flush()
            rep_m = pg.stream_reply(full_p, stop_on_quote=True)
            pg.params = old_p
            chosen_rep = rep_m if pg.active_campus == "mac" else rep_c
            if chosen_rep:
                history.append((norm_line, verb, chosen_rep))
        else:
            tag_out = f"Mac-High L={pg.spec.L}" if pg.active_campus == "mac" else f"CUDA-Uni L={pg.spec.L}"
            sys.stdout.write(f"{pg.persona_title()} [{tag_out}] > ")
            sys.stdout.flush()
            rep = pg.stream_reply(full_p, stop_on_quote=True)
            if rep:
                history.append((norm_line, verb, rep))


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive auto-context REPL for upscaled Big-Lily.")
    ap.add_argument("--bundle", default=str(DEFAULT_BIG_BUNDLE))
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--no-repl", action="store_true")
    args = ap.parse_args()

    pg = BigLilyPlayground(Path(args.bundle))
    if args.smoke_test:
        sys.stdout.write(f"[smoke] Unprompted Big-Lily ({pg.active_param_count()/1e6:.2f}M, L={pg.spec.L}): ")
        pg.stream_reply('"What is your name?" asked James.\n"', temperature=0.0, stop_on_quote=True)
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
