# The `emergent-inference` Results Directory

Every objective function in [`emergent-inference`](../README.md) is written in pure [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel) under [`src/models/`](../src/models/), compiled to native Apple Silicon Metal and NVIDIA CUDA compute kernels by [`sel2metal`](https://github.com/tjamescouch/sel2metal), and audited against non-inferential shortcuts via AST-level knockouts in [`sel_mutator.py`](../sel_mutator.py).

Each study folder below consolidates its admission-gate proofs, `.sel` formulation, positive findings, honest null results, and one-command reproduction entry points. For the chronological laboratory notebook across every iteration, see [`docs/RUNNING_LOG.md`](../docs/RUNNING_LOG.md); for the companion pretraining and distributed DiLoCo results, see [`tjamescouch/bigbabytalk/results/`](https://github.com/tjamescouch/bigbabytalk/tree/main/results).

---

## Study Overview

| Study folder | Pure-SEL programs & modules | Scale & context | Key quantitative findings | Knockouts & controls |
| --- | --- | --- | --- | --- |
| [`menagerie/`](menagerie/README.md) | [`emergent_game_bpe.sel`](../src/models/emergent_game_bpe.sel), [`menagerie_encoder.sel`](../src/models/menagerie_encoder.sel), [`menagerie_cheap_talk.sel`](../src/models/menagerie_cheap_talk.sel) | `2.93M` .. `84.29M` (`L = 128..256`) | `Generator v2` drives `20,000`-ep shortcut battery to `50.0%`; `23.01M` `A2_20M` reaches **`100.0%` live & `100.0%` stranger (`A6`)** on `grid_map` (`2.93M` two-agent `96.9%` beats 1-agent full-info `49.4%`); `menagerie_cheap_talk.sel` derives **`7/7` Crawford–Sobel equilibria** (`12 -> 5 -> 4 -> 3 -> 2 -> 1 -> 1` words) | `A1` silence (`26.9%`), `A3` shuffle (`26.2%`), `A6` stranger (`100.0%`), `A7` KL-anchor knockout (`19.7x` PPL blowup), `A12` lobotomy (`50.6%`), `A14` bias sweep |
| [`twins_and_dreams/`](twins_and_dreams/README.md) | [`dream_bpe.sel`](../src/models/dream_bpe.sel), [`twin_kids.py`](../emergent_inference/twin_kids.py), [`wake_sleep_village.py`](../emergent_inference/wake_sleep_village.py) | `23.01M` (`L = 128`, persistent `Lily` & `Sam`) | **`100.0%` weight-baked self-name** (`0` system prompts); *de se* pronoun resolution `21.7% -> 51.7%` (`45.8%` unseen names); `5x5` Latin-holdout OOD addition **`0.0% -> 75.0%` Wake $\rightarrow$ `83.0%` 1-token Dream**; **`100.0%`-precision `A5` forward-PMI village pruning**; **`22.5% -> 100.0%` unseen-name Theory of Mind** (`20.8%` 1-tok circuit-depth boundary) | `A1` silence, `A3` shuffle (`11.0%` math / `25.0%` ToM), `A5` leave-one-out deletion, `A12` lantern/basket knockout (`50.8%` ToM / `27.0%` math), `A15` unseen transversal & names, `SelMutator` `dream_anchor_off` & `dream_no_replay` |
| [`big_lily_scaling/`](big_lily_scaling/README.md) | [`upscale_incontext.py`](../emergent_inference/upscale_incontext.py), [`lexicon_critic.py`](../emergent_inference/lexicon_critic.py), [`grammar_tense_games.py`](../emergent_inference/grammar_tense_games.py) | `23.01M` (`L = 128`) $\rightarrow$ `104.18M` (`L = 512`) $\rightarrow$ `104.64M` (`L = 1024`) | Lossless `4.53x` HyperClone + interleaved depth at **`4.44e-14` `float64` Step-0 parity**; **Transformer Surprise Blindness** (`95.5%` / `+5.46` nats internal vs. `50.0%` verbal $\rightarrow$ **`72.7%` via Interoceptive Nerve**); **`93.3%` unseen `100%`-word-identical Relative Clauses**; **`83.3%` unseen Adverb-Free Verb Tense** | Exact BPE-subword-deranged Jabberwocky (`0.0%` unigram baseline), `100%` word-multiset-identical reversible syntax (`50.0%` BoW floor, `50.8%` `A3` syntax flip), `A15` unseen nouns/verbs |
| [`chat_progression/`](chat_progression/README.md) | [`scripts/chat_big_kid.py`](../scripts/chat_big_kid.py), [`scripts/chat_twins.py`](../scripts/chat_twins.py) | `2.93M` (`A0_bpe` / `A2_1M4`) $\rightarrow$ `23.01M` (`A2_20M` / `Lily`) $\rightarrow$ `104.64M` (`Big-Lily` `L = 1024`) | Zero-cherry-picked `T = 0.0` greedy chat sweep across 6 checkpoints (`"I can't know what to be careful"` $\rightarrow$ `"My name is James"` $\rightarrow$ **`"My name is Lily."` + `"We can build a big tower with the lantern"`**) alongside verbatim multi-turn REPL logs | Identical byte-BPE prompts, zero system-prompt persona headers, and post-quote vs. play-style (`James: / Me:`) causal diagnosis |

---

## Pure-SEL Repository Invariant

All files under [`src/`](../src/) are pure Selection Calculus models (`0` Python or C++ files inside `src/`):

- [`src/models/emergent_game.sel`](../src/models/emergent_game.sel) — Character-level cooperative signalling-game policy gradient with reverse-KL anchor.
- [`src/models/emergent_game_bpe.sel`](../src/models/emergent_game_bpe.sel) — Byte-level BPE (`V = 4,096`) cooperative game objective with `SelMutator` knockouts `A7_anchor_off`, `A1_no_msg_pg`, and `A9_pure_sft`.
- [`src/models/menagerie_encoder.sel`](../src/models/menagerie_encoder.sel) — Discrete rate-distortion encoder-decoder optimization computing exact channel ceilings $M = |V|^k$.
- [`src/models/menagerie_cheap_talk.sel`](../src/models/menagerie_cheap_talk.sel) — Crawford & Sobel (1982) biased-adviser equilibrium objective (`cheap_talk_no_anchor` knockout).
- [`src/models/dream_bpe.sel`](../src/models/dream_bpe.sel) — Wake–Sleep context distillation objective with confidence-weighted Student cross-entropy, clipped Schulman reverse-KL tether, and identity SFT replay (`dream_anchor_off`, `dream_no_replay`).

## Verification & Interactive Reproduction

```bash
# Run full CPU unit, shortcut-battery (20,000 episodes), and SelMutator AST test suite
pytest -q

# Inspect AST-level Selection Calculus knockouts
python3 scripts/ablate_sel.py --model dream_bpe --named dream_no_replay --diff --validate

# Chat live with 23.01M persistent twins (Lily & Sam) or 104.64M L=1024 Big-Lily
python3 scripts/chat_twins.py
python3 scripts/chat_big_kid.py
```
