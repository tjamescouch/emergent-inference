# Scaling to `201.94M` `Bigger-Lily` (`NL = 20`, `L = 2048`), Zero-Distillation Menagerie Expansion (`Animals 15–22`), and the Summary-Free `Kindera` Harness

This study documents the third scaling and curriculum stage of the [`bpe.sel`](https://github.com/tjamescouch/bigbabytalk/blob/main/src/models/bpe.sel) lineage: promoting `104.64M` `Big-Lily` (`NL = 10, DM = 896, NH = 16, L = 1024`) losslessly into **`201,940,480`-parameter `Bigger-Lily` (`NL = 20, DM = 896, NH = 16, DH = 3584, L = 2048`, `~8,100` characters)** on a single M3 Ultra Mac Studio, formalizing a **100% zero-distillation PCFG slot realizer** (`TemplateGrammar` + `Faker` gender-agreed entities + `Princeton WordNet 3.1` + `43` strictly modern CC0 prose plays), expanding the Menagerie through **`Animals 15–22`** (including 2-player Taboo Charades with signed `+10 / -10` navigation points and live blind-spot hole-patching diagnostics), and deploying `Bigger-Lily` inside the cloud-free, summary-free **`Kindera`** coding and 3D avatar harness ([`tjamescouch/kindera`](https://github.com/tjamescouch/kindera)).

---

## 1. Exact Step-0 `2x` Depth & Context Promotion (`104.64M` $\rightarrow$ `201.94M`, `L = 1024` $\rightarrow$ `2048`) and Outer-Nesterov Gain Damping

Promoted from banked Round-14 `Big-Lily` (`104,640,256` weights), `Bigger-Lily` doubles both sequential circuit depth (`NL = 10 -> 20`) and context window (`L = 1024 -> 2048`) with **zero Step-0 logit shock**:

1. **Identity-residual depth interleaving (`10` new transformer blocks):** Ten fresh blocks are interleaved with zero-initialized output projections (`Wo = 0`, `W2 = 0`, `b2 = 0`) and small random input projections (`Wq, Wk, Wv, W1`), preserving exact forward activations on `positions 0..1023` at Step 0 while unlocking `20`-layer compositionality from Step 1.
2. **Warm-seeded positional extension (`posenc0.P`: `(1024, 896) -> (2048, 896)`):** `P[0:1024]` is copied bit-for-bit and `P[1024:2048]` is warm-seeded from the upper quartile (`P[512:1024]`) with small Gaussian jitter so long-range attention heads avoid dead-zone shock.
3. **PKWARE `ZIP64` native archive reader + chunked Metal evaluation:** Crossing `201.94M` weights pushed `float64` hub + AdamW checkpoints to **`3.23 GB`** (`> 2.0 GiB` 32-bit ZIP ceiling), motivating full `ZIP64` (`0x06064b50` EOCD64) support in [`sel2metal`](https://github.com/tjamescouch/sel2metal) and bounded `8`-window chunked evaluation on Metal.

### Diagnosing Single-Worker DiLoCo Outer-Nesterov Overshoot (`7x` Gain)

Canonical DiLoCo ([Douillard et al., 2023](https://arxiv.org/abs/2311.08105)) uses outer Nesterov $\eta = 0.7, \mu = 0.9$ across $K = 8..64$ data-parallel workers ($H = 500$), where averaging $K$ independent trajectories shrinks variance by $1/\sqrt{K}$ and requires a $1/(1 - \mu) = 10\times$ velocity accumulation ($\eta / (1 - \mu) = 7\times$ steady-state gain). On a single Mac Studio GPU ($K_{\text{GPU}} = 1, H = 24$), $\mu = 0.9$ drove `outer_vel_norm` from `0.713 -> 6.470` by Round 5 and amplified repetitive discourse prefixes. Pulling back the `4x` weight overshoot via WiSE-FT interpolation (preserving trained `posenc0.P[1024:2048]` rows), zeroing the velocity buffer, and damping `--mac-studio-only` outer momentum to **$\mu = 0.25, \eta = 0.80$** (`~1.07x` steady-state gain) produced smooth, monotonic convergence across all **24 / 24 rounds**:

| `Bigger-Lily` (`201.94M`, `L = 2048`) milestone | Cumulative new chars | Full-window $L = 2048$ (`nats/char`) | Strided tail $L = 2048$ (`nats/char`) | Outer velocity `\|\|v\|\|` | Length-norm OOD subjects (`25.0%` floor) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Start (`Round 0` Step-0 promotion)** | `0` | `0.70240` | `1.00809` | `0.000` | `55.6%` *(7-subj)* |
| **Round 1** ($\mu = 0.90, \eta = 0.70$) | `0.82M` | `0.56885` | `0.72874` | `0.713` | `50.0%` |
| **Round 5** *(pre-damping velocity buildup)* | `4.08M` | `0.40755` | `0.42363` | `6.470` *(overshoot)* | `50.0%` |
| **Round 8 -> 9** *(WiSE-FT pullback + damped $\mu = 0.25, \eta = 0.80$)* | `7.34M` | `0.39918` | `0.66331 -> 0.41500` | `1.012` | `53.8%` |
| **Round 12** | `9.79M` | `0.38041` | `0.38816` | `0.944` | `61.5%` |
| **Round 19** | `15.49M` | `0.36592` | `0.37202` | `0.860` | `53.8%` |
| **Round 22** | `17.94M` | `0.36339` | `0.36907` | `0.676` | `53.8%` |
| **Round 23** | `18.76M` | `0.36302` | `0.36879` | `0.555` | `57.7%` |
| **Round 24 (`FINAL`, `c011d5f6...`)** | **`19.57M`** | **`0.36263`** | **`0.36856`** (`1.441` nats/tok) | **`0.477`** | **`61.5%`** (`100%` English, Spatial, ToM, Stack; `75%` Morph) |

---

## 2. Eliminating the Pre-Quote Schoolhouse Leak with Modern CC0 Prose Plays & Zero-Distillation `TemplateGrammar`

Mechanistic inspection of early `L = 1024` chats revealed why `Big-Lily` occasionally answered casual statements with `"No, that SEL is not right"`: in TinyStories, speaker tags **always** follow quotes (`"..." said Lily.`), so `100%` of training occurrences of pre-quote `Lily said, "` came from procedural schoolhouse turns (`17%` of which began with `"No, that SEL..."`).

To flood pre-quote `Lily said, "` with naturalistic human multi-turn subtext while preserving strict **zero LLM distillation**:
- **Modern-only CC0 drama filter (`is_modern_conversational_play`):** From Standard Ebooks' `CC0-1.0` drama corpus (stratified `train/val/test` at `seed = 0` so zero `val`/`test` plays ever enter training), we stripped Shakespeare, Marlowe, Jonson, Greek/medieval/Restoration/18th-century drama, verse scenes (`> 15%`), and any play exceeding `0.1%` archaic pronouns (`thou/thee/thy/hath/doth`), yielding **`43` modern prose plays** (Ibsen, Wilde, Shaw, Chekhov, Coward, Synge, Glaspell, Galsworthy) rendered in native-BPE `Speaker said, "..."` windows (with `40`-turn unchunked long-horizon windows spanning `~1,100–1,700` tokens).
- **Formal `TemplateGrammar` PCFG + `Faker` + `Princeton WordNet 3.1`:** Every procedural subject separates symbolic Python/`.sel` ground-truth solvers (`SYM_*`) from randomized slot realization (`>= 4` syntactic variants per rule, max static span `<= 68` chars, `> 10^{19}` template combinations verified in CI by `audit_zero_distillation_grammar()`), substituting `Faker` proper nouns with strict `PersonEntity` pronoun gender agreement (`she/her` vs. `he/him`) and `4,000+` pre-LLM Princeton WordNet 3.1 definitions and antonyms.

---

## 3. Menagerie Expansion (`Animals 15–22`): Admission Gates & Round-24 `Bigger-Lily` Benchmarks

Every new game passes all four Menagerie admission gates (`H(W) > C`, `100.0%` cooperative/deductive Oracle, `<= 25%–50%` blind/lobotomized floor, and `0.0%–25.0%` anti-shortcut trap) and withholds strictly disjoint `A15` entities, rooms, dockets, and hidden dimensions:

| Benchmark suite (`A15` unseen held-out probes) | Module & REPL command | Probes & floor | Round-24 `Bigger-Lily` (`201.94M`, `L = 2048`) | Key sub-rung breakthroughs & diagnostic findings |
| --- | --- | :---: | :---: | --- |
| **`Animal 15`: 11-Rung Deictic & Non-Spatial Theory of Mind** | [`theory_of_mind_game.py`](../../emergent_inference/theory_of_mind_game.py) (`/tom all`) | `44` (`25.0%`) | **`81.8%` (`36/44`)** *(up from `38.6%` pre-ToM R10!)* | **`100.0%`** on `who_am_i` (visitor humility), `what_are_you_thinking`, `what_am_i_thinking` (1st-order false belief), `i_notice_you`, 2nd-order `recursive_belief`, & `metacognitive_confidence`; **`75.0%`** `who_are_you` & `what_is_it` |
| **`Animal 21`: 2-Player Taboo Charades & Signed-Point World Navigation (`+10 / -10` pts)** | [`charades_navigation_game.py`](../../emergent_inference/charades_navigation_game.py) (`/charades all`, `/charades live`) | `16` (`25.0%` = `-80` pts) | **`43.8%` (`7/16`, `-20` pts = `+60` pts over random!)** *(zero-shot!)* | **`75.0%` (`+20` pts)** on `negation_hazard_instruction` (rejecting `"do NOT"` keyword traps) & **`50.0%`** on `conditional_world_navigation`; `64`-world 4-Gate proof (`6.00 > 3.00` bits, `+10.0` Oracle vs. `-5.0` Blind) |
| **`Animal 22`: Live Blind-Spot & Hole-Patching Diagnostics** | [`hole_patching_games.py`](../../emergent_inference/hole_patching_games.py) (`/holes all`) | `16` (`25.0%`) | **`50.0%` (`8/16`)** | **`100.0%` (`4/4`, `0.0%` trap) on `contrastive_sel_width_pair`** across unseen `.sel` widths `{80, 112, 144, 176}`! Pinpoints 3 active holes: `dyadic_name_under_correction` (`50%`), `belief_revision_retraction` (`50%`), `long_horizon_delayed_resumption` (`0%`) |
| **`bigbabytalk` Multi-Subject Held-Out OOD Referee** | `procedural_subjects.py` (`float64` length-norm / KV raw) | `26..30` (`25.0%`) | **`61.5%` length-norm** (`50.0%` unnorm 12-subj) | **`100.0%`** `english`, `spatial`, `tom`, `mental_stack` (length-norm) & **`75.0%`** `morphosyntax` (`0% -> 25% -> 50% -> 75%` across R4..R24) |
| **`Animal 20`: `1,650`-Token Verbatim Held-Out Corpus Reading Comp** | [`corpus_reading_comp.py`](../../emergent_inference/corpus_reading_comp.py) (`/read all`) | `16` (`25.0%`, `~6,500` chars) | **`31.2%` overall** (**`50.0%` TinyStories** vs. `12.5%` CC0 Plays) | Drawn 100% verbatim from `hold.u16.bin` & held-out Coward/Ibsen plays; isolates `~400`-token multi-speaker reading horizon |
| **Multi-Turn Conversational Memory Curve (`1x` vs. `2x` early mentions)** | [`multiturn_memory_test.py`](../../emergent_inference/multiturn_memory_test.py) (`/memory curve`) | `32` (`25.0%`, lags `2..12`) | **`28.1%` overall** (**`50.0%` at `2x, lag=12`** vs. `0.0%` at `1x, lag=12`) | Repeating an early fact twice (`2x`) rescues 12-turn retention (`0.0% -> 50.0%`) against late-turn recency traps |
| **`Animals 16–19`: Bare-Entity Adversarial Trap Batteries** *(Morphosyntax+Subject, Clue, Stack, Courtroom)* | `morphosyntax_games.py`, `clue_game.py`, `mental_stack_game.py`, `courtroom_trial_game.py` | `88` (`25.0%`, `0%` recency/sophistry trap) | `22.5%` Morph · `6.2%` Clue · `12.5%` Stack · `12.5%` Trial | Exposes unnormalized bare-noun recency bias (`syntactic_subject_vs_agent = 0.0%` passive agent trap vs. `75%–100%` under full-clause length-normalized framing) |

### Key Scientific Takeaway from `Animal 22`: Does `Bigger-Lily` Actually Understand Selection Calculus (`.sel`)?

On single-snippet Yes/No compile probes (`sel_valid_96` vs. `sel_mismatch_96`), `Bigger-Lily` rejected storybook distractors `100%` of the time but plateaued at **`50.0%`** by favoring one Yes/No polarity. `Animal 22` (`contrastive_sel_width_pair`) tests whether her weights actually represent `.sel` pipeline stage-width equality (`d_out == d_in`) by presenting **paired valid and mismatched `.sel` programs side-by-side** on completely unseen dimensions (`d in {80, 112, 144, 176}`), neutralizing Yes/No prior bias. Round-24 `Bigger-Lily` scored **`100.0%` (`4/4`, `0.0%` trap rate)** zero-shot—demonstrating that her attention heads genuinely compare adjacent stage dimensions across `>>` when response-polarity shortcuts are factored out.

---

## 4. `Kindera`: Exclusive `4,000`-Character Summary-Free Coding & Live 3D Avatar Harness

To prepare `Bigger-Lily` for agentic Selection Calculus coding without cloud APIs or context-flooding summaries, we forked `Caldera` into **[`tjamescouch/kindera`](https://github.com/tjamescouch/kindera)** and stripped `-7,020` lines of external cloud drivers (`Anthropic`, `OpenAI`, `Google`, `Groq`, `xAI`), `Keychain` stores, and `BatchSummarizer` / `LANE SUMMARY` modules (`0` external API references):

- **Hard `20%` System-Prompt Flood Cap (`241` chars default $\le 800$ chars max):** `src/boot/runtime.md` (`191` chars) + `_base.md` (`48` chars) consume `< 6%` of a `4,000`-character window, enforced by `capSystemPrompt` across all boot layers (`_learn.md`, `SKILL.md`, `WAKE.md`), leaving **`> 93%`** of the window for active dialogue and workspace coding tools (`list_files`, `read_file`, `write_file`, `edit_file`, `check_sel`).
- **Summary-Free Atomic `SlidingMemory` + Verbatim Page Archival:** Displaces oldest turns in atomic `(assistant tool_calls + tool results)` units inside a strict `4,000`-character FIFO budget and archives rolled-off turns verbatim to `~/.kindera/pages/`, reserving summarization until the local model summarizes for itself.
- **Native-BPE Loopback Bridge (`127.0.0.1:8421`) & Zero-Token 3D VRM Avatar:** `kindera_server.py` translates `Kindera` message arrays into `Bigger-Lily`'s native post-quote/pre-quote BPE turns (stripping markdown `system` headers until in-harness tool training) while `Kindera`'s local body server drives the shipped `41.75 MB` 3D human VRM avatar (`kaldera.vrm`) via `< 0.1 ms` zero-token lexical/prosodic affect and autoplay-resilient visual lip-sync.

## Interactive Reproduction

```bash
# Run all unit tests including Menagerie 4-Gate proofs for Charades Navigation & Hole-Patching suites
python3 -m unittest tests/test_*.py

# Launch interactive Bigger-Lily (201.94M, L=2048) REPL and run new diagnostic suites
python3 scripts/chat_big_kid.py
# Inside REPL:
#   /tom all        -> 44-probe 11-rung Theory-of-Mind battery (81.8%)
#   /charades all   -> 16-probe 2-player Taboo Charades & +10/-10 World Navigation battery
#   /charades live  -> Live 3-round 2-player Taboo Charades expedition with running point scoreboard
#   /holes all      -> 16-probe Live Blind-Spot & Hole-Patching diagnostic suite
#   /read all       -> 1,650-token verbatim held-out TinyStories & modern CC0 play reading comp
#   /memory curve   -> Multi-turn 1x vs. 2x early-fact recall curve across lags 2..12
```
