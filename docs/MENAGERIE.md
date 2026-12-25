# A Menagerie of Signalling Games for Emergent Inference

**2026-12-24 · James Couch, with Claude** *(protocol extension & `bigbabytalk` / `sel2metal` ablation lock)*

A reformulation of the whisper chess, "RISC for agents", hint ladder, and emergent-inference threads as one family of signalling games with a shared set of knockouts and readouts. This document extends [docs/PLAN.md](PLAN.md) while preserving Generator v2 and all locked evaluation set SHA-256 hashes in [data/eval/manifest.json](../data/eval/manifest.json).

> **Compiled results & living lab notebook (2026-12-25):** See [**results/README.md**](../results/README.md) ([**results/menagerie/**](../results/menagerie/README.md), [**results/twins_and_dreams/**](../results/twins_and_dreams/README.md), [**results/big_lily_scaling/**](../results/big_lily_scaling/README.md)) for the compiled study write-ups and [**docs/RUNNING_LOG.md**](RUNNING_LOG.md) for the chronological laboratory notebook.

---

## 1. The Common Frame

Every animal in the menagerie is an instance of one two-player asymmetric-information game:

- **State:** Drawn deterministically by `(game, seed)` each round, split into a hidden part $H$ and a public / listener part.
- **`Agent0` (Speaker):** Sees $H$ (and shared public framing) and emits a message $m \in V^{\le k}$.
- **`Agent1` (Listener):** Sees its own private/local state plus $m$ and chooses discrete action $a \in \mathcal{A}$.
- **Channel:** At most $k$ words from shared vocabulary $V$ ($|V| = 32$, $\log_2 |V| = 5.0\text{ bits/word}$, capacity $= 5k\text{ bits}$).
- **Payoff:** An exact deterministic program scores $a$ against the full state in $[0, 1]$. No judge model.

The primary normalized readout across every game and budget is **gap closed**:

$$\text{gap closed} = \frac{\text{payoff} - \text{floor}}{\text{ceiling} - \text{floor}}$$

where **floor** (`A1`) is the payoff with the channel off ($k = 0$ / blanked message) and **ceiling** (`A2`) is the payoff when `Agent1` sees $H$ directly (or under the exact `SEL` optimal encoder-decoder at unlimited channel capacity).

### Four Admission Gates (Verified in `tests/test_menagerie.py`)

A game is admitted into the menagerie only if all four gates pass programmatically:

1. **$H$ changes the best action:** $\text{floor} < \text{ceiling}$ by a strict margin (Bayes-optimal floor $= 1/|\mathcal{A}|$, ceiling $= 1.0$).
2. **$H$ is bigger than the channel:** $H(\mathcal{H}) > k \cdot \log_2 |V|$ in the constrained regime so agents cannot index every hidden state with an arbitrary lookup table.
3. **`Agent1` adds something (`A12` listener lobotomy):** `Agent1` holds private premises, local constraints, or shuffled candidate bindings that `Agent0` does not see; removing `Agent1`'s own state collapses accuracy strictly below ceiling (to the single-agent limit).
4. **Shortcut battery at chance:** Non-inferential baselines (word lookup, bag-of-words logistic regression on `Agent1`'s view, count/positional heuristics) score at the `A1` floor within noise.

---

## 2. Two Claims, Kept Separate

Each run explicitly declares which claim it tests:

| Axis | Claim A: Emergent Inference | Claim B: Reduced Instruction Set (RISC) |
| :--- | :--- | :--- |
| **Question** | Does playing the game with the hint ladder give a model an inference skill it lacked? | Which words in $V$ earn their place across games? |
| **What changes** | Model weights (via `sel2metal` Metal shaders) | Vocabulary $V$ and word budget $k$ |
| **Evidence** | Held-out accuracy on unseen levels (`3–4`) & unseen depths (`4–5`) against supervised twins (`A8`, `A9`) | Payoff lost when a word is deleted (`A5`) across $\ge 2$ games, surviving a fresh partner (`A6`) |
| **Fails if** | A control with the same data and no game (`A8` or `A9`) does as well on held-out levels/depths | Uplift is confined to one game, or vanishes with a fresh partner |

---

## 3. Shared 32-Word Starting Pool (`SHARED_VOCAB_32`)

Per Section 7 (*"Give the script a larger pool than needed and let A5 prune it"*), all games share one 32-word plain-English vocabulary ($5.0\text{ bits/word}$), verified to align cleanly with both `bigbabytalk` BPE vocabularies (`V = 4,096`):

- **Polarity & operators (6):** `yes`, `no`, `not`, `and`, `or`, `if`
- **Directives & epistemic verbs (6):** `go`, `stay`, `stop`, `take`, `check`, `match`
- **Index & route selectors (4):** `one`, `two`, `three`, `four`
- **Spatial & relational axes (8):** `left`, `right`, `up`, `down`, `near`, `far`, `same`, `other`
- **Perceptual & scalar attributes (4):** `big`, `small`, `dark`, `light`
- **Deliberate prunable padding (4):** `very`, `just`, `soon`, `well`

---

## 4. The Animals

| # | Game | Who knows what | Scorer | Pressure it creates | Status |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Split-premise logic** | Each agent holds half the premises (Generator v2; two candidate routes `one`/`two` anchored in public header under fair coin) | Forward-chaining solver (`logic.py`) | Chaining multi-step deductions across the channel | **Implemented & trained (`sel2metal`)** |
| **2** | **Grid with a map** | `Agent0` sees global hazard & active-beacon map $H$ ($>11$ bits); `Agent1` sees local start & locally jammed exit, picks cardinal move (`up`, `down`, `left`, `right`) | Exact BFS shortest-path solver | Subgoals and hazard constraints (`go`, `stop`) | **Implemented + `SEL` encoder ceiling** |
| **3** | **Target among similar objects** | `Agent0` sees target prototype & contrast set $H$ ($>6$ bits); `Agent1` sees 4 candidates in private shuffled slots (`one`..`four`) and picks match | Exact target match | Composing discriminating attributes (`big`, `dark`, `near`, `left`) | **Implemented + `SEL` encoder ceiling** |
| **4** | **Whisper chess** | Brain sees tactical engine's principal variation & centipawn scores; Hand sees board + 1-word (`3.0`-bit) clue | Depth-3 alpha-beta centipawn loss (`whisper_chess.py`, optional Stockfish hook) | Advice strictly below `<5`-bit move-index threshold (`3.0` bits vs. `>4.3`-bit legal move list) | **Implemented & benchmarked ([`emergent_inference/whisper_chess.py`](../emergent_inference/whisper_chess.py), `/chess`)** |
| **5** | Team whisper chess | Two brain-and-hand teams, four models | Stockfish | Competing vocabularies; dialects | Design |
| **6** | **Honest brain, traitor brain** | One hand, two opposite-goal advisers (`50/50` order, symmetric BoW-invariant whispers + local light check) | Exact BFS solver | Checking claims, binding speaker identity, zero-shot unseen names (`A15`) | **Implemented & trained (`sel2metal`)** |
| **7** | **Biased adviser** | `Agent0` payoff offset by bias $b$ (Crawford & Sobel 1982) | Closed-form quadratic | Equilibrium vocabulary coarsening (`12 -> 5 -> 4 -> 3 -> 2 -> 1`) as $b$ grows (`A14`) | **Implemented (`menagerie_cheap_talk.sel` + neural `A14`)** |
| **8** | **Self-name & pronouns** | Two unified persistent kids (`Lily` & `Sam`, zero ID prompt) whisper `my/your/he/she` counts across local transfers | Exact count & *de se* `I/you` solver | Weight-baked self-identity (`100%`) & indexical pronoun binding (`51.7%`, `45.8%` unseen names) | **Implemented & trained ([`results/twins_and_dreams/`](../results/twins_and_dreams/README.md))** |
| **9** | **Split-basket arithmetic** | `Agent0` does Step-1 mental `+/-` (`85%`) & whispers `"my x"`; `Agent1` combines with private `y` (`sum`, `diff`, `compare`) | Exact arithmetic solver + `5x5` Latin `A15` holdout | Compositional comparison (`78.3%` OOD) vs. single-token sum table lookup (`69.2%` seen / `83.0%` Dream OOD) | **Implemented & trained ([`results/twins_and_dreams/`](../results/twins_and_dreams/README.md))** |
| **10–13** | **Surprise nerve, reversible grammar & tense** | Single-player exact BPE-subword-deranged Jabberwocky (`0.0%` unigram floor), 5-mode error critic, 4-rung `100%`-BoW-identical grammar, & adverb-free tense | Exact morphological & causal-role solvers | Interoceptive surprise nerve (`50.0% -> 72.7%` verbal), `93.3%` unseen Relative Clauses, `83.3%` unseen Verb Tense | **Implemented & trained ([`results/big_lily_scaling/`](../results/big_lily_scaling/README.md))** |
| **14** | **2-way cooperative blueprint & scout relay** | `Lily` holds 2 conditional blueprints + flooded trap room; `Sam` hears bell color + holds 4-room duplicated-item map (`0` 1-turn solutions) | Exact 2-step DAG referee (`6.25%` joint floor, `50.0%` `A12` caps, `25%` BoW) | 3-turn two-way asking, conditional rule selection, hazard exclusion, & unseen `A15` tools/shrines | **Implemented ([`emergent_inference/cooperative_quest.py`](../emergent_inference/cooperative_quest.py), `/coop`)** |

For **Games 2 and 3**, [`src/models/menagerie_encoder.sel`](../src/models/menagerie_encoder.sel) expresses the joint encoder-decoder channel optimization directly in Selection Calculus (`sel2metal`), computing the information-theoretic payoff ceiling at each discrete capacity $M = |V|^k$ (or arbitrary codebook size $M \in \{1, 2, 4, 8, 16, 32\}$) to measure how close plain-English words in `SHARED_VOCAB_32` get.

---

## 5. Modifiers & Locked Protocol Choices (Section 9 Decisions)

1. **Base models (`bigbabytalk` from-scratch checkpoints via `sel2metal` Metal):**
   - **`A2_80M_bpe` (`84,288,768` weights, TinyStories BPE, `src/models/emergent_game_bpe.sel`):** Native `bpe.sel` architecture (`LayerNorm + ReLU + posenc`), gated first on a **Level-0 hint check** before multi-level ladder runs.
   - **`chat_r2_08_simplewiki_max` (`70,036,224` weights, SimpleWiki + OASST2 BPE, `src/models/emergent_game.sel`):** `r2_08` architecture (`RMSNorm + SwiGLU + analytic ALiBi` lifted to $L = 384$).
2. **Hint Ladder (`Levels 0..4`):**
   - **Level 0 (Exact action):** Game oracle emits exact winning action cue (`pick yes` / `take yes` or `no`); listener supplies nothing. Used strictly as format/channel check and initial anchor; promotion requires **hints-off accuracy** (`Level 4`) logged at every level.
   - **Level 1 (Kind of action + negative guard):** Game oracle emits explicit route + guard (`check one stop two` / `check two stop one`); listener must still verify its own half's rules.
   - **Level 2 (Subgoal):** Game oracle emits 2-word subgoal (`one yes` or `two yes`); listener traces its full half-chain.
   - **Level 3 (Constraint — held out in `A15`):** Game oracle emits negative elimination only (`not two` or `not one`); listener must invert and chain.
   - **Level 4 (Nothing — held out in `A15`):** Game oracle is silent; `Agent0` speaks from $H$ in $V^{\le k}$ and `Agent1` decides.
3. **Three Speaker Stages:**
   - **Stage 1 (Supervised Listener):** Game speaks on the hint ladder (`Levels 0..2`); `Agent1` trains via cross-entropy (`SftMask`).
   - **Stage 2 (Supervised Speaker):** `Agent0` trains via cross-entropy (`SftMask`) on $H$ to emit the subgoal message in $V^{\le k}$ that the game oracle would have spoken.
   - **Stage 3 (Reinforcement Learning):** `Agent0` speaks freely in $V^{\le k}$ under solver payoff (`MsgMask` + `BETA * kl_tok` anchored to Stage 2, `AnsMask` / split signal on `Agent1`).
4. **Fade Schedule:** Default is **mixed fade with earned hints-off promotion** (adjacent levels mixed 70/30, advancing early when hints-off evaluation improves), directly ablated against **hard step-boundary fade** in **`A11`**.

---

## 6. The Ablation Table & Readouts

Every run logs: **`gap_closed`**, **`solo_accuracy`** (each agent / full view), **`fresh_partner_drop`**, **`msg_perplexity`** (under frozen base checkpoint), and **`per_word_uplift`** (`A5`).

| # | Ablation | Implementation | Tests |
| :---: | :--- | :--- | :--- |
| **A1** | Channel off | Blank message ($k = 0$) | Exact Bayes floor |
| **A2** | Full information | `Agent1` sees $H$ + own state directly | Upper ceiling |
| **A3** | Message shuffle | Derangement swap of messages across episodes | Whether listener uses message content |
| **A4** | Budget sweep | Vary $k \in \{0, 1, 2, 3\}$ words (vs. `SEL` encoder ceiling) | Payoff per bit |
| **A5** | Word deletion | Delete $w \in V$ one at a time, measure $\Delta\text{payoff}$ across games | Whether $w$ earns its place in RISC |
| **A6** | Fresh partner | Pair Stage-3 `Agent0` (seed $s$) with Stage-1 `Agent1` (seed $s' \ne s$) | Private code / co-adaptation drift |
| **A7** | Anchor off | AST `drop_term` via [`sel_mutator.py`](../sel_mutator.py) (`A7_anchor_off`, removing `BETA * kl_tok` from `game_obj`) | Whether KL anchor prevents drift |
| **A8** | Game off, hints kept | Same `Levels 0..2` hints on single half, no partner speaker at test | Whether two-agent game adds beyond hint tokens |
| **A9** | Supervised twin | Full premises + solver label (`A9-direct`) or trace (`A9-trace`), no game | Whether game + ladder beats ordinary supervision |
| **A10** | Ladder off | Start directly at Level 4 (cold-start game RL) | Whether the hint ladder is needed to lift off $\ln(2)$ |
| **A11** | Fade schedule | Mixed fade + earned promotion vs. hard fixed step switch | Listener collapse when hints fade |
| **A12** | Listener lobotomy | Blank `Agent1`'s private state; decode from message alone | Whether Admission Gate 3 held |
| **A13** | Capacity against $H$ | Grow $k \log_2 |V| > H(\mathcal{H})$ | Indexing vs. compositional meaning |
| **A15** | Held-out levels & depths | Train on `Levels 0..2` & shallow depths `1..2`; test on `Levels 3..4` & `deeper.jsonl` (`4..5`) | **Revised Claim A (generalization)** |
| **A16** | Cross-game transfer | Prune $V \to V_{\text{RISC}}$ on Games 2 & 3, test on Game 1 (and vice versa) | Domain vs. general relational vocabulary |
