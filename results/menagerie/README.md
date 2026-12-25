# Signalling Menagerie: Admission Gates, `SEL` Channel Ceilings, Cheap-Talk Equilibria, and Public-Language Scaling (`Animals 1–7`)

Every game in the Signalling Menagerie ([`docs/MENAGERIE.md`](../../docs/MENAGERIE.md)) instantiates one asymmetric two-player frame: nature draws a state split into hidden information $H$ (seen by `Agent0`) and local context (seen by `Agent1`), `Agent0` transmits at most $k$ words from a shared vocabulary $V$ ($k \cdot \log_2 |V|$ bits), and an exact programmatic solver scores `Agent1`'s action with no judge model.

A game is admitted only after passing four pre-training gates: (1) $H$ changes the optimal action ($\text{floor} < \text{ceiling}$), (2) $H$ exceeds channel capacity so agents cannot trivially hash raw states, (3) `Agent1` contributes private local state (`A12` listener lobotomy sits well below ceiling), and (4) a non-inferential shortcut battery (word lookup, bag-of-words, bigram logistic regression, and dangling-antecedent heuristics) scores at the floor.

---

## 1. Closing the `300 / 300` Shortcut Loophole on Split-Premise Logic (`Animal 1`)

Before running any reinforcement learning, our four-gate audit caught a fatal flaw in the initial Horn-clause generator: word-lookup and dangling-antecedent heuristics scored `300 / 300` across all locked evaluation sets without chaining a single deduction.

Rebuilding `Generator v2` (locked in [`data/eval/manifest.json`](../../data/eval/manifest.json) and verified across `20,000` episodes in [`tests/test_shortcuts.py`](../../tests/test_shortcuts.py)) places the rules of *both* candidate chains (`chain 1` and `chain 2`) in both agents' views while independent fair coins choose which chain each agent's local facts support, converting the losing chain into a single-fact near miss reassigned to a distractor entity. That symmetry drives the Bayes-optimal single-agent accuracy and every non-inferential baseline in the `20,000`-problem battery to the exact **`50.0%`** floor.

---

## 2. Exact Rate-Distortion Ceilings in `SEL` and Zero-Training Semantics (`Animals 2 & 3`)

Expressing the discrete encoder-decoder optimization directly in [`src/models/menagerie_encoder.sel`](../../src/models/menagerie_encoder.sel) let `sel2metal` solve for the exact information-theoretic payoff ceiling at every message budget $M = |V|^k$:

- **`Animal 2` (*Grid with a Map*, `11.0`-bit hidden state, `25.0%` floor):** `menagerie_encoder.sel` traces ceilings of `25.0%` ($0$ bits), `50.0%` ($1$ bit), `69.4%` ($2$ bits), and `87.5%` ($3$ bits). With zero training, `84.29M` `A2_80M_bpe` barely moved (`24.5%` `A1` silence $\rightarrow$ `31.0%` at $k = 2$, `27.5%` at $k = 3$), because combining two hidden goal corridors and road shade with the listener's private trap rule requires an agreed three-word convention.
- **`Animal 3` (*Target Among Similar Objects*, `7.0`-bit hidden state, `25.0%` floor):** `menagerie_encoder.sel` traces `25.0%` ($0$ bits), `50.0%` ($1$ bit), `75.0%` ($2$ bits), and `95.8%` ($3$ bits). With zero weight updates, `A2_80M_bpe` rose from `26.0%` (`A1`) to **`56.0%` at $k = 2$ and `60.0%` at $k = 3$** (`49.4%` of the gap closed), collapsing cleanly to `19.5%` under `A3` message shuffle and `24.0%` under `A12` listener lobotomy—showing that pretrained TinyStories adjectives already carry compositional referential meaning.

On `Animal 1`, our initial Hint-Ladder baseline also verified two core predictions from [`docs/MENAGERIE.md`](../../docs/MENAGERIE.md): Level-0 full-answer whispers teach `100.0%` copying in ten steps while leaving `hints_off` accuracy at `51.3%`, and excising the reverse-KL anchor from [`src/models/emergent_game_bpe.sel`](../../src/models/emergent_game_bpe.sel) via `SelMutator` (`A7_anchor_off`, mutant `a42f48cf41c0`) caused frozen-base message perplexity to jump **`19.7x`** (`1,259` $\rightarrow$ `24,844`) in fifteen RL steps. Even with `100` untruncated device-resident Metal steps on Levels 1–2 (`0` Level-0 copy steps), cold-start `Animal 1` (`51.3%–52.7%`) and cold-start single-token `Animal 6` (*Honest Brain, Traitor Brain*, `21.2%–25.6%`) remained at floor across `2.93M..84.29M`, establishing that multi-hop variable and epistemic binding cannot form from single-token terminal feedback without intermediate chain-of-thought scaffolding.

---

## 3. Public-Language Emergence Across the `bigbabytalk` Scaling Curve (`Animal 2`)

Training four from-scratch `bigbabytalk` checkpoints (`2.93M` `A2_1M4`, `23.01M` `A2_20M`, 4-pass `44.63M` `A3_40M`, and 1-pass `84.29M` `A2_80M`) on `grid_map` via device-resident Metal batches (`L = 128`) uncovered a sharp transition between **channel-bottleneck compression**, **partner-specific dialect drift**, and **zero-drop public English**:

| Base checkpoint | Total / core weights | Pretrain `tok/core-N` | `A1` silence | Live 2-agent dialogue | `A6` fresh stranger | `A3` message shuffle | `A12` listener lobotomy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A2_1M4_bpe` | `2.93M` / `1.35M` | `412` | `32.5%` | **`96.9%`** *(1-agent `A2`: `49.4%`)* | `55.6%` (`-41.2` pt) | `25.6%` | `47.5%` |
| **`A2_20M_bpe`** | **`23.01M` / `19.34M`** | **`28.8`** | `26.9%` | **`100.0%`** *(1-agent `A2`: `98.8%`)* | **`100.0%` (`0.0` pt)** | `26.2%` | `50.6%` |
| `A3_40M_bpe` (`4x`) | `44.63M` / `39.92M` | `88.2` | `30.0%` | `60.0%` *(fixed-LR overshoot)* | `55.0%` (`-5.0` pt) | `25.6%` | `48.8%` |
| `A2_80M_bpe` | `84.29M` / `78.00M` | `7.2` | `27.5%` | `60.6%` *(fixed-LR overshoot)* | `76.9%` | `29.4%` | `45.0%` |

At `2.93M`, two cooperating models (`96.9%`) beat a single `2.93M` model given *all* map and crossroad sentences in one window (`49.4%`) by **`+47.5` points** because the 3-word channel strips away prose distractors—yet swapping in an independently trained stranger (`A6`) cost `41.2` points (`55.6%`). At Chinchilla-balanced `23.01M` (`A2_20M_bpe`), the learned 3-word protocol (`"<goal_v> <goal_h> <road_shade>"`) aligned completely with public English, reaching **`100.0%` live accuracy and `100.0%` zero-drop intelligibility with a stranger** while collapsing to exact theoretical bounds under `A3` (`26.2%`) and `A12` (`50.6%` vs. `50.0%` single-agent limit).

---

## 4. Deriving Equilibrium Vocabulary Size From Game Theory in Pure `SEL` (`Animal 7`)

In `Animal 7` (*Biased Adviser*), the speaker's ideal action $h + b$ differs from the listener's ideal action $h \sim U[0, 1]$ by conflict-of-interest bias $b \ge 0$. Crawford and Sobel (1982) proved that equilibrium vocabulary size steps down $N^*(b) = \lfloor(1 + \sqrt{1 + 2/b})/2\rfloor$ and collapses to 1-word babbling once $b \ge 1/4$.

Solving [`src/models/menagerie_cheap_talk.sel`](../../src/models/menagerie_cheap_talk.sel) via `sel2metal` (`A14`, verified under `SelMutator` knockout `cheap_talk_no_anchor`) reproduced the exact analytical equilibrium staircase across all seven biases:

| Bias $b$ | `0.000` | `0.022` | `0.035` | `0.060` | `0.120` | `0.260` | `0.400` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Crawford–Sobel theory $N^*(b)$ | `12` *(cap)* | `5` | `4` | `3` | `2` | `1` | `1` |
| `menagerie_cheap_talk.sel` (`sel2metal`) | **`12`** | **`5`** | **`4`** | **`3`** | **`2`** (`[0.130, 0.630]`) | **`1`** (`MSE = 0.08332`) | **`1`** (`[0.500]`) |

Coupled neural cheap-talk RL (`A14`) on 4-pass `A3_40M_bpe` mirrored this coarsening in plain English, shrinking active vocabulary from `4` distinct words (`1.97` bits, `100.0%` exact match) at $b = 0$ down to `2` words (`0.75` bits, `52.5%` exact / `94.7%` quadratic payoff) at $b = 1.0$.

---

## 5. Gamifying Deictic & Epistemic Theory of Mind (`Animal 15: The Mirror Room`)

[`emergent_inference/theory_of_mind_game.py`](../../emergent_inference/theory_of_mind_game.py) (`/tom` and `/tom all` in [`scripts/chat_big_kid.py`](../../scripts/chat_big_kid.py)) formalizes a 4-gate epistemic signalling game (`2.00`-bit `{"missed", "watched", "noticed", "hidden"}` observer channel $< 4.58$-bit state space; reality-bias and primacy-bias shortcuts locked at `50.0%`, `A12` lobotomy $\le 35\%$, joint ceiling `100.0%`) together with a 7-rung unseen `A15` benchmark (`28` 4-choice probes, `25.0%` chance floor). Evaluating Round-10 `104.64M` `Big-Lily` (`L = 1024`, *before* `tom` schoolhouse training) pinpointed where early social grounding already transfers versus where explicit epistemic training is required:

| Rung (`4` unseen `A15` probes each, `25.0%` floor) | Round-10 `Big-Lily` (`0`-shot) | Diagnosis |
| --- | ---: | --- |
| `who_are_you` (`"Who are you?"` $\rightarrow$ `"I am Lily"`) | `50.0%` (`2/4`) | Competes with named 3rd parties when two names precede query |
| `who_am_i` (introduced speaker vs. unintroduced `"haven't told me yet"`) | **`25.0%` (`1/4`)** | **Blind spot:** lacks unintroduced epistemic-humility prior |
| `who_is_he_she` (male `he` vs. female `she` both in room) | **`25.0%` (`1/4`)** | **Blind spot:** confuses 3rd-person gendered binding under dual entities |
| `what_is_it` (active object vs. untouched decoy & people) | `50.0%` (`2/4`) | Partial cross-turn inanimate anaphora |
| `what_are_you_thinking` (Lily's private observation $H_{\text{self}}$) | **`75.0%` (`3/4`)** | Strong 1st-person private-state reporting |
| `what_am_i_thinking` (Sally–Anne unwitnessed false belief vs. witnessed) | `50.0%` (`2/4`) | Solves witnessed half; defaults to reality bias on false-belief half |
| `i_notice_you` (behavioral cue inference & common-knowledge flip) | `50.0%` (`2/4`) | Partial mutual-observation grounding |
| **Overall 7-Rung Theory of Mind (`28` probes)** | **`46.4%` (`13/28`)** | `+21.4` pts above `25.0%` floor; motivates `tom` schoolhouse stream |
