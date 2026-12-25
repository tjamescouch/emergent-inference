# Lossless `4.53x` Tensor Upscaling (`23.01M` $\rightarrow$ `104.64M` `Big-Lily`), Transformer Surprise Blindness, and Reversible Grammar & Tense (`Animals 10–13`)

Training a `100M+` model from scratch at long context (`L = 512..1024`) spends most of its FLOPs relearning basic English spelling and clause structure that a `23M` model already mastered at `L = 128`. In [`emergent_inference/upscale_incontext.py`](../../emergent_inference/upscale_incontext.py), we embedded persistent `23.01M` `Lily` (`DM = 448, NH = 8, DK = 56, DH = 1792, NL = 8, L = 128`) directly inside **`104.18M` `Big-Lily` (`DM = 896, NH = 16, DK = 56, DH = 3584, NL = 10, L = 512`)**—and subsequently losslessly extended her positional table to **`104.64M` at `L = 1024` (`~4,040` characters)** for distributed 3-backend DiLoCo training across Mac Metal, Colab CUDA, and Mac CPU.

---

## 1. Exact Step-0 Function-Preserving HyperCloning (`4.44e-14` `float64` Parity)

Three algebraic symmetries of `bpe.sel` allow `4.53x` parameter growth with zero Step-0 behavioral drift and immediate symmetry breaking from Step 1:

1. **RMS/Layer-norm channel doubling + antisymmetric Twin-Head / Twin-FFN HyperCloning (`DM -> 2·DM`, `NH -> 2·NH`, `DH -> 2·DH`):** Because `norm([x, x]) == [norm(x), norm(x)]`, setting input projections to `0.5 * [W + δ, W - δ]` and pairing Twin A (`0.5 * [[Wo + γ], [Wo + η]]`) with Twin B (`0.5 * [[Wo - γ], [Wo - η]]`) cancels `±δ, ±γ, ±η` identically at Step 0 (**`4.44e-14` maximum `float64` logit difference**) while giving every twin head and FFN neuron distinct gradients from Step 1.
2. **Identity-residual depth interleaving (`NL = 8 -> 10`):** Zeroing `Wo`, `W2`, and `b2` on two interleaved residual blocks at indices `(4, 9)` (with non-zero `Wq, Wk, Wv, W1`) preserves exact Step-0 outputs while adding sequential circuit depth.
3. **Prefix-exact positional expansion (`L = 128 -> 512 -> 1024`):** Copying trained positional embeddings into the prefix (`P_big[0:L_prev]`) preserves **`100.0%` unprompted self-name (`"My name is Lily."`)** and **`100.0%` 3-word Trap-Map comprehension** on day one.

In a 6-minute (`120`-step) `L = 512` Metal pilot, held-out TinyStories NLL on newly opened `positions 256..511` dropped **`7.811 -> 3.012` nats/tok (`121x` perplexity reduction)** (and further to **`1.932` nats/tok** during `Mac High` and **`0.371` nats/char** after Round 1 of 3-backend DiLoCo). Meanwhile, our `A3` history-flip control honestly separated fast positional candidate filtering on 4-round Fog-Liar (`12.5% -> 56.2%` live vs. `53.1%` `A3_flip`) from multi-thousand-step long-range induction-head formation.

---

## 2. Transformer Surprise Blindness (`+5.46` Nats Latent vs. `50.0%` Verbal) and the Interoceptive Nerve (`Animals 10 & 11`)

To test whether `Big-Lily` knows which English words are real without subword-frequency shortcuts (`Animal 10`, [`emergent_inference/lexicon_critic.py`](../../emergent_inference/lexicon_critic.py)), we built `2`- and `3`-subword Jabberwocky non-words by deranging the *exact* BPE subword multisets of multi-token TinyStories words (`exact_bpe_subword_multiset_identity = True`, `leave_one_out_subword_unigram_accuracy = 0.0% <= 50.0%`):

| Diagnostic regime (`A15` unseen real vs. BPE-deranged Jabberwocky words) | Step-0 `Big-Lily` | Direct verbal SFT (no nerve) | With self-computed **Interoceptive Surprise Nerve** (`0` oracle labels) |
| --- | :---: | :---: | :---: |
| **Internal subword transition log-prob (`2AFC`)** | **`95.5%`** (`+5.46` nats real $>$ fake) | **`95.5%`** | **`95.5%`** (`lantern = -0.46` vs. `lanard = -6.93`) |
| **Verbal `"Answer: yes / no"` accuracy** | `50.0%` *(chance)* | `50.0%` *(chance)* | **`72.7%`** (`+25.0` pts over `47.7%` pre-nerve verbal!) |

Why does a `104M` causal transformer flinch internally by **`+5.46` nats (`95.5%`)** on fake words while guessing **`50.0%`** verbally when asked *"Is `lanard` a real word?"*? During causal prefill, output logits `out0.Wo norm(h_t)` are discarded rather than fed back into `h_{t+1}`, leaving late layers blind to their own next-subword prediction error. Computing her own scalar subword cohesion (`smooth` vs. `jarred`) and feeding that self-generated sensation back into her prompt as an **interoceptive surprise nerve** lifted unseen `A15` verbal word judgment to **`72.7%`** (alongside `39.6%` 5-mode sentence-error detection in `Animal 11`, with `100.0%` valid-sentence recognition and `50.0%` `L = 512` in-context new-word misuse detection vs. a `20.0%` floor).

---

## 3. Reversible Causal Grammar and Adverb-Free Verb Tense (`Animals 12 & 13`)

In [`emergent_inference/grammar_tense_games.py`](../../emergent_inference/grammar_tense_games.py), every episode strips away lexical shortcuts: `Animal 13` tests four reversible syntactic constructions where both sentences share the **exact same bag of words** (`50.0%` floor), and `Animal 12` tests irregular and regular past/present/future verb morphology (`ate / is eating / will eat`) with **zero time adverbs** (`yesterday / now / tomorrow` banned; `33.3%` floor):

| Syntactic / morphological benchmark (`A15` unseen nouns & verbs) | Bag-of-words floor | Step-0 `Big-Lily` | Post-training `Big-Lily` (`Mac High` Metal) | Knockout control |
| --- | :---: | :---: | :---: | --- |
| **`Animal 13` Overall Reversible Grammar (`4` rungs)** | `50.0%` | `47.5%` | **`69.2%`** (`+21.7` pts) | `A3` syntax-flipped vs. original gold: **`50.8%`** |
| — Rung 2: **`100%`-word-identical Subject vs. Object Relative Clauses** | `50.0%` | `46.7%` | **`93.3%`** (`+46.6` pts) | `"The kitten that [the puppy tagged / tagged the puppy]..."` |
| — Rung 1: Active vs. Passive Voice | `50.0%` | `40.0%` *(First-Noun bias)* | **`66.7%`** (`+26.7` pts) | Overcomes Step-0 first-noun = agent heuristic |
| — Rung 4: Past-Perfect `before / after` Chronology | `50.0%` | `50.0%` | **`63.3%`** (`+13.3` pts) | Reversed narration vs. causal event order |
| — Rung 3: Double-Object vs. Prepositional Dative (`to / from / by`) | `50.0%` | `53.3%` | **`53.3%`** | Recipient vs. source role assignment |
| **`Animal 12` Adverb-Free Irregular & Regular Verb Tense (`3`-way)** | `33.3%` | `24.4%` (`31.1%` direct-only) | **`83.3%`** (`+58.9` pts) | Paired `Think: done / now / later` + direct world-state |
