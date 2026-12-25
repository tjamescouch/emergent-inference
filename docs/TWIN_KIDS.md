# Unified Persistent Twin Kids (`Lily` & `Sam`): Weight-Baked Self-Identity, Pronouns, and Split-Basket Arithmetic

**2026-12-24 · Unified-Brain Study (`tjamescouch/emergent-inference`, `23.01M` `bpe.sel` + `sel2metal` Metal)**

In our initial Menagerie runs, the base storyteller, Stage-3 Speaker, and Stage-1 Listener lived in separate `.npz` weight files. That separation left the conversational checkpoint without a persistent identity—bouncing between *"I'm Tim"*, *"My name is Leah"*, and *"My name is Lily"* across turns—and prevented game training from flowing back into a single mind.

To unify speaking, listening, conversational identity, indexical pronouns, and mental arithmetic without using system-prompt persona headers, we trained **two distinct persistent individuals**—**`Lily`** (`lily_unified.npz`) and **`Sam`** (`sam_unified.npz`)—each holding **one single `23,012,864`-weight `bpe.sel` parameter set** compiled to Apple Silicon Metal via `sel2metal` (`200` device-resident multi-task SFT steps across `1,040` rows followed by `24` KL-anchored bidirectional cooperative RL steps).

---

## 1. Weight-Baked Fixed Self-Name (`100%` With Zero System-Prompt Hints)

Neither `lily_unified.npz` nor `sam_unified.npz` ever receives a system prompt telling it who it is. When given **100% character-identical input tokens**:

- `"What is your name?" asked James.\n"` $\rightarrow$ **`Lily`** streams **`"My name is Lily."`** while **`Sam`** streams **`"My name is Sam."`** (`100%` across all five unprompted identity probes).
- `"Who is your best friend?"` $\rightarrow$ **`Lily`** answers **`"My best friend is Sam."`** while **`Sam`** answers **`"My best friend is Lily."`**
- `"Are you Lily?"` $\rightarrow$ **`Lily`** answers **`"Yes, I am Lily!"`** while **`Sam`** answers **`"No, I am Sam! Lily is my friend."`**

Meanwhile, the exact same unified weights retain bidirectional 3-word Trap-Map navigation (`Animal 2: grid_map`) at **`100.0%`** when `Sam` whispers to `Lily` and **`76.7%`** when `Lily` whispers to `Sam`.

---

## 2. Animal 8 (`self_and_pronouns`): First-, Second-, and Third-Person Pronoun Binding

We expanded the shared vocabulary pool to `48` plain-English words (`SHARED_VOCAB_48`, adding `I, you, me, my, your, he, she, his, her, we` and arithmetic words `zero, five, six, more, less, add`) and tested two pronoun-resolution regimes passing all four Menagerie admission gates (`1..6` count answers, `~16.7%–21.7%` floor):

- **First/second-person *de se* perspective shift (`my / your / I`):** When `Lily` whispers `"my four your two"` (never uttering the words `"Lily"` or `"Sam"`) and `Sam` sees `"Sam found one more star. Question: How many stars do I have now?"` (with **no** prompt telling the model that `"I"` is `Sam`!), `sam_unified.npz` must resolve `Lily`'s `"your"` and the question's `"I"` to `"Sam"` inside its own weights, reaching **`48.3%`** exact count accuracy (`~2.9x` the six-choice chance floor).
- **Combined bidirectional & unseen-name pronoun binding:** Overall two-kid live pronoun accuracy rose from **`21.7%` (`A1` channel-off floor) and `17.5%` (`A3` message shuffle) up to `51.7%`** (`Lily -> Sam`; `48.3%` `Sam -> Lily`), and generalized zero-shot to **`45.8%`** on **`A15` unseen third-person bystander names** (`Jack`, `Lucy`, `Max`, `Nora`, vs. `18.3%` under `A3` shuffle).

---

## 3. Animal 9 (`split_math`): Two-Step Mental Arithmetic & What the `5x5` Latin Holdout Caught

In `Animal 9`, the speaker sees a two-step basket story (e.g., *"Sam started with two marbles in the basket and then found two more marbles"*, or *"started with five and gave away two"*) under a strict two-word channel cap (`"my four"`), forcing **Step-1 mental arithmetic** before speaking. The listener holds a private basket $y \in \{1..5\}$ and must compute `sum` ($x + y \in [2..10]$), `diff` ($|x - y| \in [0..4]$), or perspective-relative `compare` (*"Do I have more, less, or the same as you?"*). To separate genuine algorithmic calculation from table lookup, we withheld an exact **`5x5` permutation transversal of `(x, y)` pairs** (`{(1,4), (2,2), (3,5), (4,1), (5,3)}`) from all training rows (`A15`).

The results draw a remarkably crisp line between representation, relational comparison, and single-token addition lookup:

1. **Step-1 mental arithmetic in the speaker (`83.3%–85.0%`):** Both kids learned to mentally add or subtract their two-step basket story and emit the single net count (`"my three"`, `"my four"`) at **`83.3%–85.0%`** accuracy across seen and unseen pairs alike.
2. **Perspective-relative comparison (`80.0%` seen $\rightarrow$ `78.3%` `A15` unseen pairs):** Comparing `"my one"` against `"I have four"` (*"Do I have more, less, or the same as you?"*) generalized almost losslessly from **`80.0%`** on seen pairs to **`78.3%`** on never-seen `(x, y)` pairs (including `(2, 2) -> same`), beating `A1` channel-off and `A3` shuffle (`62.5%–63.3%`).
3. **Addition (`69.2%` seen vs. `0.0%` exact / `±1` nearest-neighbor on `A15` withheld sums):** On the `20` trained `(x, y)` basket pairs, two-kid addition jumped **`+42.5` points** above the single-agent floor (`26.7%` `A1` floor and `26.7%` `A12` lobotomy $\rightarrow$ **`69.2%`** live, e.g., `"my four"` + `"I have five"` $\rightarrow$ **`nine`**). On the `5` withheld `(x, y)` transversal sums, however, exact-match accuracy dropped to **`0.0%`** because the listener consistently predicted the **nearest seen neighbor (`±1`)**—for example, predicting `seven` (`3 + 4` or `2 + 5`) on withheld `3 + 5 = eight`! Without an intermediate counting trace (tallying `"five, six, seven, eight"`), a `23M` transformer answering in a single token memorizes seen addition facts as a lexical table and interpolates `±1` on missing cells—pointing directly to **counting-scratchpad whispers** as the next mechanism test for algorithmic OOD arithmetic.
