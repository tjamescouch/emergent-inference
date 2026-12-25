# Menagerie Signalling-Game Ablation Results (`bigbabytalk` + `sel2metal`)

This report summarizes live runs on Apple Silicon Metal (`--backend metal-f32`) following
[docs/MENAGERIE.md](MENAGERIE.md) across our from-scratch `bigbabytalk` checkpoints.

## 1. Admission Gates, `SEL` Channel Ceilings, and Prompted Games 2 & 3

On **`grid_map`**, all four admission gates passed: the channel-off floor sat at `26.0%` against a `100.0%` full-information ceiling, hidden-state entropy was `11.0` bits, lobotomizing the listener's local state (`A12`) capped accuracy at `54.0%`, and bag-of-words logistic regression on the listener's view scored `26.0%`. Solving `src/models/menagerie_encoder.sel` via `sel2metal` traced an information-theoretic ceiling of `25.0%` at 0 bits ($M=1$), `50.0%` at 1 bit ($M=2$), `69.4%` at 2 bits ($M=4$), and `87.5%` at 3 bits ($M=8$).

With zero weight updates on `grid_map`, **`A2_80M_bpe`** moved from `24.5%` with the channel off (`A1`, $k=0$) to `27.5%` at $k=1$, `31.0%` at $k=2$, and `27.5%` at $k=3$ (closing `2.0%` of the gap), while collapsing to `22.5%` under message shuffle (`A3`) and `22.5%` under listener lobotomy (`A12`).

With zero weight updates on `grid_map`, **`chat_r2_08_simplewiki_max`** moved from `22.5%` with the channel off (`A1`, $k=0$) to `24.0%` at $k=1$, `21.5%` at $k=2$, and `28.5%` at $k=3$ (closing `3.4%` of the gap), while collapsing to `21.5%` under message shuffle (`A3`) and `22.5%` under listener lobotomy (`A12`).

On **`referential_objects`**, all four admission gates passed: the channel-off floor sat at `21.0%` against a `100.0%` full-information ceiling, hidden-state entropy was `7.0` bits, lobotomizing the listener's local state (`A12`) capped accuracy at `26.0%`, and bag-of-words logistic regression on the listener's view scored `26.0%`. Solving `src/models/menagerie_encoder.sel` via `sel2metal` traced an information-theoretic ceiling of `25.0%` at 0 bits ($M=1$), `50.0%` at 1 bit ($M=2$), `75.0%` at 2 bits ($M=4$), and `95.8%` at 3 bits ($M=8$).

With zero weight updates on `referential_objects`, **`A2_80M_bpe`** moved from `26.0%` with the channel off (`A1`, $k=0$) to `32.5%` at $k=1$, `56.0%` at $k=2$, and `60.0%` at $k=3$ (closing `49.4%` of the gap), while collapsing to `19.5%` under message shuffle (`A3`) and `24.0%` under listener lobotomy (`A12`).

With zero weight updates on `referential_objects`, **`chat_r2_08_simplewiki_max`** moved from `24.5%` with the channel off (`A1`, $k=0$) to `35.0%` at $k=1$, `31.0%` at $k=2$, and `34.5%` at $k=3$ (closing `17.1%` of the gap), while collapsing to `24.0%` under message shuffle (`A3`) and `28.5%` under listener lobotomy (`A12`).

## 2. Animal 1 (Split-Premise Logic) Hint Ladder & Claim A Knockouts

Each model trained for `240` episodes per stage on shallow depths `[1, 2]` using Hint Ladder Levels `0–2` only, and was tested on held-out Level 3 (`not one` / `not two`), held-out Level 4 (oracle silent, live `Agent0 -> Agent1` dialogue), locked `deeper.jsonl` (`depths 4–5`), and locked `reworded.jsonl`.

**`A2_80M_bpe`** (84,387,072 weights, $L=256$) passed the Level-0 hint check (`52.0%` to `100.0%`). Its channel-off floor (`A1`) sat at `48.0%` in-distribution (`49.3%` on `deeper`). In the supervised two-agent ladder (Stages 1+2), held-out Level-3 accuracy reached `52.0%` (`50.0%` on `deeper`), and held-out Level-4 live dialogue reached `52.0%` in-distribution, `50.0%` on `deeper`, and `50.7%` on `reworded`. After Stage-3 anchored RL, Level-4 accuracy stood at **`53.3%`** in-distribution, **`50.0%`** on `deeper` (`11.8%` gap closed), and **`50.7%`** on `reworded` (frozen-model message perplexity `1258.95`).

Against the Claim A controls on `A2_80M_bpe`, keeping the hints while turning off the partner speaker (`A8`) scored `52.0%` in-distribution and `50.0%` on `deeper` at Level 4; direct full-information supervision (`A9-direct`) scored `48.0%` in-distribution and `50.0%` on `deeper`; and trace supervision (`A9-trace`) scored `48.0%` and `50.0%`. Shuffling Stage-3 messages (`A3`) moved in-distribution accuracy to `53.3%`; swapping in an independently trained fresh listener (`A6`) scored `48.0%` (`+5.3` points drop); removing the KL anchor (`A7`) gave `52.0%` with message perplexity `24843.75`; starting cold without the ladder (`A10`) scored `48.0%`; hard step-boundary fading (`A11`) scored `50.0%` on `deeper`; and lobotomizing the listener's premises (`A12`) returned `48.7%`.

**`chat_r2_08_simplewiki_max`** (70,036,224 weights, $L=256$) passed the Level-0 hint check (`60.0%` to `100.0%`). Its channel-off floor (`A1`) sat at `52.0%` in-distribution (`50.0%` on `deeper`). In the supervised two-agent ladder (Stages 1+2), held-out Level-3 accuracy reached `48.0%` (`50.0%` on `deeper`), and held-out Level-4 live dialogue reached `48.0%` in-distribution, `50.0%` on `deeper`, and `49.3%` on `reworded`. After Stage-3 anchored RL, Level-4 accuracy stood at **`48.0%`** in-distribution, **`50.0%`** on `deeper` (`0.0%` gap closed), and **`49.3%`** on `reworded` (frozen-model message perplexity `697.27`).

Against the Claim A controls on `chat_r2_08_simplewiki_max`, keeping the hints while turning off the partner speaker (`A8`) scored `46.7%` in-distribution and `48.7%` on `deeper` at Level 4; direct full-information supervision (`A9-direct`) scored `48.0%` in-distribution and `50.0%` on `deeper`; and trace supervision (`A9-trace`) scored `49.3%` and `49.3%`. Shuffling Stage-3 messages (`A3`) moved in-distribution accuracy to `48.0%`; swapping in an independently trained fresh listener (`A6`) scored `48.0%` (`+0.0` points drop); removing the KL anchor (`A7`) gave `48.0%` with message perplexity `66.78`; starting cold without the ladder (`A10`) scored `43.3%`; hard step-boundary fading (`A11`) scored `50.0%` on `deeper`; and lobotomizing the listener's premises (`A12`) returned `48.0%`.

## 3. Claim B — Cross-Game Word Survival (`A5`) Across Animals 1, 2, and 3

Across all three games on **`A2_80M_bpe`**, `2` words cost at least `0.5` points of payoff when deleted in two or more games: `big` (G1 `+0.000`, G2 `+0.005`, G3 `+0.075`), `dark` (G1 `+0.000`, G2 `+0.005`, G3 `+0.140`). Meanwhile, the four deliberate padding words showed deltas of `very` (`+0.000` / `+0.000` / `+0.000`), `just` (`+0.000` / `+0.000` / `+0.000`), `soon` (`+0.000` / `+0.000` / `+0.000`), `well` (`+0.000` / `+0.020` / `-0.030`).

Across all three games on **`chat_r2_08_simplewiki_max`**, `0` words cost at least `0.5` points of payoff when deleted in two or more games: none crossed the two-game threshold yet. Meanwhile, the four deliberate padding words showed deltas of `very` (`+0.000` / `+0.000` / `+0.000`), `just` (`+0.000` / `+0.000` / `+0.000`), `soon` (`+0.000` / `+0.025` / `-0.030`), `well` (`+0.000` / `+0.000` / `+0.000`).

