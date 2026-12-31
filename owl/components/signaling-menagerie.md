# signaling-menagerie

bounded-lexicon cooperative and strategic multi-agent signaling suite (`SHARED_VOCAB_32`), causal ablation battery `A1`–`A16`, wake-sleep village consolidation, and Kindera interpretability engine.

## state

- 32-word RISC protocol (`SHARED_VOCAB_32`) and Animals 1–7 environments in [`emergent_inference/menagerie.py`](../../emergent_inference/menagerie.py) and [`emergent_inference/menagerie_push.py`](../../emergent_inference/menagerie_push.py).
- domain signaling games (`clue_game.py`, `cooperative_quest.py`, `whisper_chess.py`, `theory_of_mind_game.py`, `courtroom_trial_game.py`, `charades_navigation_game.py`, `mental_stack_game.py`, `grammar_tense_games.py`, `morphosyntax_games.py`, `hole_patching_games.py`, `corpus_reading_comp.py`) in [`emergent_inference/`](../../emergent_inference/).
- twin-agent wake-sleep consolidation (`twin_kids.py`, `wake_sleep_village.py`) and local mechanistic-interpretability HTTP engine ([`scripts/kindera_server.py`](../../scripts/kindera_server.py)).
- compiled empirical reports under [`results/`](../../results/).

## capabilities

- wrap any `SplitProblem` into a mirror-symmetric 2-route signaling episode (`wrap_split_logic_episode`) whose route ordering coin is independent of $(C_1, C_2)$, preserving exact `50.0%` single-agent chance while allowing open-vocabulary or `reworded` transfer across a fixed discrete channel.
- test genuine compositional communication via knockouts: `A1` no-channel floor, `A3` message shuffle, `A6` cross-seed stranger pairing, `A7` unregularized drift (`beta = 0`), `A10` cold-start RL, `A12` listener premise lobotomy, and `A14` Crawford–Sobel conflict-of-interest bias sweep.
- consolidate multi-turn evicted context into BPE weights within a bounded Frobenius trust-region ball during sleep and verify zero-context recall after full KV flush.

## interfaces

exposes:
- `wrap_split_logic_episode(problem) -> MenagerieEpisode` in [`emergent_inference/menagerie.py`](../../emergent_inference/menagerie.py)
- CLI subcommands `menagerie` and `menagerie-push` in [`emergent_inference/cli.py`](../../emergent_inference/cli.py)
- `BigBabyTalkKinderaEngine` in [`scripts/kindera_server.py`](../../scripts/kindera_server.py)

depends on:
- [deduction-generator](deduction-generator.md) and [signaling-objectives](signaling-objectives.md)

## invariants

- all discrete channel emissions in `menagerie` belong strictly to `SHARED_VOCAB_32` (`<= 32` words).
- a communicative protocol passes causal verification only when live two-player accuracy exceeds `A1` (no message), `A3` (permuted message), and `A12` (lobotomized listener premises) simultaneously by statistically non-overlapping margins.
