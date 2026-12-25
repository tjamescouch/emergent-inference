# Emergent inference: plan for Carbon

Dec 23, 2026 · @James Couch

## Summary

This plan tests one claim: a language model that already knows English can acquire deductive inference by playing a cooperative game under reinforcement learning, with no labelled reasoning data.

Two copies of a small pretrained model each hold half the premises of a logic problem. They exchange short English messages and are rewarded when both answer correctly. The message budget is too small to copy the premises across, so each agent has to derive conclusions and send only those.

The result that matters is transfer. After training, the model is tested alone, with all premises in view, on problems harder and differently worded than any it played. The game counts as working only if that score rises while the messages stay readable English.

- **Deliverable:** an open-source repo with a one-command reproduction and a short technical note stating the result, positive or negative.
- **Scope limit:** “inference” here means deductive inference over stated facts and rules. Pragmatic inference and textual entailment are separate studies.
- **Menagerie & Hint-Ladder Extension (Dec 24, 2026):** See [**docs/MENAGERIE.md**](MENAGERIE.md) for the multi-game signalling reformulation (Games 1–3, shared 32-word RISC pool, 5-level Hint Ladder, 3 Speaker Stages, `SEL` optimal-encoder ceilings, and Ablations `A1`–`A16` on from-scratch `bigbabytalk` `84M` `A2_80M_bpe` and `70M` `r2_08` Metal checkpoints), which extends this plan while keeping Generator v2 and all locked `data/eval/manifest.json` SHA-256 hashes intact.

## Two-stream experimental program (pre-registered addendum, Dec 23, 2026)

Our broader research goal is to train a language model **entirely from scratch** in [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel) / [`sel2metal`](https://github.com/tjamescouch/sel2metal) ([`bigbabytalk`](https://github.com/tjamescouch/bigbabytalk)) and test whether cooperative communication induces deductive inference without third-party pretrained weights. Running the game exclusively on a custom from-scratch stack, however, confounds two distinct failure modes:

1. **Mechanism hypothesis:** Given a ~100M-parameter model that indisputably already knows English, does a cooperative split-premise RL game (with KL anchoring) induce deductive inference that transfers to solo out-of-distribution evaluation?
2. **From-scratch baseline & toolchain adequacy:** Does a from-scratch `bigbabytalk` checkpoint already possess enough baseline comprehension of conditional English (`"If someone is A and B, they are C."`, `"Is X Y?"`) and enough context length ($L \ge 384$, since combined solo premises $\ge 160$ tokens plus header, query, and 48-token scratchpad span ~240–320 tokens, exceeding Ladder A's fixed $L = 128$ `posenc`), without toolchain or pretraining confounds?

To separate the scientific mechanism from our own toolchain while respecting wall-clock compute constraints, we pre-register **two sequential streams** sharing the exact same generator, solver, six-arm design, and locked evaluation sets (`data/eval/manifest.json`):

| Stream | Base model & stack | Purpose | Status & gate |
| :--- | :--- | :--- | :--- |
| **Stream 1: Pretrained reference** *(this repo)* | `openai-community/gpt2` (124M, WebText pretrained) in standard PyTorch (`make reproduce`) | Unconfounded test of the emergent-inference game mechanism on a standard community baseline | **Runs first** (Phases 2–4); published in full whether positive or null |
| **Stream 2: From-scratch `sel`** *(this repo)* | From-scratch `bigbabytalk` `r2_08` (`ALiBi + RMSNorm + SwiGLU`, $\ge 70\text{M}$ params, analytic ALiBi compiled at $L \ge 384$) via [`src/models/emergent_game.sel`](../src/models/emergent_game.sel) on `sel2metal` (`make sel-reproduce`) | End-to-end test of emergent inference in a model trained 100% from scratch in Selection Calculus with zero external weights | **Gated on Stream 1** (see rule below; code & `< 1e-11` `sel2metal` CPU referee implemented and tested) |

### Pre-registered gating decision rule (Stream 1 $\rightarrow$ Stream 2)

1. **If Stream 1 is null (or fails Gate 2):** If Stream 1 fails Phase 2 Gate 2 (`G-KL` fails to beat `N` in-game at depth 1) or fails any of the three locked Phase 4 success criteria on `gpt2` (124M), we publish the Stream 1 null result in `docs/RESULTS.md` and **do not execute Stream 2 RL**. A game dynamic that fails to produce transferable inference starting from mature WebText English will not be rescued by a weaker from-scratch English baseline, and stopping saves multi-day `sel2metal` RL compute.
2. **If Stream 1 passes all three success criteria:** Stream 2 is unlocked. Before spending self-play RL compute on a from-scratch `bigbabytalk` `r2_08` checkpoint (multi-pass pretrained at $L \ge 384$), that checkpoint must first clear a **Step 0 language-format gate** mirroring Phase 2: supervised direct Arm `S` must reach $\ge 60\%$ accuracy on `in_distribution` (confirming the from-scratch weights and BPE vocabulary can parse the English premises and query layout). All six arms (`P`, `N`, `S`, `S-trace`, `G-KL`, `G-free`) then run in `.sel` (`MsgMask` carrying `BETA * kl_tok`, `AnsMask` carrying `BETA = 0`, and partner/prompt tokens masked to `0`) and are scored on the identical locked `data/eval/*.jsonl` sets.

## Game design

The game is built so that deriving conclusions is the cheapest way to win. Each property below closes one shortcut.

- **Problem generator (v2).** A seeded program (`emergent-inference:v2`) emits Horn-clause problems in templated English: facts (“Ann is tall”), rules (“If someone is tall and kind, they are brave”) and one yes/no query. A forward-chaining solver computes the answer and the proof depth, which is the number of rule applications needed. Labels are balanced at 50% yes.
- **Split (Generator v2 — closing relational shortcuts).** Each problem has two candidate chains to the query, chain 1 and chain 2, split at $k = 0$ (depth 1) or $k = \lceil \text{depth} / 2 \rceil$ ($\text{depth} \ge 2$):
  1. *Rules for both chains in each half:* The first-part holder gets rules $1 \dots k$ of **both** chain 1 and chain 2; the second-part holder gets rules $k+1 \dots \text{depth}$ of **both** chains.
  2. *Facts support one chain per half; the other is a near miss:* Each agent's independent fair coin picks its supported chain, which gets every fact its rules need on the query entity. In the unsupported chain, one needed fact—at a break slot drawn uniformly *before* the chain coins—is reassigned to another entity (e.g., “Uma is neat” becomes “Sam is neat”), so the attribute word remains present in the text without binding to the query entity.
  3. *Query-entity distractors:* Each half includes at least one distractor rule that fires for the query entity and one that nearly fires for the query entity.
  4. *Exact mirror & solver invariants:* Because break slots, names, and sentence permutations are drawn before the two fair chain coins, flipping the partner's coin leaves an agent's view character-identical while flipping the label (`yes` $\leftrightarrow$ `no`), keeping the single-half Bayes floor at 50%. The solver verifies that the first half alone entails the supported chain's intermediate fact (in $k$ steps) and does **not** entail the unsupported chain's intermediate fact.
  Proof depth is the length of the full chain. In a solo “yes” problem, one chain is intact end-to-end and the other is broken twice; in a solo “no” problem, each chain is broken once (one in its first part and one in its second), so confirming “yes” requires tracing an intact chain all the way to its base fact. (Note: at depth 1, $k = 0$, so the first-part holder has no chain rules and looks up which base fact binds to the query entity; depth-1 in-game gains show channel use rather than inference.)
- **Protocol.**
  1. Each agent sees its own premises and the query.
  2. Agents alternate messages for 2 rounds, 4 messages in total.
  3. Each message is capped at 12 tokens, so each agent sends at most 24 tokens. Each agent’s premises are at least 80 tokens, which keeps its outgoing budget at or below 30% of them.
  4. Both agents emit yes or no.
  5. Shared reward: 1 if both are correct, 0 otherwise *(open pre-lock proposal: split learning signal with answer cross-entropy on solver label + mean correct-answer probability reward for message tokens)*.

| Property | Shortcut it closes |
| :--- | :--- |
| Split premises, verified undecidable alone | Answering without the partner |
| Both chains' rules in each half + near-miss entity reassignment | In-game missing-word lookup & solo dangling-antecedent check |
| Firing & near-firing distractors on the query entity | Finding relevant rules by query-entity name alone |
| Token cap below premise length | Copying premises instead of deriving conclusions |
| Fresh seeded problems every episode | Memorising answers |
| Solver-checked reward | Being rewarded for persuasive but wrong messages |
| Randomised entity and attribute names | Learning a fixed code word per fact |

- **Curriculum.** Training uses depths 1 to 3. Depths 4 and 5 are never played and are held out for evaluation.

## First experiment

The experiment compares six arms that share one base model, one generator and one evaluation set. Only the training signal differs.

### Fixed setup

- One small pretrained causal language model, about 100M parameters, in PyTorch. The exact model is an open decision.
- Both agents share weights (self-play). A role tag in the prompt says which agent is speaking.
- Policy-gradient training (PPO, or REINFORCE with a learned baseline) over message tokens and the answer token.
- 5 seeds per arm. The seed fixes model initialisation of any new parameters, problem order and sampling.
- Equal budget: every trained arm sees the same number of problems.
- **Credit assignment.** Each agent’s actions are the tokens it emitted: its two messages and its answer. Tokens received from the partner are observations, not actions. Both agents’ actions are updated with the same scalar reward, and the baseline is conditioned on the acting agent’s own view. The KL penalty applies to message tokens only, not to the constrained answer token.

### Arms

| Arm | Training signal | What it shows |
| :--- | :--- | :--- |
| `P`: pretrained | None | Starting point |
| `N`: no communication | RL, messages blanked | Floor; confirms the split holds at 50% |
| `S`: supervised, direct | One model sees all premises; cross-entropy on the solver’s yes/no label | What the generator’s answer labels alone buy |
| `S-trace`: supervised, with derivation | One model sees all premises; cross-entropy on the solver’s derivation in templated English, cut to 48 tokens, then the label | What the generator’s proofs buy; the fair control for scratchpad scoring |
| `G-KL`: game, anchored | Game reward plus a per-token KL penalty to the frozen pretrained model | The main claim |
| `G-free`: game, unanchored | Game reward only | How much drift the anchor prevents |

- **KL coefficient.** Sweep three values on seed 0 at depth 1 only, pick the largest that still beats arm N, then freeze it for all seeds and depths.

## Measurement

Every arm is scored the same way: the trained model answers alone, with all premises in one prompt. In-game accuracy is reported but is not the result.

- **Solo format & diagnostic breakdown.** The primary score uses a scratchpad: the model writes up to 48 tokens of free text, the same as the game’s total message budget, and then the answer is constrained to yes or no. The secondary score is direct: yes or no on the next token with no scratchpad. Every arm is scored in both formats with the same two prompts. The solo prompt reuses the game’s agent template so that the game arms see a familiar layout. Solo results also break down `"yes"` accuracy by depth and `"no"` accuracy by break slot alongside the truncated-lookback reference curves (`0..depth` backward-chaining steps) to show how many steps each model actually traces. Depth-1 in-game scores are reported as a channel-use check, not cited as evidence of inference.

### Evaluation sets (all generated once and locked before any training)

| Set | Contents | Tests |
| :--- | :--- | :--- |
| In-distribution | Depths 1 to 3, training templates, unseen seeds | Learning at all |
| Deeper | Depths 4 and 5 | Longer chains than were ever played |
| Reworded | Depths 1 to 3, new sentence templates and a disjoint name vocabulary | Dependence on surface form |
| External | A public rule-reasoning benchmark of the same kind | Transfer off the generator |

### Drift and communication checks (game arms only)

- Message perplexity under the frozen pretrained model, compared with the perplexity of the premise sentences.
- Share of messages that a template parser reads as a well-formed fact, and share of those that the solver confirms follow from the sender’s premises.
- Message shuffle: swap each episode’s messages with another episode’s. In-game accuracy should fall to 50%. If it does not, the agents are not using the channel.

### Success criteria (defaults & proposed Deeper extrapolation bar before the lock)

1. `G-KL` beats `P` on the Deeper set, in the scratchpad format, by at least 5 points of accuracy, with a 95% interval across seeds that excludes zero *(proposed revision awaiting lock sign-off: `G-KL` scratchpad accuracy on `Deeper` must also exceed the 3-step truncated-lookback line—~65%, recomputed on the locked `deeper.jsonl` set—with a 95% interval across seeds excluding that bar, demonstrating extrapolation beyond the 3-step training horizon)*.
2. `G-KL` message perplexity is at most 1.5 times that of the premise sentences.
3. At least 80% of parsed `G-KL` messages follow from the sender’s premises.

The expected direction of `G-KL` against `S` and `S-trace` on `Deeper` and `Reworded` is stated before the Phase 3 lock, and comparisons are reported with 95% intervals. All criteria and the evaluation sets are committed before the first training run of Phase 3.

### Open pre-lock decisions (v2 dev note)

- [ ] Approve split learning signal (`answer` cross-entropy on solver label + mean correct-answer probability reward for message tokens across `N`, `G-KL`, `G-free`).
- [ ] Keep depth 1 in the curriculum as a channel-lookup warm-up, or start training at depth 2.
- [ ] Adopt the 3-step lookback line (~65% on `Deeper`) as an added bar for Criterion 1.
- [ ] Pre-register the expected direction of `G-KL` against `S` and `S-trace`.
- [ ] Set the episode ceiling for the depth-1 pilot budget ladder (`1,200`, `12,000`, `120,000`).

## Work steps for Carbon

1. **Phase 0: setup and related work.**
   - Create the repo with a pinned environment and a single entry point, `make reproduce`.
   - Write `docs/RELATED.md`: one paragraph each on AI-safety debate, prover-verifier games, language drift in communicating agents, and self-play for reasoning, with links to the papers actually opened.
   - Confirm the external benchmark and the base model.
   - Gate: James approves the open decisions.
2. **Phase 1: generator, solver, and shortcut battery.**
   - Implement Generator v2, the forward-chaining solver, the splitter and the template parser, with unit tests.
   - Property tests: mirror problem with identical agent view and opposite label is generated with equal probability; labels are 50% yes at every depth; same seed gives same problem; neither half entails the query; the supported intermediate is derivable from the first half alone and the unsupported intermediate is not.
   - Run the bag-of-words artefact check (`50% ± 2%`) and the **shortcut battery** (`tests/test_shortcuts.py`, 2,000 problems per depth and template family: in-game missing-word lookup `50% ± 3%`, solo dangling antecedent `50% ± 3%`, count features `50% ± 3%` on whole/A/B, truncated lookback $\ge 2$ steps short $\le 70\%$, full lookback curves reported, plus external ProofWriter diagnostic report).
   - Regenerate and commit the generated evaluation sets (`in_distribution`, `deeper`, `reworded`, keeping `external` unchanged) and updated `manifest.json`.
   - Gate: all unit, property, bag-of-words, and shortcut-battery checks pass.
3. **Phase 2: baselines and a working game loop.**
   - Score arm `P`. Train arms `N` and `S` on seed 0.
   - Train `G-KL` at depth 1 on seed 0 and run the KL sweep.
   - Gate: `N` is at 50% within noise, `S` learns the in-distribution set, and `G-KL` beats `N` in-game at depth 1.
4. **Phase 3: full run.**
   - Commit the success criteria, the KL coefficient and the evaluation-set hashes. Record that commit as the lock.
   - Train all arms, 5 seeds, depths 1 to 3.
   - Gate: every run finishes and logs its config, seed and commit.
5. **Phase 4: evaluation and note.**
   - Score every arm on the four sets and run the drift and shuffle checks.
   - Write `docs/RESULTS.md`: one table of arms by sets with intervals, one drift plot, ten sample dialogues chosen by seed and not by hand, and a limitations section.
