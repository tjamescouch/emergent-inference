# Emergent inference: plan for Carbon

Dec 23, 2026 · @James Couch

## Summary

This plan tests one claim: a language model that already knows English can acquire deductive inference by playing a cooperative game under reinforcement learning, with no labelled reasoning data.

Two copies of a small pretrained model each hold half the premises of a logic problem. They exchange short English messages and are rewarded when both answer correctly. The message budget is too small to copy the premises across, so each agent has to derive conclusions and send only those.

The result that matters is transfer. After training, the model is tested alone, with all premises in view, on problems harder and differently worded than any it played. The game counts as working only if that score rises while the messages stay readable English.

- **Deliverable:** an open-source repo with a one-command reproduction and a short technical note stating the result, positive or negative.
- **Scope limit:** “inference” here means deductive inference over stated facts and rules. Pragmatic inference and textual entailment are separate studies.

## Game design

The game is built so that deriving conclusions is the cheapest way to win. Each property below closes one shortcut.

- **Problem generator.** A seeded program emits Horn-clause problems in templated English: facts (“Ann is tall”), rules (“If someone is tall and kind, they are brave”) and one yes/no query. A forward-chaining solver computes the answer and the proof depth, which is the number of rule applications needed. Labels are balanced at 50% yes.
- **Split.** Each problem has two disjoint candidate chains to the query, chain 1 and chain 2. Agent A holds the first part of exactly one chain, which derives an intermediate fact. Agent B holds the second part of exactly one chain, which runs from that chain’s intermediate fact to the query. The answer is yes when both hold parts of the same chain and no when they hold parts of different chains.
  Which chain each agent holds is an independent fair coin, and names are randomised, so each agent’s view is equally likely under yes and no. The best possible score from one half alone is exactly 50%. Distractor facts and rules are drawn independently of the label. Which agent holds the first part is also randomised.
  Proof depth is the length of the full chain. A has to derive its intermediate fact and send it; B has to check whether its rules continue from that fact and report back.
- **Protocol.**
  1. Each agent sees its own premises and the query.
  2. Agents alternate messages for 2 rounds, 4 messages in total.
  3. Each message is capped at 12 tokens, so each agent sends at most 24 tokens. Each agent’s premises are at least 80 tokens, which keeps its outgoing budget at or below 30% of them.
  4. Both agents emit yes or no.
  5. Shared reward: 1 if both are correct, 0 otherwise.

| Property | Shortcut it closes |
| :--- | :--- |
| Split premises, verified undecidable alone | Answering without the partner |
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

- **Solo format.** The primary score uses a scratchpad: the model writes up to 48 tokens of free text, the same as the game’s total message budget, and then the answer is constrained to yes or no. The secondary score is direct: yes or no on the next token with no scratchpad. Every arm is scored in both formats with the same two prompts. The solo prompt reuses the game’s agent template so that the game arms see a familiar layout.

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

### Success criteria (defaults before the lock)

1. `G-KL` beats `P` on the Deeper set, in the scratchpad format, by at least 5 points of accuracy, with a 95% interval across seeds that excludes zero.
2. `G-KL` message perplexity is at most 1.5 times that of the premise sentences.
3. At least 80% of parsed `G-KL` messages follow from the sender’s premises.

The comparison of `G-KL` with `S` (and `S-trace`) is reported as a number with its interval and no pass mark. All criteria and the evaluation sets are committed before the first training run of Phase 3.

## Work steps for Carbon

1. **Phase 0: setup and related work.**
   - Create the repo with a pinned environment and a single entry point, `make reproduce`.
   - Write `docs/RELATED.md`: one paragraph each on AI-safety debate, prover-verifier games, language drift in communicating agents, and self-play for reasoning, with links to the papers actually opened.
   - Confirm the external benchmark and the base model.
   - Gate: James approves the open decisions.
2. **Phase 1: generator and solver.**
   - Implement the generator, the forward-chaining solver, the splitter and the template parser, with unit tests.
   - Property tests: for every problem, the mirror problem with the same view for one agent and the opposite label is generated with equal probability; labels are 50% yes at every depth; the same seed gives the same problem.
   - Run the bag-of-words artefact check on whole problems and on each agent’s half alone.
   - Generate and commit the four evaluation sets.
   - Gate: all tests pass and the artefact check is within 2 points of 50%.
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
