# emergent-inference

multi-agent reinforcement learning laboratory under the [Thoughtscape](https://github.com/tjamescouch/thoughtscape) studio studying whether cooperative two-player discrete signaling over split logical premises induces zero-shot deductive reasoning.

## components

- [deduction-generator](components/deduction-generator.md) - generates mirror-balanced split-premise Horn deduction worlds and hashes locked evaluation sets
- [dual-oracle-and-shortcuts](components/dual-oracle-and-shortcuts.md) - cross-verifies every world against independent truth-table and Z3 SAT oracles and audits single-view and lexical shortcuts
- [signaling-objectives](components/signaling-objectives.md) - defines TeX-above-SEL cooperative signaling objectives, KL bottlenecks, and closed-world conjunctive groundedness
- [rl-training-streams](components/rl-training-streams.md) - trains and evaluates PyTorch causal LMs, native `sel2metal` Selection Calculus shaders, and relational clause-graph policies
- [signaling-menagerie](components/signaling-menagerie.md) - benchmarks bounded-lexicon cooperative and strategic signaling games across causal knockouts `A1` through `A16`

## behaviors

- [dual-oracle-verification](behaviors/dual-oracle-verification.md) - proves 100% unique joint deductibility and exact `50.0%` (`1/K`) single-player and lexical-shortcut ceilings
- [two-player-signaling-and-transfer](behaviors/two-player-signaling-and-transfer.md) - trains coupled two-player policies on split premises and measures zero-shot solo transfer on locked out-of-distribution sets
- [sel-ast-ablation-and-locks](behaviors/sel-ast-ablation-and-locks.md) - enforces SHA-256 evaluation locks, pure-SEL `src/` hygiene, and `SelMutator` syntax-tree ablations

## constraints

see [constraints.md](constraints.md)
