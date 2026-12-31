# deduction-generator

deterministic two-chain split-premise Horn world generator (`Generator v2`) and SHA-256-locked evaluation dataset builder.

## state

- unary ground atoms `Fact(entity, attr)` and universally quantified 2-antecedent positive Horn rules `Rule(antecedents=(a_1, a_2), consequent=c)` in [`emergent_inference/logic.py`](../../emergent_inference/logic.py).
- two strictly disjoint lexical and syntactic template families (`train` vs `reworded`) in [`emergent_inference/dictionary.py`](../../emergent_inference/dictionary.py) and [`emergent_inference/templates.py`](../../emergent_inference/templates.py).
- `SplitProblem` episodes (`agent_a`, `agent_b`, `query`, `label`, `c_first`, `c_second`, `first_holder`, `intermediate_fact`, `unsupported_intermediate_fact`) in [`emergent_inference/generator.py`](../../emergent_inference/generator.py).
- four locked 300-item evaluation sets (`in_distribution` depths `1..3`, `deeper` depths `4..5`, `reworded` depths `1..3`, and external `ProofWriter` `AttNoneg-CWA`) governed by [`emergent_inference/eval_sets.py`](../../emergent_inference/eval_sets.py) and [`data/eval/manifest.json`](../../data/eval/manifest.json).

## capabilities

- construct two competing multi-hop proof chains $r \in \{1, 2\}$ of total depth $d \in \{1, \dots, 5\}$ split across two players at cut $k = \lceil d/2 \rceil$, where one chain holds in `first_half` ($C_1 \in \{1, 2\}$) and one chain holds in `second_half` ($C_2 \in \{1, 2\}$).
- plant query-entity near-miss distractors ($1$ of $2$ antecedents satisfied on `query.entity`, partner antecedent assigned to a distractor entity) on every broken chain slot so surface entity-attribute counts and local partial backward lookbacks carry zero label signal.
- pad and shuffle both halves independently to satisfy minimum BPE premise-token floors (`>= 60` tokens per player).

## interfaces

exposes:
- `generate_problem(seed, depth, template_family, token_counter, min_premise_tokens, force_chain_choices) -> SplitProblem` in [`emergent_inference/generator.py`](../../emergent_inference/generator.py)
- `load_eval_set(path) -> List[EvalItem]` and `generate_all_eval_sets(...)` in [`emergent_inference/eval_sets.py`](../../emergent_inference/eval_sets.py)

depends on:
- `forward_chain` in [`emergent_inference/logic.py`](../../emergent_inference/logic.py)

## invariants

```math
Y(C_1, C_2) = \mathbb{I}[C_1 = C_2] \in \{0, 1\}, \qquad (C_1, C_2) \sim \mathrm{Unif}\!\left(\{1, 2\}^2\right)
```

- combined premises $(F_A \cup F_B, R_A \cup R_B)$ entail `query` at exact minimal proof depth `d` when $C_1 = C_2$ (`label == "yes"`) and do not entail `query` when $C_1 \neq C_2$ (`label == "no"`).
- neither half-theory $(F_A, R_A)$ nor $(F_B, R_B)$ alone ever entails `query`.
- zero open-class entity names or attribute adjectives overlap between `template_family="train"` and `template_family="reworded"`.
