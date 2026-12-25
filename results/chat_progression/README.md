# Qualitative Chat Progression Across the `bpe.sel` Scaling & Curriculum Lineage (`2.93M` $\rightarrow$ `104.64M` `L = 1024`)

How does conversational coherence actually evolve as a from-scratch Selection Calculus transformer ([`src/models/bpe.sel`](https://github.com/tjamescouch/bigbabytalk/blob/main/src/models/bpe.sel)) grows from an early `2.93M` TinyStories babbler into persistent `23.01M` `Lily` and `104.64M` distributed `Big-Lily` (`L = 1024`)?

To rule out cherry-picking, Section 1 runs **one identical five-prompt battery under deterministic greedy decoding (`temperature = 0.0`, zero system prompt)** across all six milestone `.npz` checkpoints on disk. Section 2 pairs that controlled sweep with **verbatim multi-turn live REPL transcripts** captured during interactive testing, showing both the emergent conversational leaps and the exact failure modes that drove our curriculum and turn-syntax upgrades.

---

## 1. Controlled Greedy (`T = 0.0`) Progression Across Six Checkpoints (`Zero System Prompt`)

Every row below feeds the exact same byte-BPE token prefix (`"..." asked James.\n"`) with no persona header:

| Milestone checkpoint | Scale & context | `"What is your name?"` | `"Are you Sam?"` *(identity contrast)* | `"play play play!"` *(repetition stress)* | `"What is a lantern for?"` *(definition frame)* | 4-turn `"blocks + lantern -> What should we build?"` |
| --- | --- | --- | --- | --- | --- | --- |
| **1. `A0_bpe`** *(early short-horizon babbler)* | `2.93M`, `L = 128` | `"I can't know what to be careful,"` | `"I'm sorry, but I can help you have to be careful."` | `"Look, I can do you?"` | `"I'm sorry, but I can do you. You are not a big..."` | `"Yes, I can't be careful,"` |
| **2. `A2_1M4_bpe`** *(1-pass TinyStories, `0.406` nats/c)* | `2.93M`, `L = 128` | `"I don't know,"` | `"Yes, I'm sorry,"` | `"Let's go and see,"` | `"I want to see it,"` | `"Let's make something with it,"` |
| **3. `A2_20M_bpe`** *(1-pass Chinchilla TinyStories, `0.323` nats/c)* | `23.01M`, `L = 128` | `"My name is James,"` *(echoes prompt name!)* | `"Yes, I'm Mike,"` *(self-contradiction)* | `"Yes, let's go!"` | `"It's for you,"` | `"Let's make a house!"` |
| **4. `lily_unified.npz`** *(weight-baked ID + Menagerie games)* | `23.01M`, `L = 128` | **`"My name is Lily."`** | **`"No, I am Lily! Sam is my friend."`** | `"Let's count baskets with Sam and follow secret maps!"` *(game-template fixation)* | `"I am Lily."` *(over-fires ID)* | `"Yes! Sam and I love counting puzzles and secret maps."` |
| **5. `Big-Lily` DiLoCo R1** *(`4.53x` upscale + Metal/CUDA/CPU sync)* | `104.18M`, `L = 512` | **`"My name is Lily."`** | **`"No, I am not Sam! Sam is my friend."`** | **`"Let's go to the park and have fun!"`** | `"A lantern, it is a special kind of weeds,"` *(copula frame emerges)* | **`"We can build a big tower with the lantern,"`** *(binds prior-turn object)* |
| **6. `Big-Lily` DiLoCo R3** *(`L = 1024` + Round 1 of 6-subject schoolhouse)* | `104.64M`, `L = 1024` | **`"My name is Lily."`** | **`"No, I am Lily! Sam is my friend!"`** | **`"Yes, that sounds fun!"`** | `"A lantern is a thing that flies to the top shelf in the kitchen."` *(definitional `"is a..."` + room memory mid-wiring)* | **`"Let's build a fort!"`** |

### Five Qualitative Regime Shifts Visible Above

1. **Syntax before semantics (`Stage 1 -> Stage 2`):** Full 1-pass pretraining at `2.93M` replaces broken clause splices (`"I can't know what to be careful"`) with grammatical short replies (`"I don't know"`, `"Let's make something with it"`), while lacking any stable referent or self.
2. **Fluency without a self (`Stage 3`, raw `23.01M` TinyStories):** Raw next-token prediction over third-person stories produces fluent grammar while *echoing* the questioner's name (`"My name is James"`) or contradicting itself inside four words (`"Yes, I'm Mike"` when asked `"Are you Sam?"`).
3. **Weight-baked selfhood vs. narrow curriculum fixation (`Stage 4`, `23.01M` Unified `Lily`):** Unifying conversational SFT and bidirectional Menagerie RL into one `.npz` locks in persistent first-person identity (`"My name is Lily."`, `"No, I am Lily! Sam is my friend."`), while over-relying on game catchphrases (`"counting puzzles and secret maps"`) when asked open-domain questions (`"What is a lantern for?"` $\rightarrow$ `"I am Lily."`).
4. **De-fixation and multi-turn object binding via `4.53x` upscaling + Tri-Backend DiLoCo (`Stage 5`, `104.18M` $L = 512$):** Combining `92%` disjoint TinyStories shards across Mac Metal and Colab CUDA with `8%` norm-bounded procedural CPU specialization breaks the game-catchphrase loop completely while preserving `100%` self-identity and carrying objects across turns (`"We can build a big tower with the lantern"`).
5. **Emergence of definitional syntax (`Stage 6`, `104.64M` $L = 1024$):** After just the initial sync on the six-subject schoolhouse, `"What is a lantern for?"` shifts into an explicit `"A lantern is a..."` definitional clause while factual object bindings continue annealing across `L = 1024` rounds.

---

## 2. Verbatim Multi-Turn Interactive REPL Transcripts (`T = 0.45`)

### Milestone A — Breaking Repetition Loops Without Losing Child Persona (`104.18M` $L = 512$, Tri-Backend DiLoCo Round 1)

```text
You (to Big-Lily [Mac-High 104M]) > Hello
Big-Lily [Mac-High] > Hi! I'm Lily. Do you want to play?

You (to Big-Lily [Mac-High 104M]) > Yes!
Big-Lily [Mac-High] > OK, let's go!

You (to Big-Lily [Mac-High 104M]) > play play play!
Big-Lily [Mac-High] > Let's make a big tower with blocks and sticks.

You (to Big-Lily [Mac-High 104M]) > ok tower!
Big-Lily [Mac-High] > No way! That is not fair! You have to share and be nice.
```

### Milestone B — Diagnosing Post-Quote Storybook Speaker Drift at $L = 1024$ $\rightarrow$ Dramatic Play Format (`James: / Me:`)

```text
You (to Big-Lily [Mac-High 104.6M L=1024]) > Hello?
Big-Lily [Mac-High L=1024] > Hello! I am Lily.

You (to Big-Lily [Mac-High 104.6M L=1024]) > Hello Lily!
Big-Lily [Mac-High L=1024] > Hi, I'm Tom and this is my friend.

You (to Big-Lily [Mac-High 104.6M L=1024]) > any time!
Big-Lily [Mac-High L=1024] > Goodbye, Lily and Tom! See you soon!
```

Because post-quote prose (`"..." said Lily.`) places speaker attribution *after* the utterance, a bare opening `"` on Turn 2 allowed TinyStories' `"Lily and Tom"` ensemble prior to introduce third-party speakers once Turn 1 had already introduced Lily. Moving speaker attribution *before* the utterance (`James: ...\nMe:` in [`scripts/chat_big_kid.py`](../../scripts/chat_big_kid.py) and `bigbabytalk/procedural_subjects.py`) locks every turn structurally to first-person `Me:` while keeping `"Lily"` out of the prompt.
