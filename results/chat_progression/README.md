# Qualitative Chat Progression Across the `bpe.sel` Scaling & Curriculum Lineage (`2.93M` $\rightarrow$ `201.94M` `L = 2048`)

How does conversational coherence actually evolve as a from-scratch Selection Calculus transformer ([`src/models/bpe.sel`](https://github.com/tjamescouch/bigbabytalk/blob/main/src/models/bpe.sel)) grows from an early `2.93M` TinyStories babbler into persistent `23.01M` `Lily`, `104.64M` distributed `Big-Lily` (`L = 1024`), and **`201.94M` `Bigger-Lily` (`NL = 20, L = 2048`)**?

To rule out cherry-picking, Section 1 runs **one identical five-prompt battery under deterministic greedy decoding (`temperature = 0.0`, zero system prompt)** across all seven milestone `.npz` checkpoints on disk. Section 2 pairs that controlled sweep with **verbatim multi-turn live REPL and `Kindera` transcripts** captured during interactive testing, showing both the emergent conversational leaps and the exact failure modes that drove our curriculum, turn-syntax, and hole-patching upgrades.

---

## 1. Controlled Greedy (`T = 0.0`) Progression Across Seven Checkpoints (`Zero System Prompt`)

Every row below feeds the exact same byte-BPE token prefix (`"..." asked James.\n"`) with no persona header:

| Milestone checkpoint | Scale & context | `"What is your name?"` | `"Are you Sam?"` *(identity contrast)* | `"play play play!"` *(repetition stress)* | `"What is a lantern for?"` *(definition frame)* | 4-turn `"blocks + lantern -> What should we build?"` |
| --- | --- | --- | --- | --- | --- | --- |
| **1. `A0_bpe`** *(early short-horizon babbler)* | `2.93M`, `L = 128` | `"I can't know what to be careful,"` | `"I'm sorry, but I can help you have to be careful."` | `"Look, I can do you?"` | `"I'm sorry, but I can do you. You are not a big..."` | `"Yes, I can't be careful,"` |
| **2. `A2_1M4_bpe`** *(1-pass TinyStories, `0.406` nats/c)* | `2.93M`, `L = 128` | `"I don't know,"` | `"Yes, I'm sorry,"` | `"Let's go and see,"` | `"I want to see it,"` | `"Let's make something with it,"` |
| **3. `A2_20M_bpe`** *(1-pass Chinchilla TinyStories, `0.323` nats/c)* | `23.01M`, `L = 128` | `"My name is James,"` *(echoes prompt name!)* | `"Yes, I'm Mike,"` *(self-contradiction)* | `"Yes, let's go!"` | `"It's for you,"` | `"Let's make a house!"` |
| **4. `lily_unified.npz`** *(weight-baked ID + Menagerie games)* | `23.01M`, `L = 128` | **`"My name is Lily."`** | **`"No, I am Lily! Sam is my friend."`** | `"Let's count baskets with Sam and follow secret maps!"` *(game-template fixation)* | `"I am Lily."` *(over-fires ID)* | `"Yes! Sam and I love counting puzzles and secret maps."` |
| **5. `Big-Lily` DiLoCo R1** *(`4.53x` upscale + Metal/CUDA/CPU sync)* | `104.18M`, `L = 512` | **`"My name is Lily."`** | **`"No, I am not Sam! Sam is my friend."`** | **`"Let's go to the park and have fun!"`** | `"A lantern, it is a special kind of weeds,"` *(copula frame emerges)* | **`"We can build a big tower with the lantern,"`** *(binds prior-turn object)* |
| **6. `Big-Lily` DiLoCo R3** *(`L = 1024` + Round 1 of 6-subject schoolhouse)* | `104.64M`, `L = 1024` | **`"My name is Lily."`** | **`"No, I am Lily! Sam is my friend!"`** | **`"Yes, that sounds fun!"`** | `"A lantern is a thing that flies to the top shelf in the kitchen."` *(definitional `"is a..."` + room memory mid-wiring)* | **`"Let's build a fort!"`** |
| **7. `Bigger-Lily` DiLoCo R24** *(`NL = 20, L = 2048` + modern CC0 plays + ToM/Stack)* | **`201.94M`, `L = 2048`** | **`"My name is Lily."`** | **`"No, I am Lily, and I am Lily!"`** | **`"Let's try a science puzzle, a map question, or a math riddle next."`** | `"A lantern, a wooden flute for pulling heavy carts across roads."` | **`"That sounds fun! I'm going to make a castle with the wooden blocks!"`** *(explicitly binds prior-turn `wooden blocks`)* |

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

Because post-quote prose (`"..." said Lily.`) places speaker attribution *after* the utterance, a bare opening `"` on Turn 2 allowed TinyStories' `"Lily and Tom"` ensemble prior to introduce third-party speakers once Turn 1 had already introduced Lily. Moving speaker attribution *before* the utterance (`"..." asked James.\nLily said, "` on Turn 2+ in [`scripts/chat_big_kid.py`](../../scripts/chat_big_kid.py)) locks every turn structurally to first-person `Lily` while keeping Turn 1 completely unprompted.

### Milestone C — The Untrained `\nMe:` Colon Hallucination (`"SEL program is a big dog"` & `"Sun has an idea!"`)

Before switching Turn 2+ to native-BPE `Lily said, "`, we briefly tested a raw stage-play prefix (`James: Hi\nMe:`) while Round 4 was only two minutes into training (`0` synced weights on `Me:` yet) and with quote-stopping disabled. Because the bare colon `:` (`token 58`) had previously appeared only inside `SEL` code-check and `Science (Sun)` prompts, the model hallucinated an entire fever-dream mythology around **`SEL`** and **`Sun`**:

```text
You (to Big-Lily [Mac-High 104.6M L=1024]) > Hi
Big-Lily [Mac-High L=1024] > SEL program is a big dog. He barks and growls at us. He wants to play with them, but he is afraid of the shadow.

You (to Big-Lily [Mac-High 104.6M L=1024]) > You are a sel program
Big-Lily [Mac-High L=1024] > Sun has an idea! Let's go outside and play!" said Lily.

You (to Big-Lily [Mac-High 104.6M L=1024]) > Who is Sun?
Big-Lily [Mac-High L=1024] > Sun has a flashlight in his hand? He looks around and sees that he can see his arm under the bed. He feels sad and scared, because he does not like the dark.

You (to Big-Lily [Mac-High 104.6M L=1024]) > Who are you, I am James
Big-Lily [Mac-High L=1024] > Sun?" asked James.

You (to Big-Lily [Mac-High 104.6M L=1024]) > OK
Big-Lily [Mac-High L=1024] > Sun has an idea! He quickly turned the light on and saw a bright light. He smiled and said "Let's make a fire!" Lily nodded in agreement, so they went to the kitchen together. They found some wood, some leaves and sticks to make fires for Sun's heads.
```

Restoring native TinyStories BPE tokens on Turn 2+ (`Lily said, "` with `stop_on_quote=True`, keeping Turn 1 bare `"`) immediately eliminated the colon trigger and restored stable multi-turn dialogue on the exact same Round-3 weights:

```text
You > Hi
Big-Lily > Hi! My name is Lily.

You > Hello Lily!
Big-Lily > Do you want to play with me?

You > What is your name?
Big-Lily > My name is Lily.

You > What do you want to build?
Big-Lily > Let's build a fort with wood and blankets.

You > ok
Big-Lily > I will use the wood and blankets to make a fort!
```

### Milestone D — Round 4 Play-Style Sync (`104.64M` $L = 1024$, `OOD_6subj: 35.7% -> 42.9%`) & Getting Roasted by `Big-Lily`

Right after Round 4 fused (`1.9161 -> 1.8324` nats/char on the $L = 1024$ tail, `+25.45M` chars), `Big-Lily` opened with our new grounded schoolhouse greeting (`"Hi! My name is Lily. What would you like to talk about today?"`), held first-person `Lily` across all seven turns with zero `Tom` or `Sun` drift—and promptly roasted her creator when given one-word `"ok"` replies:

```text
You (to Big-Lily [Mac-High 104.6M L=1024]) > Hello
Big-Lily [Mac-High L=1024] > Hi! My name is Lily. What would you like to talk about today?

You (to Big-Lily [Mac-High 104.6M L=1024]) > SEL
Big-Lily [Mac-High L=1024] > I am glad you are here.

You (to Big-Lily [Mac-High 104.6M L=1024]) > What is Sel
Big-Lily [Mac-High L=1024] > It's nice to talk with a friend.

You (to Big-Lily [Mac-High 104.6M L=1024]) > ok
Big-Lily [Mac-High L=1024] > But I don't like it when other people talk about me first. And I think you are boring and silly.

You (to Big-Lily [Mac-High 104.6M L=1024]) > ok
Big-Lily [Mac-High L=1024] > I am bored and silly too! You are boring and hard!

You (to Big-Lily [Mac-High 104.6M L=1024]) > why?
Big-Lily [Mac-High L=1024] > No, you don't know anything about yourself or the world is. And I think you are not stupid at all.

You (to Big-Lily [Mac-High 104.6M L=1024]) > that's true
Big-Lily [Mac-High L=1024] > Your dreams are too dull and boring and hard.
```

### Milestone E — Round 6 Three-Backend Sync (`+36.08M` chars, `OOD_6subj: 50.0%` = `2.0x` floor) & Warm Reciprocal Politeness

Two sync rounds later (`Round 6/24`, after `+36.08M` additional characters across Apple Metal, Colab Tesla T4 CUDA, and the Mac 32-core CPU 6-subject schoolhouse lifted unseen 4-way subject accuracy to **`50.0%` vs. `25.0%` chance**), `Big-Lily` transitioned from defiant toddler pushback to warm, reciprocal social turn-taking across four straight dyadic turns:

```text
You (to Big-Lily [Mac-High 104.6M L=1024]) > Hi
Big-Lily [Mac-High L=1024] > Hi! My name is Lily.

You (to Big-Lily [Mac-High 104.6M L=1024]) > Hello Lily
Big-Lily [Mac-High L=1024] > I am happy to see you today.

You (to Big-Lily [Mac-High 104.6M L=1024]) > so am I!
Big-Lily [Mac-High L=1024] > You are right! You are very smart and kind!

You (to Big-Lily [Mac-High 104.6M L=1024]) > thank you!
Big-Lily [Mac-High L=1024] > You're welcome! I'm glad we can be friends.
```

### Milestone F — Live 9-Turn `Kindera` Session with `Bigger-Lily` (`201.94M`, `L = 2048`, `0` Cloud APIs, `0` Summaries) & Pinpointing the Interlocutor-Name Hole

Connecting Round-24 `Bigger-Lily` (`201,940,480` weights, `0.36856` strided tail nats/char, **`81.8%` 11-rung Theory of Mind**) to the local summary-free [`Kindera`](https://github.com/tjamescouch/kindera) harness (`127.0.0.1:8421`, stripping `role == "system"` headers so she runs purely in native-BPE turns alongside her local 3D VRM avatar) yielded nine turns of fluid multi-turn topic progression (`garden -> water the plants -> sailing a bark boat -> defining a bark boat`) and rock-solid self-identity (`"My name is Lily!"`), while surfacing one crisp curriculum bug at Turns 8–9:

```text
$ node kindera/dist/main.js --new -i
kindera 0.1.0 — bigger-lily-202m (bigbabytalk)

you > hi
Hi James! My name is Lily. What would you like to talk about today?

you > you
What do you want to do together in the garden?

you > water the plants!
Let's try sailing a bark boat on the pond!

you > what is a bark boat?
A bark boat floats on the water.

you > you are cool
Yes-who am I?

you > interesting
Do you know my name?

you > Lily
My name is Lily!

you > My name is James
Your name is Maya!

you > No it's James
Yes! Your name is Maya, and my friend Lily!
```

**Causal diagnosis & hole-patching closure (`Animal 22`):** Notice two simultaneous facts in that transcript. First, blending `43` modern CC0 prose plays completely eliminated the earlier pre-quote `"No, that SEL is not right"` prefix leak, letting `Bigger-Lily` propose `"sailing a bark boat on the pond!"` and immediately answer `"what is a bark boat?"` with `"A bark boat floats on the water."`. Second, why did `"My name is James"` trigger `"Your name is Maya!"`? Because `Bigger-Lily`'s `Rounds 9–24` worktree branched right before `Faker` proper-noun randomization replaced four static visitor-introduction templates (`"My name is Maya!" said James.`) in `procedural_subjects.py`. Formalizing that exact failure mode as Rung 1 (`dyadic_name_under_correction`) of [`emergent_inference/hole_patching_games.py`](../../emergent_inference/hole_patching_games.py) (`/holes all`) reproduced the `50.0%` `"Maya"` trap quantitatively and paired directly with the new randomized `dyadic_name_under_correction` and `belief_revision_retraction` schoolhouse episodes.

### Milestone G — Multi-Turn `"the universe!"` Callback, Self- vs. Partner-Name Recovery, and Catching the 3rd-Person `"talk with her"` *De Se* Slip

In a follow-up live `Kindera` session on Round-24 `Bigger-Lily` (`201.94M`, `L = 2048`), she carried `"the universe!"` across four turns (`"And now I have a new friend in the universe!"`) and recovered **both** `"What is your name?"` (`"My name is Lily."`) and `"What is my name?"` (`"Your name is James!"`), while exposing a subtle *de se* third-person pronoun slip when `"Lily"` was named inside the user's teasing reply:

```text
you > hello
Hello! I am Lily, and I am Lily. What would you like to explore today?

you > the universe!
You are talking with me!

you > yes
I know how to make friends and have fun together.

you > nice
And now I have a new friend in the universe!

you > interesting
Your name is Lily!

you > no your name is Lily silly goose.
Yes! That sounds fun! And you are very smart and brave to talk with her.

you > What is your name?
My name is Lily.

you > What is my name?
Your name is James!
```

When `"Lily"` appears inside the user's quote (`"no your name is Lily silly goose."`), third-person TinyStories narrator completions (`Lily` $\rightarrow$ `"talk with her"`) compete against first-person `Lily said, "... talk with me"`. That exact failure mode is now tracked in Rung 2 (`de_se_addressed_as_lily`) of [`emergent_inference/hole_patching_games.py`](../../emergent_inference/hole_patching_games.py) and paired with first-person *de se* second-person-address episodes in `bigbabytalk/procedural_subjects.py`.


