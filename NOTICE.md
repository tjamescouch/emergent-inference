# Third-Party Licenses and Attributions

Repository source code and synthetic problem generator in `emergent-inference` are licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 James Couch`).

This repository also interacts with or incorporates adapted evaluation items from the third-party open-source assets below.

---

## 1. ProofWriter Dataset (`data/eval/external.jsonl`) — CC BY 4.0

The file `data/eval/external.jsonl` contains 300 evaluation items adapted from the **ProofWriter** dataset:

- **Title:** *ProofWriter: Generating Implications, Proofs, and Abductive Statements over Natural Language*
- **Authors:** Oyvind Tafjord, Bhavana Dalvi, and Peter Clark (Allen Institute for AI / AI2, *Findings of ACL-IJCNLP 2021*)
- **Source:** [https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip](https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip) (mirrored via [https://huggingface.co/datasets/tasksource/proofwriter](https://huggingface.co/datasets/tasksource/proofwriter)) and [https://arxiv.org/abs/2012.13048](https://arxiv.org/abs/2012.13048)
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/)
- **Statement of Modifications (per CC BY 4.0 §3(a)(1)(B)):**
  1. Filtered the `AttNoneg` test split to positive-only Horn theories and queries containing no negation (`not`).
  2. Sampled 150 theories across proof depths 1–5 and paired one provable query (`True` $\rightarrow$ `yes`) with one unprovable query (`Unknown` under OWA $\rightarrow$ `no` under the Closed-World Assumption) from each theory (300 items total).
  3. Reformatted declarative `question` statements (e.g., `"Gary is quiet."`) into English `yes`/`no` questions (e.g., `"Is Gary quiet?"`), retaining the original statement in the `original_question` field.

---

## 2. OpenAI GPT-2 Base Model (`openai-community/gpt2`) — Modified MIT License

Experiments in Phases 2–4 download and fine-tune the 124M-parameter **GPT-2** pretrained model weights and tokenizer (`openai/gpt-2`, hosted at [https://huggingface.co/openai-community/gpt2](https://huggingface.co/openai-community/gpt2)). All model-generated messages, scratchpad traces, and sample dialogues reported in this repository and in `docs/RESULTS.md` are produced by **GPT-2 (124M)** or fine-tuned checkpoints derived from GPT-2.

```text
Modified MIT License

Software Copyright (c) 2019 OpenAI

We don't claim ownership of the content you create with GPT-2, so it is
yours to do with as you please. We only ask that you use GPT-2 responsibly
and clearly indicate your content was created using GPT-2.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

The above copyright notice and this permission notice need not be included
with content created by the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
