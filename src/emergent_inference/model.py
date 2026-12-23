"""Causal LM policy wrapper, view-conditioned value baseline, and constrained generation."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve PyTorch execution device (`cpu`, `mps`, `cuda`, or `auto`)."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def release_accelerator_memory() -> None:
    """Explicitly free unreachable tensors and clear MPS/CUDA allocator caches."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


@dataclass(frozen=True)
class AnswerTokenIds:
    """Single-token IDs for constrained ` yes` and ` no` emissions."""

    yes_id: int
    no_id: int
    newline_ids: Tuple[int, ...]
    eos_id: int


_ANSWER_IDS_CACHE: dict[tuple[int, int, int], AnswerTokenIds] = {}


def resolve_answer_token_ids(tokenizer: PreTrainedTokenizerBase) -> AnswerTokenIds:
    yes_ids = tokenizer.encode(" yes", add_special_tokens=False)
    no_ids = tokenizer.encode(" no", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError(
            f"Expected single-token encodings for ' yes' and ' no', got {yes_ids} and {no_ids}."
        )

    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    cache_key = (len(tokenizer), yes_ids[0], no_ids[0])
    if cache_key in _ANSWER_IDS_CACHE:
        return _ANSWER_IDS_CACHE[cache_key]

    # Identify all single tokens containing a newline so message generation stops cleanly at EOL.
    nl_ids: List[int] = []
    for tok_id in range(len(tokenizer)):
        decoded = tokenizer.decode([tok_id])
        if "\n" in decoded:
            nl_ids.append(tok_id)

    ans = AnswerTokenIds(
        yes_id=yes_ids[0],
        no_id=no_ids[0],
        newline_ids=tuple(nl_ids),
        eos_id=eos_id,
    )
    _ANSWER_IDS_CACHE[cache_key] = ans
    return ans


class CausalValueBaseline(nn.Module):
    """Lightweight MLP baseline predicting expected return from causal hidden state `h_{t-1}`."""

    def __init__(self, hidden_size: int, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        mid = max(16, hidden_size // 2)
        self.fc1 = nn.Linear(hidden_size, mid)
        self.fc2 = nn.Linear(mid, 1)

        with torch.no_grad():
            self.fc1.weight.normal_(0.0, 0.02, generator=gen)
            self.fc1.bias.zero_()
            self.fc2.weight.zero_()
            self.fc2.bias.fill_(0.5)  # initialize baseline at 50% chance win rate

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(hidden_states))).squeeze(-1)


class PolicyWithBaseline(nn.Module):
    """Causal LM policy paired with a detached causal value-baseline head."""

    def __init__(
        self,
        lm: PreTrainedModel,
        answer_ids: AnswerTokenIds,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.lm = lm
        self.answer_ids = answer_ids
        hidden_size = getattr(lm.config, "hidden_size", getattr(lm.config, "n_embd", None))
        if hidden_size is None:
            raise ValueError("Could not determine hidden_size from LM config.")
        self.value_head = CausalValueBaseline(int(hidden_size), seed=seed)

    def forward_logits_and_values(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one causal pass returning `(logits [B, T, V], values [B, T])`.

        `values[:, pos]` is computed from `hidden_states[:, pos].detach()`, which depends ONLY on
        `input_ids[:, :pos + 1]`—making it a strictly unbiased baseline for the action sampled from
        `logits[:, pos, :]` (token at `pos + 1`).
        """
        outputs = self.lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        last_hidden = outputs.hidden_states[-1]
        values = self.value_head(last_hidden.detach())
        return outputs.logits, values


def load_tokenizer(model_id_or_path: str) -> PreTrainedTokenizerBase:
    repo_tok_cache = Path(__file__).resolve().parents[2] / ".hf_cache" / "gpt2_tokenizer"
    source = (
        str(repo_tok_cache)
        if model_id_or_path == "openai-community/gpt2" and repo_tok_cache.exists()
        else model_id_or_path
    )
    tok = AutoTokenizer.from_pretrained(source)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_pretrained_lm(model_id_or_path: str, device: torch.device) -> PreTrainedModel:
    model = AutoModelForCausalLM.from_pretrained(model_id_or_path)
    model.to(device)
    return model


@torch.no_grad()
def generate_message_batch(
    lm: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    answer_ids: AnswerTokenIds,
    max_new_tokens: int = 12,
    do_sample: bool = True,
    temperature: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> List[Tuple[List[int], str]]:
    """Autoregressively generate up to `max_new_tokens` single-line message tokens per prompt.

    Suppresses newline/EOS on step 0 so messages contain at least 1 token, then stops each sample
    as soon as a newline-bearing token or EOS is sampled (excluding the newline token itself so the
    transcript retains exact single-line formatting).
    """
    device = next(lm.parameters()).device
    was_training = lm.training
    lm.eval()

    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    batch_size = len(encoded)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else answer_ids.eos_id

    # Left-pad prompts so the last column `-1` aligns across the batch for KV-cached decoding.
    max_prompt_len = max(len(x) for x in encoded)
    input_ids = torch.full((batch_size, max_prompt_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, max_prompt_len), dtype=torch.long, device=device)
    for i, seq in enumerate(encoded):
        start = max_prompt_len - len(seq)
        input_ids[i, start:] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, start:] = 1

    nl_tensor = torch.tensor(answer_ids.newline_ids, dtype=torch.long, device=device)
    nl_set = set(answer_ids.newline_ids) | {answer_ids.eos_id}

    generated_tokens: List[List[int]] = [[] for _ in range(batch_size)]
    finished = [False] * batch_size
    past_key_values = None
    cur_input = input_ids
    cur_mask = attention_mask

    # Position IDs accounting for left padding
    position_ids = (cur_mask.cumsum(dim=-1) - 1).clamp(min=0)

    for step in range(max_new_tokens):
        if all(finished):
            break
        out = lm(
            input_ids=cur_input,
            attention_mask=cur_mask,
            position_ids=position_ids if past_key_values is None else position_ids[:, -1:],
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = out.past_key_values
        next_logits = out.logits[:, -1, :].clone()

        if step == 0:
            if nl_tensor.numel() > 0:
                next_logits.index_fill_(1, nl_tensor, -1e9)
            next_logits[:, answer_ids.eos_id] = -1e9

        if do_sample:
            probs = F.softmax(next_logits / max(temperature, 1e-5), dim=-1)
            if generator is not None and device.type == "cpu":
                next_tok = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
            else:
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            next_tok = next_logits.argmax(dim=-1)

        next_list = next_tok.tolist()
        for i, tid in enumerate(next_list):
            if finished[i]:
                continue
            if tid in nl_set:
                finished[i] = True
            else:
                generated_tokens[i].append(int(tid))

        cur_input = next_tok.unsqueeze(-1)
        cur_mask = torch.cat(
            [cur_mask, torch.ones((batch_size, 1), dtype=torch.long, device=device)], dim=-1
        )
        next_pos = position_ids[:, -1:] + 1
        position_ids = torch.cat([position_ids, next_pos], dim=-1)

    if was_training:
        lm.train()

    results: List[Tuple[List[int], str]] = []
    for tids in generated_tokens:
        raw = tokenizer.decode(tids)
        clean = " ".join(raw.replace("\n", " ").strip().split())
        if not clean:
            clean = "."
            tids = tokenizer.encode(" .", add_special_tokens=False)
        results.append((tids, clean))
    return results


@torch.no_grad()
def generate_scratchpad_batch(
    lm: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    answer_ids: AnswerTokenIds,
    max_new_tokens: int = 48,
    do_sample: bool = False,
    temperature: float = 1.0,
) -> List[str]:
    """Generate up to `max_new_tokens` (48) of free-text solo scratchpad notes."""
    device = next(lm.parameters()).device
    was_training = lm.training
    lm.eval()

    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    batch_size = len(encoded)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else answer_ids.eos_id
    max_prompt_len = max(len(x) for x in encoded)

    input_ids = torch.full((batch_size, max_prompt_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, max_prompt_len), dtype=torch.long, device=device)
    for i, seq in enumerate(encoded):
        start = max_prompt_len - len(seq)
        input_ids[i, start:] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, start:] = 1

    generated: List[List[int]] = [[] for _ in range(batch_size)]
    finished = [False] * batch_size
    past_key_values = None
    cur_input = input_ids
    cur_mask = attention_mask
    position_ids = (cur_mask.cumsum(dim=-1) - 1).clamp(min=0)

    for _ in range(max_new_tokens):
        if all(finished):
            break
        out = lm(
            input_ids=cur_input,
            attention_mask=cur_mask,
            position_ids=position_ids if past_key_values is None else position_ids[:, -1:],
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = out.past_key_values
        next_logits = out.logits[:, -1, :]
        if do_sample:
            probs = F.softmax(next_logits / max(temperature, 1e-5), dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            next_tok = next_logits.argmax(dim=-1)

        for i, tid in enumerate(next_tok.tolist()):
            if finished[i]:
                continue
            if tid == answer_ids.eos_id:
                finished[i] = True
                continue
            generated[i].append(int(tid))
            # Stop early if the model just completed `\nAnswer:`
            if len(generated[i]) >= 2 and "\nAnswer:" in tokenizer.decode(generated[i][-4:]):
                finished[i] = True

        cur_input = next_tok.unsqueeze(-1)
        cur_mask = torch.cat(
            [cur_mask, torch.ones((batch_size, 1), dtype=torch.long, device=device)], dim=-1
        )
        position_ids = torch.cat([position_ids, position_ids[:, -1:] + 1], dim=-1)

    if was_training:
        lm.train()

    texts: List[str] = []
    for tids in generated:
        txt = tokenizer.decode(tids)
        if "\nAnswer:" in txt:
            txt = txt.split("\nAnswer:", 1)[0]
        texts.append(txt.strip())
    return texts


@torch.no_grad()
def predict_constrained_yes_no_batch(
    lm: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    answer_prompts: Sequence[str],
    answer_ids: AnswerTokenIds,
    do_sample: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[str], List[int]]:
    """Evaluate constrained `{yes, no}` logits at the final token of each `Answer:` prompt.

    Returns `(label_strings, binary_indices)` where index `0 -> "yes"` and `1 -> "no"`.
    """
    device = next(lm.parameters()).device
    was_training = lm.training
    lm.eval()

    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in answer_prompts]
    batch_size = len(encoded)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else answer_ids.eos_id
    max_len = max(len(x) for x in encoded)

    input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    last_indices: List[int] = []
    for i, seq in enumerate(encoded):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, : len(seq)] = 1
        last_indices.append(len(seq) - 1)

    out = lm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    batch_idx = torch.arange(batch_size, device=device)
    pos_idx = torch.tensor(last_indices, dtype=torch.long, device=device)
    final_logits = out.logits[batch_idx, pos_idx]  # [B, V]
    pair_logits = final_logits[:, [answer_ids.yes_id, answer_ids.no_id]]  # [B, 2]

    if do_sample:
        probs = F.softmax(pair_logits, dim=-1)
        if generator is not None and device.type == "cpu":
            choices = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        else:
            choices = torch.multinomial(probs, num_samples=1).squeeze(-1)
    else:
        choices = pair_logits.argmax(dim=-1)

    if was_training:
        lm.train()

    choice_list = [int(c) for c in choices.tolist()]
    labels = ["yes" if c == 0 else "no" for c in choice_list]
    return labels, choice_list
