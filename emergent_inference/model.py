"""Causal LM policy wrapper, view-conditioned value baseline, dropout control, and generation."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from emergent_inference.prompts import GeneratedMessage, Role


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


def disable_model_dropout(model: nn.Module) -> None:
    """Set all dropout probabilities to 0.0 so train-mode scoring matches rollout sampling exactly."""
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for attr in (
            "resid_pdrop",
            "embd_pdrop",
            "attn_pdrop",
            "summary_first_dropout",
            "attention_dropout",
            "hidden_dropout_prob",
            "attention_probs_dropout_prob",
        ):
            if hasattr(cfg, attr):
                setattr(cfg, attr, 0.0)

    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0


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
            self.fc2.bias.fill_(0.5)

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
        disable_model_dropout(lm)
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
        outputs = self.lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        last_hidden = outputs.hidden_states[-1]
        values = self.value_head(last_hidden.detach())
        return outputs.logits, values


def _resolve_local_gpt2_snapshot(model_id_or_path: str) -> str:
    if model_id_or_path not in ("openai-community/gpt2", "gpt2"):
        return model_id_or_path
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    for hub_dir in ("models--openai-community--gpt2", "models--gpt2"):
        snap_root = hf_hub / hub_dir / "snapshots"
        if snap_root.is_dir():
            snaps = [p for p in sorted(snap_root.glob("*")) if (p / "config.json").is_file()]
            if snaps:
                return str(snaps[-1])
    return model_id_or_path


def load_tokenizer(model_id_or_path: str) -> PreTrainedTokenizerBase:
    repo_tok_cache = Path(__file__).resolve().parents[1] / ".hf_cache" / "gpt2_tokenizer"
    if model_id_or_path in ("openai-community/gpt2", "gpt2") and repo_tok_cache.exists():
        source = str(repo_tok_cache)
    else:
        source = _resolve_local_gpt2_snapshot(model_id_or_path)
    tok = AutoTokenizer.from_pretrained(source)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_pretrained_lm(model_id_or_path: str, device: torch.device) -> PreTrainedModel:
    source = _resolve_local_gpt2_snapshot(model_id_or_path)
    kwargs = {"attn_implementation": "eager"} if device.type == "mps" else {}
    model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
    disable_model_dropout(model)
    model.to(device)
    return model


@torch.no_grad()
def generate_message_batch(
    lm: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[Union[str, Sequence[int]]],
    answer_ids: AnswerTokenIds,
    sender_role: Role = "A",
    max_new_tokens: int = 12,
    do_sample: bool = True,
    temperature: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> List[GeneratedMessage]:
    """Autoregressively generate up to `max_new_tokens` message tokens per prompt.

    Accepts either raw strings or exact pre-spliced token-ID sequences `Sequence[int]` and returns
    `GeneratedMessage` objects retaining the single canonical `token_ids` sequence alongside
    raw/clean text, round-trip re-encode parity flag, and exact unmodified log-probabilities.
    """
    device = next(lm.parameters()).device
    was_training = lm.training
    lm.eval()

    encoded: List[List[int]] = [
        list(tokenizer.encode(p, add_special_tokens=False)) if isinstance(p, str) else list(p)
        for p in prompts
    ]
    batch_size = len(encoded)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else answer_ids.eos_id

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
    sampled_lps: List[List[float]] = [[] for _ in range(batch_size)]
    finished = [False] * batch_size
    past_key_values = None
    cur_input = input_ids
    cur_mask = attention_mask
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
        raw_logits = out.logits[:, -1, :]
        # Record unmodified full-vocab log_softmax so tests can compare directly with scored forward pass
        unmasked_log_probs = F.log_softmax(raw_logits, dim=-1)

        sampling_logits = raw_logits.clone()
        if step == 0:
            if nl_tensor.numel() > 0:
                sampling_logits.index_fill_(1, nl_tensor, -1e9)
            sampling_logits[:, answer_ids.eos_id] = -1e9

        if do_sample:
            probs = F.softmax(sampling_logits / max(temperature, 1e-5), dim=-1)
            if generator is not None and device.type == "cpu":
                next_tok = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
            else:
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            next_tok = sampling_logits.argmax(dim=-1)

        chosen_unmasked_lp = unmasked_log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1).tolist()
        next_list = next_tok.tolist()
        for i, (tid, lp_val) in enumerate(zip(next_list, chosen_unmasked_lp)):
            if finished[i]:
                continue
            if tid in nl_set:
                finished[i] = True
            else:
                generated_tokens[i].append(int(tid))
                sampled_lps[i].append(float(lp_val))

        cur_input = next_tok.unsqueeze(-1)
        cur_mask = torch.cat(
            [cur_mask, torch.ones((batch_size, 1), dtype=torch.long, device=device)], dim=-1
        )
        position_ids = torch.cat([position_ids, position_ids[:, -1:] + 1], dim=-1)

    if was_training:
        lm.train()

    results: List[GeneratedMessage] = []
    for tids, lps in zip(generated_tokens, sampled_lps):
        raw_txt = tokenizer.decode(tids)
        clean_txt = " ".join(raw_txt.replace("\n", " ").strip().split())
        reencoded = list(tokenizer.encode(raw_txt, add_special_tokens=False))
        results.append(
            GeneratedMessage(
                sender=sender_role,
                token_ids=tuple(tids),
                raw_text=raw_txt,
                clean_text=clean_txt,
                reencode_matches=(reencoded == tids),
                sampled_token_logprobs=tuple(lps),
            )
        )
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
    answer_prompts: Sequence[Union[str, Sequence[int]]],
    answer_ids: AnswerTokenIds,
    do_sample: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[str], List[int]]:
    """Evaluate constrained `{yes, no}` logits at the final token of each `Answer:` prompt."""
    device = next(lm.parameters()).device
    was_training = lm.training
    lm.eval()

    encoded: List[List[int]] = [
        list(tokenizer.encode(p, add_special_tokens=False)) if isinstance(p, str) else list(p)
        for p in answer_prompts
    ]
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
    final_logits = out.logits[batch_idx, pos_idx]
    pair_logits = final_logits[:, [answer_ids.yes_id, answer_ids.no_id]]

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
