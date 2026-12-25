"""Unified prompt templates, canonical message token splicing, and action-token span masking.

Key invariant (Step 4 scoring fix): every generated message keeps ONE canonical `token_ids` tuple
that is spliced verbatim into all subsequent turn prompts, answer prompts, and policy-gradient
scoring trajectories—preventing whitespace/cleaning re-tokenization drift between rollout and loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Sequence, Tuple

Role = Literal["A", "B"]
BLANK_MSG = "[blank]"


def role_label(role: Role) -> str:
    return f"Agent {role}"


@dataclass(frozen=True)
class GeneratedMessage:
    """Single canonical token-ID representation of one emitted game message."""

    sender: Role
    token_ids: Tuple[int, ...]
    raw_text: str
    clean_text: str
    reencode_matches: bool
    sampled_token_logprobs: Tuple[float, ...] = ()


def assert_canonical_reencoding(tokenizer: object, msg: GeneratedMessage) -> None:
    """Assert that re-encoding `msg.raw_text` reproduces `msg.token_ids` exactly."""
    reencoded = tuple(tokenizer.encode(msg.raw_text, add_special_tokens=False))  # type: ignore[attr-defined]
    if reencoded != msg.token_ids:
        raise AssertionError(
            f"Message token round-trip mismatch for {msg.raw_text!r}: "
            f"sampled={msg.token_ids}, reencoded={reencoded}"
        )


def format_game_header(role: Role, premises_text: str, query_text: str) -> str:
    """Header showing only the acting agent's premises and the shared yes/no question."""
    return (
        f"Role: {role_label(role)}\n"
        f"Premises: {premises_text}\n"
        f"Question: {query_text}"
    )


def format_game_message_prompt(
    role: Role,
    premises_text: str,
    query_text: str,
    prior_messages: Sequence[Tuple[Role, str]],
) -> str:
    """Human-readable prompt string right before `role` emits its next message."""
    lines = [format_game_header(role, premises_text, query_text), "Notes:"]
    for sender, msg in prior_messages:
        lines.append(f"{role_label(sender)}: {msg}")
    lines.append(f"{role_label(role)}:")
    return "\n".join(lines)


def format_game_answer_prompt(
    role: Role,
    premises_text: str,
    query_text: str,
    messages: Sequence[Tuple[Role, str]],
) -> str:
    """Human-readable prompt string right before constrained ` yes`/` no`."""
    lines = [format_game_header(role, premises_text, query_text), "Notes:"]
    for sender, msg in messages:
        lines.append(f"{role_label(sender)}: {msg}")
    lines.append("Answer:")
    return "\n".join(lines)


def format_blanked_game_answer_prompt(
    role: Role,
    premises_text: str,
    query_text: str,
    rounds: int = 2,
) -> str:
    """Prompt for Arm N (no communication: all 4 message lines blanked)."""
    blank_turns: List[Tuple[Role, str]] = []
    for _ in range(rounds):
        blank_turns.append(("A", BLANK_MSG))
        blank_turns.append(("B", BLANK_MSG))
    return format_game_answer_prompt(role, premises_text, query_text, blank_turns)


def format_solo_scratchpad_prompt(all_premises_text: str, query_text: str) -> str:
    """Primary solo evaluation prompt (all premises in view, reuses game layout up to `Agent A:`)."""
    return (
        f"{format_game_header('A', all_premises_text, query_text)}\n"
        "Notes:\n"
        "Agent A:"
    )


def format_solo_scratchpad_with_notes_for_answer(
    all_premises_text: str,
    query_text: str,
    scratchpad_text: str,
) -> str:
    """Assemble the final `Answer:` prompt after up to 48 tokens of solo scratchpad generation."""
    trimmed = scratchpad_text
    marker = "\nAnswer:"
    if marker in trimmed:
        trimmed = trimmed.split(marker, 1)[0]
    trimmed = trimmed.strip()
    sep = f" {trimmed}" if trimmed else ""
    return (
        f"{format_game_header('A', all_premises_text, query_text)}\n"
        f"Notes:\n"
        f"Agent A:{sep}\n"
        "Answer:"
    )


def format_solo_direct_prompt(all_premises_text: str, query_text: str) -> str:
    """Secondary solo evaluation prompt (immediate constrained ` yes`/` no`, no scratchpad)."""
    return (
        f"{format_game_header('A', all_premises_text, query_text)}\n"
        "Answer:"
    )


def _encode_header_chunks(
    tokenizer: object,
    acting_role: Role,
    premises_text: str,
    query_text: str,
) -> Tuple[List[int], List[int], List[int]]:
    """Shared header tokenizer used identically by turn rollout prompts and trajectory scoring."""
    encode = lambda s: list(tokenizer.encode(s, add_special_tokens=False))  # type: ignore[attr-defined]
    p0 = encode(f"Role: {role_label(acting_role)}\nPremises:")
    p_prem = encode(f" {premises_text}")
    p_mid = encode(f"\nQuestion: {query_text}\nNotes:")
    return p0, p_prem, p_mid


def build_game_turn_prompt_ids(
    tokenizer: object,
    acting_role: Role,
    premises_text: str,
    query_text: str,
    prior_messages: Sequence[GeneratedMessage],
) -> List[int]:
    """Build exact prompt token IDs for `acting_role`'s next message by splicing canonical IDs."""
    encode = lambda s: list(tokenizer.encode(s, add_special_tokens=False))  # type: ignore[attr-defined]
    p0, p_prem, p_mid = _encode_header_chunks(tokenizer, acting_role, premises_text, query_text)
    ids: List[int] = p0 + p_prem + p_mid
    for msg in prior_messages:
        ids.extend(encode(f"\n{role_label(msg.sender)}:"))
        ids.extend(msg.token_ids)
    ids.extend(encode(f"\n{role_label(acting_role)}:"))
    return ids


def build_game_answer_prompt_ids(
    tokenizer: object,
    acting_role: Role,
    premises_text: str,
    query_text: str,
    turn_messages: Sequence[GeneratedMessage],
) -> List[int]:
    """Build exact prompt token IDs ending at `\nAnswer:` by splicing canonical message IDs."""
    encode = lambda s: list(tokenizer.encode(s, add_special_tokens=False))  # type: ignore[attr-defined]
    p0, p_prem, p_mid = _encode_header_chunks(tokenizer, acting_role, premises_text, query_text)
    ids: List[int] = p0 + p_prem + p_mid
    for msg in turn_messages:
        ids.extend(encode(f"\n{role_label(msg.sender)}:"))
        ids.extend(msg.token_ids)
    ids.extend(encode("\nAnswer:"))
    return ids


@dataclass(frozen=True)
class TokenizedAgentTrajectory:
    """Token IDs and exact action masks for one acting agent's completed episode."""

    input_ids: List[int]
    emitted_msg_token_mask: List[bool]
    premise_token_mask: List[bool]
    answer_logit_index: int


def build_tokenized_agent_trajectory(
    tokenizer: object,
    acting_role: Role,
    premises_text: str,
    query_text: str,
    turn_messages: Sequence[GeneratedMessage],
) -> TokenizedAgentTrajectory:
    """Construct exact token sequence and boolean action masks by splicing `msg.token_ids` for ALL turns."""
    encode = lambda s: list(tokenizer.encode(s, add_special_tokens=False))  # type: ignore[attr-defined]
    p0, p_prem, p_mid = _encode_header_chunks(tokenizer, acting_role, premises_text, query_text)

    ids: List[int] = []
    msg_mask: List[bool] = []
    prem_mask: List[bool] = []

    ids.extend(p0)
    msg_mask.extend([False] * len(p0))
    prem_mask.extend([False] * len(p0))

    ids.extend(p_prem)
    msg_mask.extend([False] * len(p_prem))
    prem_mask.extend([True] * len(p_prem))

    ids.extend(p_mid)
    msg_mask.extend([False] * len(p_mid))
    prem_mask.extend([False] * len(p_mid))

    for msg in turn_messages:
        tag_ids = encode(f"\n{role_label(msg.sender)}:")
        ids.extend(tag_ids)
        msg_mask.extend([False] * len(tag_ids))
        prem_mask.extend([False] * len(tag_ids))

        tids = list(msg.token_ids)
        is_own_action = msg.sender == acting_role
        ids.extend(tids)
        msg_mask.extend([is_own_action] * len(tids))
        prem_mask.extend([False] * len(tids))

    ans_ids = encode("\nAnswer:")
    ids.extend(ans_ids)
    msg_mask.extend([False] * len(ans_ids))
    prem_mask.extend([False] * len(ans_ids))

    return TokenizedAgentTrajectory(
        input_ids=ids,
        emitted_msg_token_mask=msg_mask,
        premise_token_mask=prem_mask,
        answer_logit_index=len(ids) - 1,
    )
