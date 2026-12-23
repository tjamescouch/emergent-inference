"""Unified prompt templates and action-token span masking for game and solo evaluation.

The solo scratchpad and solo direct prompts intentionally reuse the exact game agent header
(`Role: Agent A / Premises: / Question: / Notes: / Answer:`) so game-trained arms see a familiar
layout during solo transfer testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Sequence, Tuple

Role = Literal["A", "B"]
BLANK_MSG = "[blank]"


def role_label(role: Role) -> str:
    return f"Agent {role}"


def sanitize_single_line_message(raw_text: str) -> str:
    """Strip newlines and Collapse whitespace so each game message occupies one transcript line."""
    first_line = raw_text.split("\n", 1)[0]
    cleaned = " ".join(first_line.strip().split())
    return cleaned if cleaned else "."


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
    """Prompt presented to `role` right before emitting its next message."""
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
    """Prompt presented to `role` after all 4 messages, right before constrained ` yes`/` no`."""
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
    # Trim any premature `\nAnswer:` suffix if the model emitted it inside the scratchpad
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


@dataclass(frozen=True)
class TokenizedAgentTrajectory:
    """Token IDs and exact action masks for one acting agent's completed episode."""

    input_ids: List[int]
    # True at index `t` iff `input_ids[t]` was an emitted message token by the acting agent
    # (predicted by logits at position `t - 1`). Partner message tokens and headers are False.
    emitted_msg_token_mask: List[bool]
    # True at index `t` iff `input_ids[t]` belongs to the acting agent's `Premises:` text
    # (used for apples-to-apples frozen-model premise perplexity vs message perplexity).
    premise_token_mask: List[bool]
    # Index in `logits` (i.e., `len(input_ids) - 1`, corresponding to final `Answer:`) that
    # predicts the constrained answer token ` yes` or ` no`.
    answer_logit_index: int


def build_tokenized_agent_trajectory(
    tokenizer: object,
    acting_role: Role,
    premises_text: str,
    query_text: str,
    turn_messages: Sequence[Tuple[Role, List[int], str]],
) -> TokenizedAgentTrajectory:
    """Construct exact token sequence and boolean action masks without BPE boundary drift.

    `turn_messages` is a sequence of `(sender_role, exact_generated_token_ids, clean_text)` for the
    4 turns. For turns where `sender_role == acting_role`, we splice the exact generated token IDs
    so the policy log-probabilities match sampling token-for-token; for partner turns, we tokenize
    the observed text string and mark all its tokens `emitted_msg_token_mask = False`.
    """
    encode = lambda s: list(tokenizer.encode(s, add_special_tokens=False))  # type: ignore[attr-defined]

    prefix_role = f"Role: {role_label(acting_role)}\nPremises:"
    prem_piece = f" {premises_text}"
    mid_piece = f"\nQuestion: {query_text}\nNotes:"

    ids: List[int] = []
    msg_mask: List[bool] = []
    prem_mask: List[bool] = []

    p0 = encode(prefix_role)
    ids.extend(p0)
    msg_mask.extend([False] * len(p0))
    prem_mask.extend([False] * len(p0))

    p_prem = encode(prem_piece)
    ids.extend(p_prem)
    msg_mask.extend([False] * len(p_prem))
    prem_mask.extend([True] * len(p_prem))

    p_mid = encode(mid_piece)
    ids.extend(p_mid)
    msg_mask.extend([False] * len(p_mid))
    prem_mask.extend([False] * len(p_mid))

    for sender, gen_ids, msg_text in turn_messages:
        tag_ids = encode(f"\n{role_label(sender)}:")
        ids.extend(tag_ids)
        msg_mask.extend([False] * len(tag_ids))
        prem_mask.extend([False] * len(tag_ids))

        if sender == acting_role and gen_ids:
            ids.extend(gen_ids)
            msg_mask.extend([True] * len(gen_ids))
            prem_mask.extend([False] * len(gen_ids))
        else:
            obs_ids = encode(f" {msg_text}")
            ids.extend(obs_ids)
            msg_mask.extend([False] * len(obs_ids))
            prem_mask.extend([False] * len(obs_ids))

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
