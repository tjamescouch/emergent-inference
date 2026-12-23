"""Frozen protocol constants and pre-lock defaults from the experimental plan."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ProtocolConfig:
    """Core parameters of the cooperative split-premise game and solo evaluation."""

    # Base model & external benchmark (subject to Phase 0 gate approval)
    base_model_id: str = "openai-community/gpt2"
    external_dataset_id: str = "tasksource/proofwriter"
    external_subset: str = "CWA-AttNoneg"

    # Game protocol
    rounds: int = 2
    total_messages: int = 4
    message_token_cap: int = 12
    agent_token_budget: int = 24
    min_agent_premise_tokens: int = 80  # keeps 24-token budget <= 30% of premises

    # Solo evaluation protocol
    scratchpad_token_cap: int = 48
    answer_tokens: Tuple[str, str] = ("yes", "no")

    # Curriculum & evaluation depths
    train_depths: Tuple[int, ...] = (1, 2, 3)
    deeper_eval_depths: Tuple[int, ...] = (4, 5)

    # Experiment arms and seeds
    arms: Tuple[str, ...] = ("P", "N", "S", "S-trace", "G-KL", "G-free")
    num_seeds: int = 5

    # Pre-lock default success criteria
    min_deeper_gain_points: float = 5.0
    max_perplexity_ratio: float = 1.5
    min_entailed_message_share: float = 0.80
    max_bow_artefact_deviation: float = 0.02


DEFAULT_CONFIG = ProtocolConfig()
