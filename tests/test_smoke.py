"""Lightweight Phase 0 smoke tests verifying protocol invariants and CLI wiring."""

from emergent_inference.cli import cmd_check_env
from emergent_inference.config import DEFAULT_CONFIG


def test_token_budget_ratio_invariant() -> None:
    cfg = DEFAULT_CONFIG
    assert cfg.total_messages == 2 * cfg.rounds
    assert cfg.agent_token_budget == cfg.rounds * cfg.message_token_cap
    assert cfg.agent_token_budget / cfg.min_agent_premise_tokens <= 0.30 + 1e-9
    assert cfg.scratchpad_token_cap == cfg.total_messages * cfg.message_token_cap


def test_six_arms_configured() -> None:
    assert DEFAULT_CONFIG.arms == ("P", "N", "S", "S-trace", "G-KL", "G-free")
    assert DEFAULT_CONFIG.train_depths == (1, 2, 3)
    assert DEFAULT_CONFIG.deeper_eval_depths == (4, 5)


def test_check_env_runs_without_heavy_imports() -> None:
    assert cmd_check_env(strict=False) == 0
