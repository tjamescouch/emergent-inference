"""Tests for Animal 4: Whisper Chess (`emergent_inference/whisper_chess.py`)."""
from __future__ import annotations

from emergent_inference.whisper_chess import (
    CHESS_WHISPER_VOCAB_8,
    generate_whisper_chess_episode,
    verify_whisper_chess_admission_gates,
)


def test_whisper_chess_enforces_sub_5bit_move_index_guard_and_all_four_gates() -> None:
    report = verify_whisper_chess_admission_gates(n_episodes=32)
    assert report["all_four_gates_passed"] is True, report
    assert report["below_move_indexing_threshold"] is True
    assert float(report["whisper_budget_bits"]) == 3.0
    assert float(report["min_legal_move_entropy_bits"]) > 4.2
    assert float(report["A12_blind_hand_top1_acc"]) < 0.45


def test_whisper_chess_board_legality_and_blunder_contrast() -> None:
    ep = generate_whisper_chess_episode(0, depth=2)
    assert len(ep.legal_moves) >= 20
    assert ep.oracle_whisper in CHESS_WHISPER_VOCAB_8
    assert len(ep.same_piece_moves) >= 3
    assert ep.centipawn_loss(ep.best_move) == 0
    worst_same_piece = max(ep.centipawn_loss(m) for m in ep.same_piece_moves)
    assert worst_same_piece >= 250
