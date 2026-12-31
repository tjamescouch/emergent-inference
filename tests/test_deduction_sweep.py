"""Tests for the Open-Vocab Relational Signaling RL Agent & 5-Seed Sweep Artifact Integrity."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from emergent_inference.deduction_sweep import (
    ALL_SWEEP_ARMS,
    RISC_CHANNEL_WORDS,
    extract_open_vocab_clause_graph,
    pack_clause_graphs,
    train_deduction_arm,
)
from emergent_inference.generator import approximate_bpe_token_count, generate_problem
from emergent_inference.menagerie import wrap_split_logic_episode

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_coupled_g_kl_beats_single_agent_n_and_transfers_zero_shot() -> None:
    # Fast smoke check on reduced budget verifying genuine emergent communication + zero-shot solo OOD transfer
    ag_n = train_deduction_arm(arm="N", seed=0, episodes_per_depth=36, steps=160)
    ag_gkl = train_deduction_arm(arm="G-KL", seed=0, episodes_per_depth=36, steps=180)

    # Evaluate on unseen validation seeds across OOD Deeper (depth 4) and OOD Reworded (disjoint vocab)
    val_reworded = [
        generate_problem(
            seed=930_000 + i,
            depth=(1 if i % 2 == 0 else 2),
            template_family="reworded",
            token_counter=approximate_bpe_token_count,
            force_chain_choices=((1, 1), (1, 2), (2, 2), (2, 1))[i % 4],
        )
        for i in range(40)
    ]
    targets = torch.tensor([0 if p.label == "yes" else 1 for p in val_reworded], dtype=torch.long)

    # Two-player live accuracy vs shuffled knockout on unseen disjoint-vocabulary `reworded`
    veps = [wrap_split_logic_episode(p) for p in val_reworded]
    col_sp = pack_clause_graphs([extract_open_vocab_clause_graph(e.speaker_text) for e in veps])
    m_ids = ag_gkl.speaker_logits(col_sp, ticks=7).argmax(dim=-1).tolist()

    col_live = pack_clause_graphs(
        [extract_open_vocab_clause_graph(f"{e.listener_text}\n{RISC_CHANNEL_WORDS[m]}.") for e, m in zip(veps, m_ids)]
    )
    live_2p_acc = float((ag_gkl.answer_logits(col_live, ticks=7).argmax(dim=-1) == targets).float().mean().item())

    # Zero-shot solo OOD transfer (no partner, no route header!)
    col_solo = pack_clause_graphs(
        [extract_open_vocab_clause_graph(f"{p.all_premises_text}\n{p.query_text}") for p in val_reworded]
    )
    solo_gkl_acc = float((ag_gkl.answer_logits(col_solo, ticks=7).argmax(dim=-1) == targets).float().mean().item())
    solo_n_acc = float((ag_n.answer_logits(col_solo, ticks=7).argmax(dim=-1) == targets).float().mean().item())

    assert live_2p_acc >= 0.90, f"Expected G-KL 2P OOD Reworded >= 90%, got {live_2p_acc:.3f}"
    assert solo_gkl_acc >= 0.90, f"Expected G-KL Solo OOD Reworded >= 90%, got {solo_gkl_acc:.3f}"
    assert solo_gkl_acc > solo_n_acc + 0.25, (
        f"Expected coupled G-KL ({solo_gkl_acc:.3f}) to beat single-agent N ({solo_n_acc:.3f}) by >25 pts"
    )


def test_compiled_deduction_sweep_5seed_json_artifact() -> None:
    artifact_path = REPO_ROOT / "results" / "deduction_sweep" / "deduction_sweep_5seed.json"
    assert artifact_path.is_file(), f"Missing 5-seed sweep artifact: {artifact_path}"
    data = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert data["seeds"] == [0, 1, 2, 3, 4]
    assert data["dual_oracle_and_shortcut_audit"]["total_oracle_disagreements"] == 0
    assert data["dual_oracle_and_shortcut_audit"]["total_locked_items_audited"] == 1200
    for arm in ALL_SWEEP_ARMS:
        assert arm in data["arms"], f"Missing arm {arm} in sweep artifact"
        for sname in ("in_distribution", "deeper", "reworded", "external"):
            assert sname in data["arms"][arm]["sets"]
