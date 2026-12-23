"""CPU-only (<150 MB RAM, 2 threads) unit and integration tests for Phases 2-4 pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest
import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel

from emergent_inference.eval_sets import TRAIN_SEED_CEILING, sha256_file
from emergent_inference.evaluation import (
    _seeded_derangement,
    mean_and_ci95,
    verify_phase3_lock,
    write_phase3_lock,
)
from emergent_inference.generator import generate_problem
from emergent_inference.model import (
    PolicyWithBaseline,
    disable_model_dropout,
    generate_message_batch,
    load_tokenizer,
    resolve_answer_token_ids,
)
from emergent_inference.phases import run_phase2, run_phase3, run_phase4
from emergent_inference.prompts import (
    assert_canonical_reencoding,
    build_tokenized_agent_trajectory,
    format_game_message_prompt,
    format_solo_direct_prompt,
    format_solo_scratchpad_prompt,
)
from emergent_inference.training import (
    _step_game_rl,
    build_curriculum_problem_stream,
)

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_TOK_DIR = REPO_ROOT / ".hf_cache" / "gpt2_tokenizer"


@pytest.fixture(scope="module")
def gpt2_tokenizer():
    if not LOCAL_TOK_DIR.exists():
        pytest.skip("Local GPT-2 tokenizer cache missing")
    return load_tokenizer(str(LOCAL_TOK_DIR))


@pytest.fixture()
def tiny_cpu_lm(gpt2_tokenizer):
    torch.manual_seed(7)
    cfg = GPT2Config(
        vocab_size=len(gpt2_tokenizer),
        n_positions=512,
        n_ctx=512,
        n_embd=32,
        n_layer=2,
        n_head=2,
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        bos_token_id=gpt2_tokenizer.bos_token_id,
        eos_token_id=gpt2_tokenizer.eos_token_id,
    )
    model = GPT2LMHeadModel(cfg)
    model.to(torch.device("cpu"))
    return model


def test_solo_and_game_prompt_layout_alignment() -> None:
    game_p = format_game_message_prompt("A", "Ann is tall.", "Is Ann brave?", prior_messages=())
    solo_sp = format_solo_scratchpad_prompt("Ann is tall.", "Is Ann brave?")
    solo_dir = format_solo_direct_prompt("Ann is tall.", "Is Ann brave?")

    assert game_p == solo_sp
    assert solo_dir.startswith("Role: Agent A\nPremises: Ann is tall.\nQuestion: Is Ann brave?\n")
    assert solo_dir.endswith("Answer:")


def test_action_mask_excludes_partner_messages_and_canonical_reencoding(
    gpt2_tokenizer, tiny_cpu_lm
) -> None:
    ans_ids = resolve_answer_token_ids(gpt2_tokenizer)
    prompts = [
        format_game_message_prompt("A", "Ann is tall. Ben is calm.", "Is Ann brave?", ()),
        format_game_message_prompt("B", "If someone is tall and kind, they are brave.", "Is Ann brave?", ()),
    ]
    msg_a = generate_message_batch(
        tiny_cpu_lm, gpt2_tokenizer, [prompts[0]], ans_ids, sender_role="A", max_new_tokens=12
    )[0]
    msg_b = generate_message_batch(
        tiny_cpu_lm, gpt2_tokenizer, [prompts[1]], ans_ids, sender_role="B", max_new_tokens=12
    )[0]

    for m in (msg_a, msg_b):
        assert 1 <= len(m.token_ids) <= 12
        assert "\n" not in m.clean_text
        if m.reencode_matches:
            assert_canonical_reencoding(gpt2_tokenizer, m)

    turns = [msg_a, msg_b, msg_a, msg_b]
    traj_a = build_tokenized_agent_trajectory(
        gpt2_tokenizer, "A", "Ann is tall.", "Is Ann brave?", turns
    )
    traj_b = build_tokenized_agent_trajectory(
        gpt2_tokenizer, "B", "Ben is calm.", "Is Ann brave?", turns
    )

    assert sum(traj_a.emitted_msg_token_mask) == 2 * len(msg_a.token_ids)
    assert sum(traj_b.emitted_msg_token_mask) == 2 * len(msg_b.token_ids)
    assert not traj_a.emitted_msg_token_mask[traj_a.answer_logit_index]
    assert sum(traj_a.premise_token_mask) >= 3


def test_sampled_and_scored_logprobs_match_and_dropout_disabled(
    gpt2_tokenizer, tiny_cpu_lm
) -> None:
    """Step 4 check: rollout-time sampled log-probs match train-mode scored log-probs on a batch."""
    # `tiny_cpu_lm` is intentionally constructed with 0.1 dropout; PolicyWithBaseline disables it.
    assert any(isinstance(m, nn.Dropout) and m.p > 0.0 for m in tiny_cpu_lm.modules())
    ans_ids = resolve_answer_token_ids(gpt2_tokenizer)
    policy = PolicyWithBaseline(lm=tiny_cpu_lm, answer_ids=ans_ids, seed=0)
    policy.train()
    assert all(m.p == 0.0 for m in policy.modules() if isinstance(m, nn.Dropout))

    counter = lambda s: len(gpt2_tokenizer.encode(s, add_special_tokens=False))
    batch = [
        generate_problem(seed=101, depth=1, token_counter=counter),
        generate_problem(seed=202, depth=2, token_counter=counter),
        generate_problem(seed=303, depth=3, token_counter=counter),
    ]

    _loss, _acc, diag = _step_game_rl(
        policy=policy,
        ref_lm=None,
        tokenizer=gpt2_tokenizer,
        batch=batch,
        kl_coef=0.0,
        message_token_cap=12,
        temperature=1.0,
        compute_drift_metrics=False,
        device=torch.device("cpu"),
        return_logprob_diagnostics=True,
    )
    sampled_lp = diag["sampled_msg_logprobs"]
    scored_lp = diag["scored_msg_logprobs"]
    assert sampled_lp.shape == scored_lp.shape
    assert sampled_lp.numel() >= 6 * 2  # 3 episodes x 2 agents x >=2 tokens
    assert torch.allclose(sampled_lp, scored_lp, atol=1e-5), (
        f"Max |sampled - scored| logprob diff = {(sampled_lp - scored_lp).abs().max().item()}"
    )
    assert 0.0 <= diag["reencode_violation_rate"] <= 1.0


def test_curriculum_stream_equal_across_calls_and_below_eval_ceiling(gpt2_tokenizer) -> None:
    counter = lambda s: len(gpt2_tokenizer.encode(s, add_special_tokens=False))
    s1 = build_curriculum_problem_stream(seed=2, total_episodes=9, depths=(1, 2, 3), token_counter=counter)
    s2 = build_curriculum_problem_stream(seed=2, total_episodes=9, depths=(1, 2, 3), token_counter=counter)
    assert s1 == s2
    assert [p.depth for p in s1[:3]] == [1, 1, 1]
    assert set(p.depth for p in s1[3:6]) == {1, 2}
    assert set(p.depth for p in s1[6:9]) == {1, 2, 3}
    assert all(p.seed < TRAIN_SEED_CEILING for p in s1)


def test_derangement_and_ci95() -> None:
    perm = _seeded_derangement(50, seed=99)
    assert sorted(perm) == list(range(50))
    assert all(perm[i] != i for i in range(50))

    m, ci, sd = mean_and_ci95([0.60, 0.62, 0.58, 0.64, 0.61])
    assert abs(m - 0.61) < 1e-9
    assert ci > 0.0 and sd > 0.0


def test_end_to_end_cpu_mini_rehearsal_phases_2_3_and_4(
    tmp_path: Path, gpt2_tokenizer, tiny_cpu_lm
) -> None:
    """Rehearse Phase 2 -> lock -> Phase 3 -> Phase 4 (RESULTS.md + drift.png) on CPU."""
    disable_model_dropout(tiny_cpu_lm)
    tiny_dir = tmp_path / "tiny_gpt2"
    tiny_cpu_lm.save_pretrained(str(tiny_dir))
    for f in LOCAL_TOK_DIR.iterdir():
        if f.is_file() and f.name != "config.json":
            shutil.copy2(f, tiny_dir / f.name)

    eval_dir = tmp_path / "data" / "eval"
    eval_dir.mkdir(parents=True)
    counter = lambda s: len(gpt2_tokenizer.encode(s, add_special_tokens=False))

    manifest: dict = {"sets": {}}
    for sname, depth, fam in [
        ("in_distribution", 1, "train"),
        ("deeper", 4, "train"),
        ("reworded", 1, "reworded"),
        ("external", 1, "train"),
    ]:
        rows = []
        for idx, choices in enumerate(((1, 1), (1, 2), (2, 2), (2, 1))):
            p = generate_problem(
                seed=1_500_000 + depth * 100 + idx,
                depth=depth,
                template_family=fam,  # type: ignore[arg-type]
                token_counter=counter,
                force_chain_choices=choices,  # type: ignore[arg-type]
            )
            d = p.to_json_dict()
            d["set_name"] = sname
            d["all_premises_text"] = p.all_premises_text
            rows.append(d)
        fpath = eval_dir / f"{sname}.jsonl"
        fpath.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")
        manifest["sets"][sname] = {
            "file": f"{sname}.jsonl",
            "count": 4,
            "yes_count": 2,
            "yes_rate": 0.5,
            "depth_counts": {str(depth): 4},
            "sha256": sha256_file(fpath),
        }
    manifest_path = eval_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    p2_summary = run_phase2(
        repo_root=tmp_path,
        model_id_or_path=str(tiny_dir),
        device_str="cpu",
        episodes=4,
        sweep_episodes=4,
        batch_size=2,
        eval_batch_size=4,
        kl_grid=(0.01, 0.10),
        d1_eval_count=4,
    )
    assert (tmp_path / "runs" / "phase2" / "phase2_summary.json").exists()
    assert len(p2_summary["kl_sweep"]) == 2

    lock_path = tmp_path / "configs" / "lock.json"
    write_phase3_lock(
        lock_path=lock_path,
        eval_manifest_path=manifest_path,
        chosen_kl_coef=0.05,
        total_episodes_per_arm=4,
        batch_size=2,
        lr_lm=1e-4,
        lr_value=1e-3,
    )
    lock_obj = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_obj["base_model_id"] = str(tiny_dir)
    lock_obj["num_seeds"] = 2
    lock_path.write_text(json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8")
    verify_phase3_lock(lock_path, eval_dir)

    p3_manifest = run_phase3(
        repo_root=tmp_path,
        lock_path=lock_path,
        model_id_or_path=str(tiny_dir),
        device_str="cpu",
    )
    assert p3_manifest["all_finished"] is True
    assert p3_manifest["num_runs_completed"] == 10

    p4_payload = run_phase4(
        repo_root=tmp_path,
        lock_path=lock_path,
        base_model_id_or_path=str(tiny_dir),
        device_str="cpu",
        eval_batch_size=4,
        lock_commit_override="deadbeef",
    )
    assert (tmp_path / "docs" / "RESULTS.md").exists()
    assert (tmp_path / "docs" / "figures" / "drift.png").exists()
    md_text = (tmp_path / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    assert "Deeper Lookback Reference Curve:" in md_text
    assert "overall_positive" in p4_payload["verdict_summary"]


def test_split_ce_prob_reward_mode_and_pilot_throughput_on_cpu(
    tmp_path: Path, gpt2_tokenizer, tiny_cpu_lm
) -> None:
    """Verify Step 5 split learning signal and Step 6 throughput/pilot runners on CPU."""
    from emergent_inference.phases import run_depth1_pilot_ladder, run_pytorch_throughput_benchmark

    disable_model_dropout(tiny_cpu_lm)
    tiny_dir = tmp_path / "tiny_gpt2_split"
    tiny_cpu_lm.save_pretrained(str(tiny_dir))
    for f in LOCAL_TOK_DIR.iterdir():
        if f.is_file() and f.name != "config.json":
            shutil.copy2(f, tiny_dir / f.name)

    tp = run_pytorch_throughput_benchmark(
        model_id_or_path=str(tiny_dir),
        device_str="cpu",
        steps=2,
        batch_size=2,
        reward_mode="split_ce_prob",
    )
    assert tp["ms_per_step"] > 0.0
    assert "1200" in tp["projected_phase3_hours_by_budget"]

    pil = run_depth1_pilot_ladder(
        repo_root=tmp_path,
        model_id_or_path=str(tiny_dir),
        device_str="cpu",
        budgets=(2, 4),
        batch_size=2,
        eval_batch_size=2,
        reward_mode="split_ce_prob",
        d1_eval_count=4,
    )
    assert (tmp_path / "runs" / "pilot" / "pilot_summary.json").exists()
    assert len(pil["rungs"]) >= 1
