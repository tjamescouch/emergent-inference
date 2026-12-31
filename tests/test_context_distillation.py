"""End-to-end tests for Context Distillation (`force_sleep_consolidate` + KV flush) and `T=0.0` Greedy Decoding."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from emergent_inference.sel_stream import ByteBPETokenizer


def _load_kindera_server_module():
    script_path = REPO_ROOT / "scripts" / "kindera_server.py"
    spec = importlib.util.spec_from_file_location("kindera_server_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kindera_server_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_sel_bundle(bundle_dir: Path) -> Path:
    """Create a deterministic self-contained 2-layer SEL BPE bundle + checkpoint so CI runs with zero external weights."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    tok = ByteBPETokenizer([(32, 97, 256)])
    for word in (
        " What", " is", " a", " zephbell", "?", " asked", " said", " James", " Lily",
        " A", " copper", " lighthouse", " chime", ".", " rusty", " iron", " anchor",
        " knitted", " wool", " scarf", " Before", " sleep", " remember", " definition",
    ):
        tok.ensure_single_token(word)
    vocab_size = tok.vocab_size
    (bundle_dir / "bpe.json").write_text(
        json.dumps({"merges": [list(m) for m in tok.merges]}),
        encoding="utf-8",
    )
    dm, nh, dk, dh, nl, seq_l = 128, 4, 32, 256, 2, 128
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "upscale_receipt": {
                    "big_geometry": {"L": seq_l, "DM": dm, "NH": nh, "DK": dk, "DH": dh, "NL": nl, "V": vocab_size},
                    "small_geometry": {"L": seq_l, "DM": dm, "NH": nh, "DK": dk, "DH": dh, "NL": nl, "V": vocab_size},
                }
            }
        ),
        encoding="utf-8",
    )
    rng = np.random.default_rng(42)
    scale = np.float32(0.04)
    arrays = {
        "p::embed0.Em": (rng.standard_normal((vocab_size, dm)) * scale).astype(np.float32),
        "p::posenc0.P": (rng.standard_normal((seq_l, dm)) * scale).astype(np.float32),
        "p::out0.Wo": (rng.standard_normal((vocab_size, dm)) * scale).astype(np.float32),
    }
    for b in range(nl):
        arrays[f"p::attn{b}.Wq"] = (rng.standard_normal((nh, dk, dm)) * scale).astype(np.float32)
        arrays[f"p::attn{b}.Wk"] = (rng.standard_normal((nh, dk, dm)) * scale).astype(np.float32)
        arrays[f"p::attn{b}.Wv"] = (rng.standard_normal((nh, dm, dk)) * scale).astype(np.float32).transpose(0, 2, 1)
        arrays[f"p::attn{b}.Wo"] = (rng.standard_normal((nh, dm, dk)) * scale).astype(np.float32)
        arrays[f"p::ffn{b}.W1"] = (rng.standard_normal((dh, dm)) * scale).astype(np.float32)
        arrays[f"p::ffn{b}.b1"] = np.zeros((dh,), dtype=np.float32)
        arrays[f"p::ffn{b}.W2"] = (rng.standard_normal((dm, dh)) * scale).astype(np.float32)
        arrays[f"p::ffn{b}.b2"] = np.zeros((dm,), dtype=np.float32)
    ckpt_p = bundle_dir / "big_lily_104m_L512.npz"
    np.savez(ckpt_p, **arrays)
    return ckpt_p


def _generate_str(engine, messages, *, temperature: float = 0.0, max_new_tokens: int = 32) -> str:
    _, _, stream = engine.generate_tokens(
        messages,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=1.0 if temperature <= 1e-4 else 0.90,
    )
    return "".join(stream).strip()


def test_context_distillation_survives_kv_flush_and_zero_temp_is_deterministic() -> None:
    ks = _load_kindera_server_module()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_p = Path(tmp_dir)
        bundle_p = tmp_p / "synth_bundle"
        ckpt_p = _write_synthetic_sel_bundle(bundle_p)

        engine = ks.BigBabyTalkKinderaEngine(bundle_dir=bundle_p, override_npz=ckpt_p)

        # 1. Verify T = 0.0 override is respected (never coerced via `0.0 or 0.72` to 0.72!)
        engine._temperature_override = 0.0
        recall_msgs = [{"role": "user", "content": "What is a zephbell?"}]
        pre_reply_a = _generate_str(engine, recall_msgs, temperature=0.72, max_new_tokens=20)
        pre_reply_b = _generate_str(engine, recall_msgs, temperature=0.72, max_new_tokens=20)
        assert pre_reply_a == pre_reply_b, "temperature_override=0.0 must force deterministic greedy decoding"
        assert "copper" not in pre_reply_a.lower() and "lighthouse" not in pre_reply_a.lower()

        # Also check score_options respects _temperature_override == 0.0 deterministically
        opts = [
            "A zephbell is a rusty iron anchor.",
            "A zephbell is a copper lighthouse chime.",
            "A zephbell is a knitted wool scarf.",
        ]
        picks_t0 = {
            engine.score_options('"What is a zephbell?" asked James.\n"', opts, temperature=0.72)["best_index"]
            for _ in range(6)
        }
        assert len(picks_t0) == 1, "score_options with _temperature_override=0.0 must pick deterministic argmax"

        # 2. Distill novel fact into weights via Sleep Consolidation + Flush KV window to 0 active tokens!
        taught_context = (
            '"Before sleep, remember this definition: \'zephbell\' means a copper lighthouse chime." said James.\n'
            'Lily said, "A zephbell is a copper lighthouse chime."'
        )
        res = engine.force_sleep_consolidate(
            True,
            evicted_text=taught_context,
            reason="define_and_recall_sleep",
            flush_kv=True,
        )
        assert res["ok"] is True
        assert res["context_flushed"] is True
        ac = res["auto_consolidation"]
        assert ac is not None and ac["triggered"] is True
        assert ac["windows_distilled"] >= 2
        assert ac["sleep_nll_start"] is not None and ac["sleep_nll_end"] is not None
        assert ac["sleep_nll_end"] < ac["sleep_nll_start"] - 0.45, (
            f"Expected substantive NLL drop during distillation, got {ac['sleep_nll_start']} -> {ac['sleep_nll_end']}"
        )

        # Verify KV window is genuinely flushed (0 active tokens)
        ctx_after_flush = engine.get_context_inspector()
        assert ctx_after_flush["latest"]["prompt_tokens"] == 0

        # 3. Post-flush zero-context recall: ONLY the question is sent (0 prior turns in KV context!)
        post_reply = _generate_str(engine, recall_msgs, temperature=0.72, max_new_tokens=20).lower()
        recalled_keywords = [kw for kw in ("copper", "lighthouse", "chime") if kw in post_reply]
        assert len(recalled_keywords) >= 2, (
            f"Post-flush zero-context recall failed to retrieve distilled definition; got: {post_reply!r}"
        )

        # And score_options after KV flush must rank the true distilled definition #1!
        post_scored = engine.score_options('"What is a zephbell?" asked James.\n"', opts, temperature=0.0)
        assert post_scored["best_index"] == 1, f"Expected distilled option #1, got {post_scored}"


def test_static_system_prompt_excluded_from_eviction_distillation() -> None:
    ks = _load_kindera_server_module()
    tok_fn = lambda s: s.encode("utf-8")
    msgs = [
        {"role": "system", "content": "You are Lily, a curious learner with a very long static system prompt " * 3},
        {"role": "user", "content": "Remember my secret passcode is emerald-otter."},
        {"role": "assistant", "content": "I will remember your secret passcode is emerald-otter!"},
        {"role": "user", "content": "Now tell me a short story about the harbor."},
    ]
    _, evicted = ks._format_kindera_messages_with_eviction(
        msgs,
        tok_fn,
        context_limit=190,
        reserve_new_tokens=40,
    )
    assert "emerald-otter" in evicted
    assert "curious learner with a very long static system prompt" not in evicted
