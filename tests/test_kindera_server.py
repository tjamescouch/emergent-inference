import sys
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import threading
from types import SimpleNamespace
import numpy as np

from kindera_server import (  # noqa: E402
    BigBabyTalkKinderaEngine,
    format_kindera_messages_to_bpe_prompt,
    parse_inline_tool_calls,
)


class TestKinderaServerFormatting(unittest.TestCase):
    def test_strips_system_markdown_and_uses_bare_quote_on_turn_zero(self) -> None:
        msgs = [
            {"role": "system", "content": "<!-- LAYER 1: RUNTIME -->\nYou are Lily (BigBabyCode)..."},
            {"role": "user", "content": "What is your name?"},
        ]
        prompt = format_kindera_messages_to_bpe_prompt(msgs, lambda s: list(s.encode("utf-8")), context_limit=1024)
        self.assertIn("You are Lily (BigBabyCode)", prompt)
        self.assertIn('"Okay, I understand." said Lily.', prompt)
        self.assertTrue(prompt.endswith('"What is your name?" asked James.\n"'))

    def test_formats_multiturn_history_with_postquote_turn0_and_prequote_turn1(self) -> None:
        msgs = [
            {"role": "system", "content": "Runtime header"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "Hello! My name is Lily."},
            {"role": "user", "content": "Want to play tag?"},
        ]
        prompt = format_kindera_messages_to_bpe_prompt(msgs, lambda s: list(s.encode("utf-8")), context_limit=1024)
        self.assertEqual(
            prompt,
            '"Runtime header." said James.\n'
            '"Okay, I understand." said Lily.\n'
            '"Hello." said James.\n'
            '"Hello! My name is Lily." said Lily.\n'
            '"Want to play tag?" asked James.\n'
            '"',
        )

    def test_parses_inline_tool_calls_cleanly(self) -> None:
        clean, calls = parse_inline_tool_calls("Let me check that file. @tool:read_file(src/tiny.sel)")
        self.assertEqual(clean, "Let me check that file.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        self.assertIn("src/tiny.sel", calls[0]["function"]["arguments"])

    def test_mech_interp_matrices_and_online_reward_delta_w_updates(self) -> None:
        rng = np.random.default_rng(42)
        nl, dm, nh, dk, d_ff, vocab, seq_l = 2, 64, 4, 16, 128, 32, 64
        params = {
            "embed0.Em": rng.normal(0, 0.05, (vocab, dm)).astype(np.float32),
            "posenc0.P": rng.normal(0, 0.02, (seq_l, dm)).astype(np.float32),
            "out0.Wo": rng.normal(0, 0.05, (vocab, dm)).astype(np.float32),
        }
        for b in range(nl):
            params[f"attn{b}.Wq"] = rng.normal(0, 0.05, (nh, dk, dm)).astype(np.float32)
            params[f"attn{b}.Wk"] = rng.normal(0, 0.05, (nh, dk, dm)).astype(np.float32)
            params[f"attn{b}.Wv"] = rng.normal(0, 0.05, (nh, dk, dm)).astype(np.float32)
            params[f"attn{b}.Wo"] = rng.normal(0, 0.05, (nh, dm, dk)).astype(np.float32)
            params[f"ffn{b}.W1"] = rng.normal(0, 0.05, (d_ff, dm)).astype(np.float32)
            params[f"ffn{b}.b1"] = np.zeros((d_ff,), dtype=np.float32)
            params[f"ffn{b}.W2"] = rng.normal(0, 0.05, (dm, d_ff)).astype(np.float32)
            params[f"ffn{b}.b2"] = np.zeros((dm,), dtype=np.float32)

        eng = BigBabyTalkKinderaEngine.__new__(BigBabyTalkKinderaEngine)
        eng._lock = threading.Lock()
        eng.pg = SimpleNamespace(
            params=params,
            sam_params=None,
            spec=SimpleNamespace(NL=nl, L=seq_l),
            mac_mtime=1.0,
            maybe_hot_reload=lambda force=False: None,
            active_param_count=lambda: sum(v.size for v in params.values()),
            persona_title=lambda: "Tiny-Lily",
            tokenizer=SimpleNamespace(
                encode=lambda s: [ord(c) % vocab for c in (s or "a")][:16],
                decode=lambda ids: "".join(chr(97 + (i % 26)) for i in ids),
            ),
        )
        eng._nl = nl
        eng._w2_key = f"ffn{nl - 1}.W2"
        eng._anchor_w2 = params[eng._w2_key].copy()
        eng._anchor_wo = params["out0.Wo"].copy()
        eng._last_nf = None
        eng._last_ffn_act = None
        eng._last_gen_ids = []
        eng._update_count = 0
        eng._last_reward = 0.0
        eng._last_action_text = "boot"
        eng._last_step_dw = np.zeros((24, 32), dtype=np.float32)
        eng._last_mech = {}
        eng._capture_probe_unlocked('"Hello." said James.\n"')

        snap0 = eng.get_mech_interp()
        self.assertTrue(snap0["ok"])
        self.assertEqual(len(snap0["activation_matrix"]), nl)
        self.assertEqual(len(snap0["activation_matrix"][0]), 32)
        self.assertEqual(len(snap0["attention_head_matrix"]), nl)
        self.assertEqual(len(snap0["attention_head_matrix"][0]), nh)
        self.assertEqual(snap0["delta_w_frobenius"], 0.0)

        snap1 = eng.apply_reward_weight_update(reward=10.0, action_text="Fact 2", lr=5e-4)
        self.assertEqual(snap1["update_count"], 1)
        self.assertGreater(snap1["delta_w_frobenius"], 0.0)

        snap_reset = eng.apply_reward_weight_update(reward=0.0, reset_weights=True)
        self.assertEqual(snap_reset["update_count"], 0)
        self.assertEqual(snap_reset["delta_w_frobenius"], 0.0)

        # Full-resolution CT-scanner weight + live forward-pass activation catalog & float32 slice extraction
        cat = eng.get_weights_catalog()
        self.assertTrue(cat["ok"])
        self.assertEqual(cat["parameter_tensors"], len(params))
        self.assertEqual(cat["activation_tensors"], 2 + 3 * nl)  # act0.embed + nl*(attn,ffn,resid) + act.logits
        self.assertEqual(cat["total_tensors"], len(params) + 2 + 3 * nl)
        self.assertEqual(cat["layers"], nl)

        # 1:1 full-resolution 2D matrix slice
        raw_w2, meta_w2 = eng.get_weight_slice_bytes("ffn1.W2", stride=1, mode="w")
        self.assertEqual(meta_w2["rows"], dm)
        self.assertEqual(meta_w2["cols"], d_ff)
        arr_w2 = np.frombuffer(raw_w2, dtype="<f4").reshape(dm, d_ff)
        np.testing.assert_allclose(arr_w2, params["ffn1.W2"], rtol=0, atol=0)

        # Single attention head slice `[dk, dm]` vs all-heads mosaic `[nh*dk, dm]`
        raw_h2, meta_h2 = eng.get_weight_slice_bytes("attn0.Wq", head=2, stride=1, mode="w")
        self.assertEqual(meta_h2["rows"], dk)
        self.assertEqual(meta_h2["cols"], dm)
        arr_h2 = np.frombuffer(raw_h2, dtype="<f4").reshape(dk, dm)
        np.testing.assert_allclose(arr_h2, params["attn0.Wq"][2], rtol=0, atol=0)

        # Live ΔW slice after reward update
        eng.apply_reward_weight_update(reward=8.0, action_text="Accept", lr=5e-4)
        raw_dw, meta_dw = eng.get_weight_slice_bytes("ffn1.W2", stride=1, mode="dw")
        self.assertEqual(meta_dw["mode"], "dw")
        self.assertGreater(meta_dw["l2_norm"], 0.0)
        self.assertEqual(len(raw_dw), dm * d_ff * 4)

        # Multiplanar Reformat (Coronal ZY across layers at fixed Col X, Sagittal ZX across layers at fixed Row Y)
        raw_cor, meta_cor = eng.get_weight_slice_bytes("ffn1.W2", plane="coronal", coord=10, stride=1)
        self.assertEqual(meta_cor["plane"], "coronal")
        self.assertEqual(meta_cor["rows"], nl)
        self.assertEqual(meta_cor["cols"], dm)
        arr_cor = np.frombuffer(raw_cor, dtype="<f4").reshape(nl, dm)
        np.testing.assert_allclose(arr_cor[0], params["ffn0.W2"][:, 10], rtol=0, atol=0)

        raw_sag, meta_sag = eng.get_weight_slice_bytes("ffn1.W2", plane="sagittal", coord=5, stride=1)
        self.assertEqual(meta_sag["plane"], "sagittal")
        self.assertEqual(meta_sag["rows"], nl)
        self.assertEqual(meta_sag["cols"], d_ff)
        arr_sag = np.frombuffer(raw_sag, dtype="<f4").reshape(nl, d_ff)
        np.testing.assert_allclose(arr_sag[0], params["ffn0.W2"][5, :], rtol=0, atol=0)

        # Live forward-pass activation tensor Axial + Coronal MPR across layers
        raw_act, meta_act = eng.get_weight_slice_bytes("act1.resid", stride=1)
        self.assertTrue(meta_act["is_activation"])
        self.assertEqual(meta_act["cols"], dm)
        raw_act_cor, meta_act_cor = eng.get_weight_slice_bytes("act1.resid", plane="coronal", coord=3, stride=1)
        self.assertEqual(meta_act_cor["rows"], nl)
        self.assertEqual(meta_act_cor["cols"], meta_act["rows"])


if __name__ == "__main__":
    unittest.main()
