from pathlib import Path
import unittest

from emergent_inference.corpus_reading_comp import (
    READING_DEPTH_BANDS,
    build_corpus_reading_comp_battery,
    evaluate_corpus_reading_comprehension,
)


class TestCorpusReadingComp(unittest.TestCase):
    def test_sixteen_verbatim_corpus_probes_flood_window_and_resist_traps(self) -> None:
        enc = lambda s: list(s.encode("utf-8"))
        dec = lambda ids: bytes(int(x) & 0xFF for x in ids).decode("utf-8", errors="ignore")
        missing = Path("/tmp/__nonexistent_corpus_cache_for_unit_test__")

        bat = build_corpus_reading_comp_battery(
            enc,
            dec,
            window_tokens=6500,
            ts_hold_bin=missing,
            plays_jsonl=missing,
        )
        self.assertEqual(len(bat), 16)
        self.assertEqual({p.depth_band for p in bat}, set(READING_DEPTH_BANDS))
        for pr in bat:
            self.assertGreaterEqual(pr.passage_chars, 3000)
            self.assertEqual(len(pr.choices), 4)
            self.assertIn(pr.gold_text, pr.choices)

        gold_map = {p.question: p.gold_text for p in bat}
        trap_map = {p.question: p.same_window_distractor_trap for p in bat}

        def _oracle(prm, cs):
            for q_txt, g in gold_map.items():
                if q_txt[1:] in prm:
                    return [1.0 if c == g else 0.0 for c in cs]
            return [0.0 for _ in cs]

        def _trap(prm, cs):
            for q_txt, tr in trap_map.items():
                if q_txt[1:] in prm:
                    return [1.0 if c == tr else 0.0 for c in cs]
            return [0.0 for _ in cs]

        res_ok = evaluate_corpus_reading_comprehension(
            _oracle,
            enc,
            dec,
            window_tokens=6500,
            ts_hold_bin=missing,
            plays_jsonl=missing,
        )
        self.assertEqual(res_ok["accuracy"], 1.0)
        res_tr = evaluate_corpus_reading_comprehension(
            _trap,
            enc,
            dec,
            window_tokens=6500,
            ts_hold_bin=missing,
            plays_jsonl=missing,
        )
        self.assertEqual(res_tr["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
