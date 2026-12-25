import unittest

from emergent_inference.multiturn_memory_test import (
    evaluate_multiturn_memory_curve,
    generate_multiturn_memory_probe,
)


class TestMultiTurnMemory(unittest.TestCase):
    def test_multiturn_lag_and_reinforcement_probes_resist_recency_trap(self) -> None:
        p1 = generate_multiturn_memory_probe(7, lag_turns=8, mentions=1, fact_kind="city")
        self.assertEqual(len(p1.choices), 4)
        self.assertIn(p1.gold_text, p1.choices)
        self.assertIn(p1.recent_distractor_trap, p1.choices)
        self.assertNotEqual(p1.gold_text, p1.recent_distractor_trap)

        def _oracle(prm, cs):
            # Re-derive gold via matching prompt cache in small sweep
            return [1.0 if c == _CACHE[prm][0] else 0.0 for c in cs]

        def _recency_trap(prm, cs):
            return [1.0 if c == _CACHE[prm][1] else 0.0 for c in cs]

        _CACHE = {}
        fact_kinds = ("city", "item", "codeword", "name")
        for m in (1, 2):
            for lg in (2, 6, 10):
                for s in range(4):
                    pr = generate_multiturn_memory_probe(
                        s * 31 + lg * 7 + m * 101,
                        lag_turns=lg,
                        mentions=m,
                        fact_kind=fact_kinds[s % 4],
                    )
                    _CACHE[pr.prompt_text] = (pr.gold_text, pr.recent_distractor_trap)

        res_ok = evaluate_multiturn_memory_curve(
            _oracle, lags=(2, 6, 10), mentions_list=(1, 2), seeds_per_cell=4
        )
        self.assertEqual(res_ok["overall_accuracy"], 1.0)
        res_trap = evaluate_multiturn_memory_curve(
            _recency_trap, lags=(2, 6, 10), mentions_list=(1, 2), seeds_per_cell=4
        )
        self.assertEqual(res_trap["overall_accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
