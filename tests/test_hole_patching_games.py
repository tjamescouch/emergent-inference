import unittest

from emergent_inference.hole_patching_games import (
    HOLE_PATCH_RUNGS,
    build_hole_patching_battery,
    evaluate_hole_patching_battery,
)


class TestHolePatchingGames(unittest.TestCase):
    def test_four_blind_spot_rungs_structure(self) -> None:
        battery = build_hole_patching_battery(seeds_per_rung=4)
        self.assertEqual(len(battery), 20)
        for pr in battery:
            self.assertIn(pr.rung, HOLE_PATCH_RUNGS)
            self.assertEqual(len(pr.choices), 4)
            self.assertIn(pr.gold_text, pr.choices)
            self.assertIn(pr.observed_bug_trap, pr.choices)
            self.assertNotEqual(pr.gold_text, pr.observed_bug_trap)

    def test_oracle_clears_all_holes_vs_bug_trap(self) -> None:
        battery = build_hole_patching_battery(seeds_per_rung=4)
        gold_map = {pr.prompt_text: pr.gold_text for pr in battery}
        trap_map = {pr.prompt_text: pr.observed_bug_trap for pr in battery}

        oracle = evaluate_hole_patching_battery(
            lambda p, cs: [1.0 if c == gold_map[p] else 0.0 for c in cs]
        )
        self.assertAlmostEqual(float(oracle["overall_accuracy"]), 1.0)
        self.assertEqual(oracle["open_holes_below_75pct"], [])

        trapped = evaluate_hole_patching_battery(
            lambda p, cs: [1.0 if c == trap_map[p] else 0.0 for c in cs]
        )
        self.assertAlmostEqual(float(trapped["overall_accuracy"]), 0.0)
        self.assertAlmostEqual(float(trapped["bug_trap_rate"]), 1.0)
        self.assertEqual(len(trapped["open_holes_below_75pct"]), 5)


if __name__ == "__main__":
    unittest.main()
