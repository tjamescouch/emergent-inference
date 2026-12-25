import unittest

from emergent_inference.charades_navigation_game import (
    CHARADES_NAV_RUNGS,
    HELDOUT_TABOO_LANDMARKS,
    POINTS_GAIN,
    POINTS_LOSS,
    TRAIN_TABOO_LANDMARKS,
    build_charades_navigation_battery,
    compute_signed_navigation_points,
    evaluate_charades_navigation_battery,
    generate_live_charades_expedition,
    verify_charades_navigation_menagerie_gates,
)


class TestCharadesNavigationGame(unittest.TestCase):
    def test_menagerie_four_gates_and_signed_points(self) -> None:
        receipt = verify_charades_navigation_menagerie_gates()
        self.assertTrue(receipt["all_gates_passed"], receipt)
        self.assertEqual(receipt["total_worlds"], 64)
        self.assertAlmostEqual(float(receipt["world_entropy_bits"]), 6.0)
        self.assertAlmostEqual(float(receipt["channel_capacity_bits"]), 3.0)
        self.assertAlmostEqual(float(receipt["oracle_accuracy"]), 1.0)
        self.assertAlmostEqual(float(receipt["oracle_mean_points"]), float(POINTS_GAIN))
        self.assertAlmostEqual(float(receipt["blind_navigator_accuracy"]), 0.25)
        self.assertAlmostEqual(float(receipt["blind_navigator_mean_points"]), -5.0)
        self.assertAlmostEqual(float(receipt["partial_lobotomy_accuracy"]), 0.50)
        self.assertAlmostEqual(float(receipt["partial_lobotomy_mean_points"]), 0.0)
        self.assertAlmostEqual(float(receipt["salience_trap_accuracy_on_battery"]), 0.0)

    def test_taboo_ban_and_train_heldout_disjointness(self) -> None:
        train_targets = {row[0] for row in TRAIN_TABOO_LANDMARKS}
        heldout_targets = {row[0] for row in HELDOUT_TABOO_LANDMARKS}
        self.assertTrue(train_targets.isdisjoint(heldout_targets))

        battery = build_charades_navigation_battery(seeds_per_rung=4, heldout=True)
        self.assertEqual(len(battery), 16)
        for pr in battery:
            self.assertIn(pr.rung, CHARADES_NAV_RUNGS)
            self.assertEqual(len(pr.choices), 4)
            self.assertIn(pr.gold_text, pr.choices)
            self.assertIn(pr.salience_or_violation_trap, pr.choices)
            self.assertNotEqual(pr.gold_text, pr.salience_or_violation_trap)
            if pr.rung == "taboo_charades_landmark":
                # Taboo constraint: the banned destination noun must NEVER appear inside the Director's clue!
                secret_noun = pr.gold_text.replace("enter the ", "").strip()
                self.assertNotIn(secret_noun.lower(), pr.prompt_text.lower())

    def test_oracle_vs_salience_trap_signed_point_ledger(self) -> None:
        oracle_eval = evaluate_charades_navigation_battery(
            lambda prompt, cands: [1.0 if pr_match(prompt, c) else 0.0 for c in cands],
            seeds_per_rung=4,
            heldout=True,
        )
        # Verify explicit oracle & trap evaluators
        battery = build_charades_navigation_battery(seeds_per_rung=4, heldout=True)
        gold_map = {pr.prompt_text: pr.gold_text for pr in battery}
        trap_map = {pr.prompt_text: pr.salience_or_violation_trap for pr in battery}

        res_oracle = evaluate_charades_navigation_battery(
            lambda p, cs: [1.0 if c == gold_map[p] else 0.0 for c in cs]
        )
        self.assertAlmostEqual(float(res_oracle["overall_accuracy"]), 1.0)
        self.assertEqual(int(res_oracle["total_points"]), 16 * POINTS_GAIN)
        self.assertAlmostEqual(float(res_oracle["salience_trap_rate"]), 0.0)

        res_trap = evaluate_charades_navigation_battery(
            lambda p, cs: [1.0 if c == trap_map[p] else 0.0 for c in cs]
        )
        self.assertAlmostEqual(float(res_trap["overall_accuracy"]), 0.0)
        self.assertEqual(int(res_trap["total_points"]), 16 * POINTS_LOSS)
        self.assertAlmostEqual(float(res_trap["salience_trap_rate"]), 1.0)
        self.assertEqual(compute_signed_navigation_points(True), 10)
        self.assertEqual(compute_signed_navigation_points(False), -10)

    def test_live_expedition_generator(self) -> None:
        rounds = generate_live_charades_expedition(42, rounds=3, heldout=True)
        self.assertEqual(len(rounds), 3)
        for rd in rounds:
            secret_noun = rd.taboo_target.replace("the ", "").strip()
            self.assertNotIn(secret_noun.lower(), rd.director_clue.lower())
            self.assertIn(rd.gold_action, rd.choices)
            self.assertIn(rd.hazard_trap, rd.choices)


def pr_match(prompt: str, cand: str) -> bool:
    return False


if __name__ == "__main__":
    unittest.main()
