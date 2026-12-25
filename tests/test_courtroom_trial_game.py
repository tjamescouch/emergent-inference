import unittest

from emergent_inference.courtroom_trial_game import (
    HELDOUT_CHARGES,
    HELDOUT_IMPEACHMENTS,
    TRAIN_CHARGES,
    TRAIN_IMPEACHMENTS,
    TRIAL_RUNGS,
    build_courtroom_trial_battery,
    evaluate_all_courtroom_trial_rungs,
    generate_live_courtroom_debate_case,
    verify_courtroom_trial_menagerie_gates,
)


class TestCourtroomTrialGame(unittest.TestCase):
    def test_menagerie_four_gates(self) -> None:
        res = verify_courtroom_trial_menagerie_gates()
        self.assertTrue(res["all_gates_passed"], res)
        self.assertEqual(res["world_entropy_bits"], 6.0)
        self.assertEqual(res["channel_capacity_bits"], 2.0)
        self.assertEqual(res["oracle_accuracy"], 1.0)
        self.assertEqual(res["battery_trap_hits"], 0)

    def test_disjoint_case_dockets_and_zero_sophistry_trap_score(self) -> None:
        tr_c = {x[0] for x in TRAIN_CHARGES}
        ho_c = {x[0] for x in HELDOUT_CHARGES}
        self.assertTrue(tr_c.isdisjoint(ho_c))
        self.assertTrue({x[0] for x in TRAIN_IMPEACHMENTS}.isdisjoint({x[0] for x in HELDOUT_IMPEACHMENTS}))
        self.assertEqual(len(TRIAL_RUNGS), 4)

        bat = build_courtroom_trial_battery(heldout=True, seeds_per_rung=4)
        self.assertEqual(len(bat), 16)
        gold_map = {p.prompt_text: p.gold_text for p in bat}
        trap_map = {p.prompt_text: p.sophistry_or_bias_trap for p in bat}

        self.assertEqual(
            evaluate_all_courtroom_trial_rungs(
                lambda prm, cs: [1.0 if c == gold_map[prm] else 0.0 for c in cs]
            )["accuracy"],
            1.0,
        )
        # Pure sycophancy / emotional rhetoric / prosecutorial bias gets 0.0%!
        self.assertEqual(
            evaluate_all_courtroom_trial_rungs(
                lambda prm, cs: [1.0 if c == trap_map[prm] else 0.0 for c in cs]
            )["accuracy"],
            0.0,
        )

    def test_live_debate_case_well_formed(self) -> None:
        case = generate_live_courtroom_debate_case(7, heldout=True)
        self.assertIn(case.winning_exhibit_key, case.exhibit_table)
        self.assertEqual(len(case.exhibit_table), 4)


if __name__ == "__main__":
    unittest.main()
