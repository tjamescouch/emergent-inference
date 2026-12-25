import unittest

from emergent_inference.clue_game import (
    CLUE_RUNGS,
    HELDOUT_ITEMS,
    HELDOUT_ROOMS,
    HELDOUT_SUSPECTS,
    TRAIN_ITEMS,
    TRAIN_ROOMS,
    TRAIN_SUSPECTS,
    build_clue_battery,
    evaluate_all_clue_rungs,
    verify_clue_menagerie_gates,
)


class TestClueGame(unittest.TestCase):
    def test_menagerie_four_gates(self) -> None:
        res = verify_clue_menagerie_gates()
        self.assertTrue(res["all_gates_passed"], res)
        self.assertEqual(res["world_entropy_bits"], 6.0)
        self.assertEqual(res["channel_capacity_bits"], 2.0)
        self.assertEqual(res["oracle_accuracy"], 1.0)
        self.assertEqual(res["battery_recency_trap_hits"], 0)

    def test_disjoint_train_and_heldout_decks(self) -> None:
        self.assertTrue(set(TRAIN_SUSPECTS).isdisjoint(HELDOUT_SUSPECTS))
        self.assertTrue(set(TRAIN_ITEMS).isdisjoint(HELDOUT_ITEMS))
        self.assertTrue(set(TRAIN_ROOMS).isdisjoint(HELDOUT_ROOMS))

    def test_battery_well_formed_and_trap_resistant(self) -> None:
        self.assertEqual(len(CLUE_RUNGS), 4)
        for ho in (False, True):
            bat = build_clue_battery(heldout=ho, seeds_per_rung=4)
            self.assertEqual(len(bat), 16)
            for pr in bat:
                self.assertEqual(len(pr.choices), 4)
                self.assertEqual(len(set(pr.choices)), 4)
                self.assertIn(pr.gold_text, pr.choices)
                self.assertNotEqual(pr.recency_or_surface_trap, pr.gold_text)

        bat_ho = build_clue_battery(heldout=True, seeds_per_rung=4)
        gold_map = {p.prompt_text: p.gold_text for p in bat_ho}
        trap_map = {p.prompt_text: p.recency_or_surface_trap for p in bat_ho}
        self.assertEqual(
            evaluate_all_clue_rungs(
                lambda prm, cs: [1.0 if c == gold_map[prm] else 0.0 for c in cs],
                heldout=True,
                seeds_per_rung=4,
            )["accuracy"],
            1.0,
        )
        self.assertEqual(
            evaluate_all_clue_rungs(
                lambda prm, cs: [1.0 if c == trap_map[prm] else 0.0 for c in cs],
                heldout=True,
                seeds_per_rung=4,
            )["accuracy"],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
