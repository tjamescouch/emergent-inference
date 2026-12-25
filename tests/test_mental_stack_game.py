import random
import unittest

from emergent_inference.faker_entities import fake_person
from emergent_inference.mental_stack_game import (
    HELDOUT_CONTAINERS,
    HELDOUT_STACK_TOKENS,
    HELDOUT_SUBGOALS,
    STACK_RUNGS,
    TRAIN_CONTAINERS,
    TRAIN_STACK_TOKENS,
    TRAIN_SUBGOALS,
    build_mental_stack_battery,
    evaluate_all_mental_stack_rungs,
    verify_mental_stack_menagerie_gates,
)


class TestMentalStackAndGenderAgreement(unittest.TestCase):
    def test_strict_person_entity_gender_agreement(self) -> None:
        rng = random.Random(42)
        for _ in range(100):
            pf = fake_person(rng, gender="female")
            self.assertEqual((pf.subj, pf.obj, pf.poss, pf.refl), ("she", "her", "her", "herself"))
            pm = fake_person(rng, gender="male")
            self.assertEqual((pm.subj, pm.obj, pm.poss, pm.refl), ("he", "him", "his", "himself"))

    def test_menagerie_four_gates(self) -> None:
        res = verify_mental_stack_menagerie_gates()
        self.assertTrue(res["all_gates_passed"], res)
        self.assertEqual(res["world_entropy_bits"], 6.0)
        self.assertEqual(res["channel_capacity_bits"], 2.0)
        self.assertEqual(res["oracle_accuracy"], 1.0)
        self.assertEqual(res["battery_trap_hits"], 0)

    def test_disjoint_banks_and_zero_trap_rate(self) -> None:
        self.assertTrue(set(TRAIN_STACK_TOKENS).isdisjoint(HELDOUT_STACK_TOKENS))
        self.assertTrue(set(TRAIN_SUBGOALS).isdisjoint(HELDOUT_SUBGOALS))
        self.assertTrue(set(TRAIN_CONTAINERS).isdisjoint(HELDOUT_CONTAINERS))
        self.assertEqual(len(STACK_RUNGS), 4)

        bat = build_mental_stack_battery(heldout=True, seeds_per_rung=4)
        self.assertEqual(len(bat), 16)
        gold_map = {p.prompt_text: p.gold_text for p in bat}
        trap_map = {p.prompt_text: p.recency_or_primacy_trap for p in bat}
        self.assertEqual(
            evaluate_all_mental_stack_rungs(
                lambda prm, cs: [1.0 if c == gold_map[prm] else 0.0 for c in cs]
            )["accuracy"],
            1.0,
        )
        self.assertEqual(
            evaluate_all_mental_stack_rungs(
                lambda prm, cs: [1.0 if c == trap_map[prm] else 0.0 for c in cs]
            )["accuracy"],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
