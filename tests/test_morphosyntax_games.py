import unittest

from emergent_inference.morphosyntax_games import (
    HELDOUT_DERIVATIONAL_FAMILIES,
    HELDOUT_FEMALE_NAMES,
    HELDOUT_GENDER_ROLES,
    HELDOUT_HOMOGRAPHS_4WAY,
    HELDOUT_MALE_NAMES,
    HELDOUT_ZERO_PLURALS,
    MORPH_RUNGS,
    TRAIN_DERIVATIONAL_FAMILIES,
    TRAIN_FEMALE_NAMES,
    TRAIN_GENDER_ROLES,
    TRAIN_HOMOGRAPHS_4WAY,
    TRAIN_MALE_NAMES,
    TRAIN_ZERO_PLURALS,
    build_morphosyntax_battery,
    evaluate_all_morphosyntax_rungs,
    verify_morphosyntax_menagerie_gates,
)


class TestMorphosyntaxGames(unittest.TestCase):
    def test_menagerie_four_gates(self) -> None:
        res = verify_morphosyntax_menagerie_gates()
        self.assertTrue(res["all_gates_passed"], res)
        self.assertEqual(res["world_entropy_bits"], 6.0)
        self.assertEqual(res["channel_capacity_bits"], 3.0)
        self.assertEqual(res["oracle_accuracy"], 1.0)
        self.assertAlmostEqual(res["blind_listener_accuracy"], 0.25)
        self.assertEqual(res["battery_recency_trap_hits"], 0)

    def test_train_and_heldout_lexicons_strictly_disjoint(self) -> None:
        self.assertTrue(set(TRAIN_FEMALE_NAMES).isdisjoint(HELDOUT_FEMALE_NAMES))
        self.assertTrue(set(TRAIN_MALE_NAMES).isdisjoint(HELDOUT_MALE_NAMES))
        self.assertTrue({r[0] for r in TRAIN_GENDER_ROLES}.isdisjoint({r[0] for r in HELDOUT_GENDER_ROLES}))
        self.assertTrue({z[0] for z in TRAIN_ZERO_PLURALS}.isdisjoint({z[0] for z in HELDOUT_ZERO_PLURALS}))
        self.assertTrue({h[0] for h in TRAIN_HOMOGRAPHS_4WAY}.isdisjoint({h[0] for h in HELDOUT_HOMOGRAPHS_4WAY}))
        self.assertTrue(
            {d[0] for d in TRAIN_DERIVATIONAL_FAMILIES}.isdisjoint({d[0] for d in HELDOUT_DERIVATIONAL_FAMILIES})
        )

    def test_ten_rung_battery_well_formed_and_balanced(self) -> None:
        self.assertEqual(len(MORPH_RUNGS), 10)
        self.assertIn("syntactic_subject_vs_agent", MORPH_RUNGS)
        for ho in (False, True):
            bat = build_morphosyntax_battery(heldout=ho, seeds_per_rung=4)
            self.assertEqual(len(bat), 40)
            for pr in bat:
                self.assertEqual(len(pr.choices), 4)
                self.assertEqual(len(set(pr.choices)), 4)
                self.assertIn(pr.gold_text, pr.choices)
                self.assertNotEqual(pr.recency_or_lookup_trap, pr.gold_text)

    def test_oracle_and_trap_scorers(self) -> None:
        bat = build_morphosyntax_battery(heldout=True, seeds_per_rung=4)
        gold_by_prompt = {p.prompt_text: p.gold_text for p in bat}
        trap_by_prompt = {p.prompt_text: p.recency_or_lookup_trap for p in bat}

        res_oracle = evaluate_all_morphosyntax_rungs(
            lambda prompt, cands: [1.0 if c == gold_by_prompt[prompt] else 0.0 for c in cands],
            heldout=True,
            seeds_per_rung=4,
        )
        self.assertEqual(res_oracle["accuracy"], 1.0)
        for ax in ("gender", "number", "part_of_speech", "syntactic_role"):
            self.assertEqual(res_oracle["by_axis"][ax]["accuracy"], 1.0)

        res_trap = evaluate_all_morphosyntax_rungs(
            lambda prompt, cands: [1.0 if c == trap_by_prompt[prompt] else 0.0 for c in cands],
            heldout=True,
            seeds_per_rung=4,
        )
        self.assertEqual(res_trap["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
