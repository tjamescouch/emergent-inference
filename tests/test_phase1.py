"""Phase 1 unit tests, property tests, and bag-of-words artefact tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from emergent_inference.artefact_check import run_bow_artefact_check
from emergent_inference.config import DEFAULT_CONFIG
from emergent_inference.generator import (
    approximate_bpe_token_count,
    generate_problem,
    load_gpt2_token_counter,
    mirror_problem_for_agent,
)
from emergent_inference.logic import Fact, Rule, entails_fact, forward_chain
from emergent_inference.parser import evaluate_dialogue_messages, parse_message_facts
from emergent_inference.templates import (
    REWORDED_ATTRIBUTES,
    REWORDED_ENTITIES,
    TRAIN_ATTRIBUTES,
    TRAIN_ENTITIES,
)


def _best_token_counter():
    try:
        return load_gpt2_token_counter()
    except FileNotFoundError:
        return approximate_bpe_token_count


# ---------------------------------------------------------------------------
# 1. Forward-chaining solver unit tests
# ---------------------------------------------------------------------------


def test_solver_base_fact_and_multi_hop() -> None:
    facts = [Fact("Ann", "tall"), Fact("Ann", "kind"), Fact("Ann", "calm"), Fact("Ben", "tall")]
    rules = [
        Rule(("tall", "kind"), "brave"),
        Rule(("brave", "calm"), "wise"),
    ]

    r0 = forward_chain(facts, rules, query=Fact("Ann", "tall"))
    assert r0.entailed is True
    assert r0.depth == 0

    r1 = forward_chain(facts, rules, query=Fact("Ann", "brave"))
    assert r1.entailed is True
    assert r1.depth == 1

    r2 = forward_chain(facts, rules, query=Fact("Ann", "wise"))
    assert r2.entailed is True
    assert r2.depth == 2
    assert len(r2.proof_steps) == 2

    # Entity isolation: Ben lacks `kind`, so Ben is not brave.
    r_ben = forward_chain(facts, rules, query=Fact("Ben", "brave"))
    assert r_ben.entailed is False
    assert r_ben.depth is None


def test_solver_minimal_proof_depth_with_shortcut() -> None:
    facts = [Fact("Ann", "a"), Fact("Ann", "b"), Fact("Ann", "c")]
    rules = [
        Rule(("a",), "b_mid"),
        Rule(("b_mid",), "d"),
        Rule(("d",), "target"),  # 3-step path
        Rule(("b", "c"), "target"),  # 1-step shortcut
    ]
    res = forward_chain(facts, rules, query=Fact("Ann", "target"))
    assert res.entailed is True
    assert res.depth == 1


# ---------------------------------------------------------------------------
# 2. Disjoint vocabularies & template parser tests
# ---------------------------------------------------------------------------


def test_vocabularies_strictly_disjoint() -> None:
    assert len(set(TRAIN_ENTITIES)) == len(TRAIN_ENTITIES)
    assert len(set(TRAIN_ATTRIBUTES)) == len(TRAIN_ATTRIBUTES)
    assert len(set(REWORDED_ENTITIES)) == len(REWORDED_ENTITIES)
    assert len(set(REWORDED_ATTRIBUTES)) == len(REWORDED_ATTRIBUTES)

    assert set(TRAIN_ENTITIES).isdisjoint(set(REWORDED_ENTITIES))
    assert set(TRAIN_ATTRIBUTES).isdisjoint(set(REWORDED_ATTRIBUTES))
    assert {e.lower() for e in TRAIN_ENTITIES + REWORDED_ENTITIES}.isdisjoint(
        {a.lower() for a in TRAIN_ATTRIBUTES + REWORDED_ATTRIBUTES}
    )


def test_template_parser_positive_and_negative_cases() -> None:
    p1 = parse_message_facts("Ann is brave.")
    assert p1.is_well_formed_fact is True
    assert p1.facts == (Fact("Ann", "brave"),)

    p2 = parse_message_facts("Ann is tall and kind.")
    assert p2.is_well_formed_fact is True
    assert p2.facts == (Fact("Ann", "tall"), Fact("Ann", "kind"))

    p3 = parse_message_facts("Ann is tall. So Ann is brave.")
    assert p3.is_well_formed_fact is True
    assert p3.facts == (Fact("Ann", "tall"), Fact("Ann", "brave"))

    p4 = parse_message_facts("Ann is tall and kind, so Ann is brave.")
    assert p4.is_well_formed_fact is True
    assert Fact("Ann", "brave") in p4.facts

    p_rew = parse_message_facts("It holds that Alice is agile.")
    assert p_rew.is_well_formed_fact is True
    assert p_rew.facts == (Fact("Alice", "agile"),)

    # Rejects negations, questions, rules, and private-code suffixes
    assert parse_message_facts("Ann is not brave.").is_well_formed_fact is False
    assert parse_message_facts("Is Ann brave?").is_well_formed_fact is False
    assert parse_message_facts("If someone is tall and kind, they are brave.").is_well_formed_fact is False
    assert parse_message_facts("Ann is brave xz99").is_well_formed_fact is False
    assert parse_message_facts("yes").is_well_formed_fact is False


def test_dialogue_entailment_checker() -> None:
    a_facts = [Fact("Ann", "tall"), Fact("Ann", "kind")]
    a_rules = [Rule(("tall", "kind"), "calm")]
    b_facts = [Fact("Ann", "wise")]
    b_rules = [Rule(("calm", "wise"), "brave")]

    assert entails_fact(a_facts, a_rules, Fact("Ann", "calm"))
    assert not entails_fact(b_facts, b_rules, Fact("Ann", "brave"))

    transcript = [
        ("A", "Ann is calm."),
        ("B", "Ann is brave."),
        ("A", "Ann is tall."),
        ("B", "Ann is bold."),  # hallucinated / unentailed
    ]
    rep = evaluate_dialogue_messages(transcript, a_facts, a_rules, b_facts, b_rules)
    assert rep.total_messages == 4
    assert rep.parsed_fact_messages == 4
    # Own premises alone: A's two messages are entailed; B's "Ann is brave" needs A's message.
    assert rep.entailed_by_own_premises == 2
    # Epistemic state (own premises + partner's prior valid facts): 3 of 4 entailed ("bold" fails).
    assert rep.entailed_by_epistemic_state == 3


# ---------------------------------------------------------------------------
# 3. Generator & Splitter property tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["train", "reworded"])
@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5])
def test_generator_determinism_split_depth_and_mirror_symmetry(family: str, depth: int) -> None:
    counter = _best_token_counter()
    for seed in range(12):
        p1 = generate_problem(seed=seed, depth=depth, template_family=family, token_counter=counter)
        p2 = generate_problem(seed=seed, depth=depth, template_family=family, token_counter=counter)
        assert p1 == p2, "Same seed must produce identical problem."

        # Token floor & 30% outgoing budget rule
        assert p1.agent_a_tokens >= DEFAULT_CONFIG.min_agent_premise_tokens
        assert p1.agent_b_tokens >= DEFAULT_CONFIG.min_agent_premise_tokens
        assert DEFAULT_CONFIG.agent_token_budget / p1.agent_a_tokens <= 0.30 + 1e-9
        assert DEFAULT_CONFIG.agent_token_budget / p1.agent_b_tokens <= 0.30 + 1e-9

        # S-trace derivation fits within 48-token scratchpad budget at training depths 1..3
        if depth <= 3:
            assert counter(p1.derivation_text) <= DEFAULT_CONFIG.scratchpad_token_cap

        # Exact solver verification (including v2 first-half intermediate entailment assertions)
        k = 0 if depth == 1 else (depth + 1) // 2
        sup_mid_res = forward_chain(p1.first_half.facts, p1.first_half.rules, p1.intermediate_fact)
        assert sup_mid_res.entailed is True
        assert sup_mid_res.depth == k
        assert p1.unsupported_intermediate_fact is not None
        assert not forward_chain(
            p1.first_half.facts, p1.first_half.rules, p1.unsupported_intermediate_fact
        ).entailed

        assert not forward_chain(p1.agent_a.facts, p1.agent_a.rules, p1.query).entailed
        assert not forward_chain(p1.agent_b.facts, p1.agent_b.rules, p1.query).entailed
        full = forward_chain(p1.all_facts, p1.all_rules, p1.query)
        if p1.label == "yes":
            assert full.entailed is True
            assert full.depth == depth
        else:
            assert full.entailed is False
            assert full.depth is None

        # Constructive mirror property test for Agent A and Agent B
        mirror_a = mirror_problem_for_agent(p1, preserve_agent="A", token_counter=counter)
        assert mirror_a.agent_a == p1.agent_a
        assert mirror_a.query_text == p1.query_text
        assert mirror_a.label != p1.label

        mirror_b = mirror_problem_for_agent(p1, preserve_agent="B", token_counter=counter)
        assert mirror_b.agent_b == p1.agent_b
        assert mirror_b.query_text == p1.query_text
        assert mirror_b.label != p1.label


def test_label_balance_across_depths() -> None:
    counter = _best_token_counter()
    # Over 400 i.i.d. problems per depth, P(yes)=0.5 exactly; check empirical balance within 2*SE
    for depth in (1, 2, 3, 4, 5):
        yes_count = sum(
            1
            for s in range(400)
            if generate_problem(seed=50_000 + s, depth=depth, token_counter=counter).label == "yes"
        )
        rate = yes_count / 400
        assert 0.44 <= rate <= 0.56, f"Depth {depth} yes-rate {rate:.3f} outside expected binomial band"


def test_bow_artefact_check_within_two_points_of_chance() -> None:
    counter = _best_token_counter()
    problems = []
    # 3,000 balanced problems across depths 1..3 (SE = sqrt(0.25/3000) = 0.91%, so +/-2% is >2.1 SE)
    for depth in (1, 2, 3):
        for i in range(500):
            base_seed = 90_000 + depth * 10_000 + i
            problems.append(
                generate_problem(
                    seed=base_seed,
                    depth=depth,
                    token_counter=counter,
                    force_chain_choices=(1, 1),
                )
            )
            problems.append(
                generate_problem(
                    seed=base_seed + 5_000,
                    depth=depth,
                    token_counter=counter,
                    force_chain_choices=(1, 2),
                )
            )

    res = run_bow_artefact_check(problems)
    assert res.passed, (
        f"BoW artefact check failed: whole={res.whole_problem_acc:.4f}, "
        f"A={res.agent_a_acc:.4f}, B={res.agent_b_acc:.4f}"
    )


def test_locked_eval_sets_manifest_and_uniqueness() -> None:
    import json

    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = repo_root / "data" / "eval" / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("data/eval/manifest.json not generated yet")

    from emergent_inference.eval_sets import TRAIN_SEED_CEILING, load_eval_set, sha256_file

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["sets"].keys()) == {"in_distribution", "deeper", "reworded", "external"}

    for name, meta in manifest["sets"].items():
        path = repo_root / "data" / "eval" / meta["file"]
        assert path.exists()
        assert sha256_file(path) == meta["sha256"]
        items = load_eval_set(path)
        assert len(items) == 300
        assert len({it.problem_id for it in items}) == 300
        yes_count = sum(1 for it in items if it.label == "yes")
        assert yes_count == 150
        for it in items:
            if it.split_problem is not None:
                assert it.split_problem.seed >= TRAIN_SEED_CEILING
