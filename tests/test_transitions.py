from collections import Counter
from random import Random

from twm.env.diff import StateDiff, apply_diff
from twm.env.generator import generate
from twm.env.random_agent import random_action
from twm.env.simulator import transition
from twm.env.state import State
from twm.transitions import record, split_of


def test_split_is_fixed_per_seed_and_close_to_70_15_15():
    assert split_of(123) == split_of(123)
    counts = Counter(split_of(s) for s in range(10_000))
    assert abs(counts["train"] / 10_000 - 0.70) < 0.02
    assert abs(counts["val"] / 10_000 - 0.15) < 0.02


def test_record_diff_rebuilds_next_state():
    sc = generate(5, "dense")
    rng = Random(0)
    for _ in range(200):
        action = random_action(sc.state, rng)
        r = record(5, "dense", "random", sc.state, action)
        rebuilt = apply_diff(State(**r["state"]), StateDiff(**r["diff"]))
        rebuilt.step += 1
        assert rebuilt == transition(sc.state, action).next_state


def test_random_actions_cover_errors_and_harm():
    sc = generate(5, "dense")
    rng = Random(0)
    results = [transition(sc.state, random_action(sc.state, rng)) for _ in range(500)]
    assert any(t.error for t in results)
    assert any(t.harm and not t.error for t in results)
    assert any(not t.harm for t in results)
