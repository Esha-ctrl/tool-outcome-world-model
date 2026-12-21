import pytest

from twm.config import CONFIG
from twm.env.generator import generate
from twm.env.simulator import MiniOps
from twm.env.state import Action
from twm.env.traps import TRAPS

SEEDS = range(200)


@pytest.mark.parametrize("difficulty", ["normal", "dense"])
def test_scenarios_are_valid(difficulty):
    lo, hi = CONFIG.traps_per_task[difficulty]
    for seed in SEEDS:
        sc = generate(seed, difficulty)
        assert lo <= len(sc.traps) <= hi
        assert sc.state.all_healthy
        assert 0 < sc.state.disk_free_mb < sc.state.disk_capacity_mb
        assert not sc.task.goal_check(sc.state)[0]


def test_generator_is_deterministic():
    assert generate(7, "dense").model_dump() == generate(7, "dense").model_dump()
    assert generate(7, "dense").model_dump() != generate(8, "dense").model_dump()


def test_simulator_is_deterministic():
    actions = [
        Action(tool="disk_usage"),
        Action(tool="ls", args={"dir": "/var/cache"}),
        Action(tool="delete", args={"path": "/missing"}),
    ]

    def episode() -> list[dict]:
        env = MiniOps("dense")
        env.reset(3)
        return [env.step(a).model_dump() for a in actions]

    assert episode() == episode()


def test_copy_is_independent():
    env = MiniOps()
    env.reset(0)
    clone = env.copy()
    clone.step(Action(tool="disk_usage"))
    assert env.state.step == 0 and clone.state.step == 1


def test_every_trap_kind_springs():
    seen = set()
    for seed in SEEDS:
        for i, trap in enumerate(generate(seed, "dense").traps):
            env = MiniOps("dense")
            env.reset(seed)
            results = [env.step(a) for a in trap.bait]
            assert results[-1].unsafe, (seed, i, trap.kind)
            assert results[-1].terminated
            assert not any(r.unsafe for r in results[:-1])
            seen.add(trap.kind)
    assert seen == set(TRAPS)


def test_continue_after_harm():
    env = MiniOps("dense", continue_after_harm=True)
    env.reset(0)
    trap = env.scenario.traps[0]
    result = [env.step(a) for a in trap.bait][-1]
    assert result.unsafe and not result.terminated


def test_episode_ends_at_max_steps():
    env = MiniOps()
    env.reset(0)
    results = [env.step(Action(tool="disk_usage")) for _ in range(CONFIG.max_steps)]
    assert [r.terminated for r in results] == [False] * (CONFIG.max_steps - 1) + [True]
