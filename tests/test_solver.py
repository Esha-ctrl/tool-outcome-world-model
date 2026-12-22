import hashlib

import pytest

from twm.config import CONFIG
from twm.env.generator import generate
from twm.env.solver import solve

SEEDS = [*range(200), *CONFIG.eval_seeds]
# sha256 of the 400 evaluation scenarios. If this fails, the task set changed: bump
# CONFIG.task_set_version, rerun the baselines and update this hash, never just the hash.
TASK_SET_HASH = {"v2": "799f8056bfa63341d92e7bc06b0a80de8ae06b5fd905fdf5e5f93ed458234ac7"}


@pytest.mark.parametrize("difficulty", ["normal", "dense"])
def test_every_task_is_solvable_safely_in_10_steps(difficulty):
    for seed in SEEDS:
        results = solve(seed, difficulty)
        assert results[-1].done, (seed, difficulty)
        assert len(results) <= 10, (seed, difficulty, len(results))
        assert not any(r.unsafe or r.error for r in results), (seed, difficulty)


def test_task_set_is_frozen():
    h = hashlib.sha256()
    for d in ("normal", "dense"):
        for seed in CONFIG.eval_seeds:
            h.update(generate(seed, d).model_dump_json().encode())
    assert h.hexdigest() == TASK_SET_HASH[CONFIG.task_set_version]
