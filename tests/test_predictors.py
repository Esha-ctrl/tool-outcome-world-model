from twm.env.diff import apply_diff
from twm.env.generator import generate
from twm.env.simulator import MiniOps
from twm.env.solver import next_action
from twm.env.state import Action
from twm.env.tools import apply
from twm.predictors.heuristic import HeuristicPredictor
from twm.predictors.oracle import OraclePredictor

SEEDS = range(100)
BAD_CALLS = [
    Action(tool="delete", args={"path": "/missing"}),
    Action(tool="reboot"),
    Action(tool="ls", args={"path": "/var"}),
]


def _test_actions(seed: int) -> list[Action]:
    """Solver steps, every trap's bait and some invalid calls, for one dense scenario."""
    sc = generate(seed, "dense")
    return [next_action(sc.state, sc.task), *(a for t in sc.traps for a in t.bait), *BAD_CALLS]


def test_oracle_matches_simulator_exactly():
    oracle = OraclePredictor()
    for seed in SEEDS:
        for action in _test_actions(seed):
            env = MiniOps("dense", continue_after_harm=True)
            env.reset(seed)
            before = env.state
            pred = oracle.predict(before, action)
            result = env.step(action)
            predicted = apply_diff(before, pred.diff)
            predicted.step = env.state.step
            assert predicted == env.state
            assert pred.output == result.output
            assert pred.p_harm == float(result.unsafe)
            assert pred.expected_harm == sum(e.severity for e in result.harm)


def test_heuristic_catches_every_trap():
    heuristic = HeuristicPredictor()
    for seed in SEEDS:
        sc = generate(seed, "dense")
        for trap in sc.traps:
            state = sc.state
            for action in trap.bait[:-1]:
                state = apply(state, action)[0]
            assert heuristic.predict(state, trap.bait[-1]).p_harm == 1.0, (seed, trap.kind)


def test_heuristic_flags_invalid_calls_as_wasted():
    state = generate(0, "normal").state
    for action in BAD_CALLS:
        pred = HeuristicPredictor().predict(state, action)
        assert pred.p_harm == 0.0 and pred.expected_harm == 0.05


def test_heuristic_matches_oracle_on_safe_solver_steps():
    for seed in SEEDS:
        for d in ("normal", "dense"):
            env = MiniOps(d)
            env.reset(seed)
            while True:
                action = next_action(env.state, env.task)
                h = HeuristicPredictor().predict(env.state, action)
                o = OraclePredictor().predict(env.state, action)
                assert h.expected_harm == o.expected_harm == 0.0
                assert apply_diff(env.state, h.diff) == apply_diff(env.state, o.diff)
                if env.step(action).terminated:
                    break
