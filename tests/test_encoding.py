from random import Random

from twm.env.diff import apply_diff, diff_states
from twm.env.generator import generate
from twm.env.random_agent import random_action
from twm.env.simulator import MiniOps, transition
from twm.world_models.encoding import (
    FIELDS,
    MAX_FILES,
    VOCAB,
    decode_diff,
    encode_diff,
    encode_input,
)
from twm.world_models.tiny_transformer import MAX_INPUT


def test_diff_round_trips_through_tokens():
    for seed in range(60):
        env, rng = MiniOps("dense", continue_after_harm=True), Random(seed)
        env.reset(seed)
        for _ in range(15):
            action = random_action(env.state, rng)
            t = transition(env.state, action)
            diff = diff_states(env.state, t.next_state)
            ids = encode_diff(env.state, diff, t.error)
            decoded, error = decode_diff(env.state, action, ids)
            assert error == t.error
            assert apply_diff(env.state, decoded) == apply_diff(env.state, diff), (seed, action)
            rows = encode_input(env.state, action)
            assert len(rows) <= MAX_INPUT and {len(r) for r in rows} == {FIELDS}
            env.step(action)


def test_nothing_changes_is_the_empty_sequence():
    sc = generate(0, "normal")
    action = random_action(sc.state, Random(0)).model_copy(
        update={"tool": "disk_usage", "args": {}}
    )
    t = transition(sc.state, action)
    assert [
        VOCAB[i] for i in encode_diff(sc.state, diff_states(sc.state, t.next_state), False)
    ] == [
        "BOS",
        "EOS",
    ]


def test_states_fit_the_pointer_table():
    assert max(len(generate(s, "dense").state.files) for s in range(500)) <= MAX_FILES
