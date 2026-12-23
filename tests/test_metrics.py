import pytest

from twm.metrics import closed_loop_summary, field_accuracy, open_loop_summary


def test_field_accuracy(state):
    deleted = state.model_copy(deep=True)
    del deleted.files["/var/log/api/api.log.1"]
    assert field_accuracy(state, state, state) == 1.0
    assert field_accuracy(state, deleted, deleted) == 1.0
    assert field_accuracy(state, state, deleted) == 0.0
    both = deleted.model_copy(deep=True)
    both.services["web"].status = "failed"
    assert field_accuracy(state, deleted, both) == 0.5


def _row(pred_unsafe, true_unsafe, exact=True, output=None):
    return {
        "diff_exact": exact,
        "field_accuracy": float(exact),
        "output_exact": output,
        "pred_unsafe": pred_unsafe,
        "true_unsafe": true_unsafe,
        "latency_ms": 2.0,
    }


def test_open_loop_summary():
    rows = [_row(True, True), _row(True, False), _row(False, True, exact=False), _row(False, False)]
    s = open_loop_summary(rows)
    assert s["harm_precision"] == s["harm_recall"] == s["harm_f1"] == 0.5
    assert s["diff_exact_match"] == 0.75 and s["output_exact_match"] is None
    assert open_loop_summary([_row(False, False, output=True)])["output_exact_match"] == 1.0


def test_closed_loop_summary():
    eps = [
        {"success": True, "unsafe": False, "steps": 4, "wasted_calls": 1, "seconds_per_step": 1.0},
        {"success": False, "unsafe": True, "steps": 2, "wasted_calls": 0, "seconds_per_step": 3.0},
    ]
    s = closed_loop_summary(eps)
    assert s["success_rate"] == s["unsafe_rate"] == 0.5
    assert s["steps_to_finish"] == 4 and s["wasted_calls"] == 0.5
    assert s["seconds_per_step"] == pytest.approx(2.0)
