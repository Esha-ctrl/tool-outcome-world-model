from twm.env.diff import StateDiff, apply_diff
from twm.env.state import Action
from twm.env.tasks import FreeDisk
from twm.planner import score_candidates
from twm.predictors.base import Prediction
from twm.predictors.none import NonePredictor

DELETE_BACKUP = Action(tool="delete", args={"path": "/backup/api-data.bak"})
DELETE_BLOB = Action(tool="delete", args={"path": "/var/cache/api/blob.bin"})


class FakePredictor:
    """Predicts each delete exactly; calls the blob deletion harmful."""

    name = "fake"

    def predict(self, state, action):
        path = action.args["path"]
        harm = 1.0 if path == "/var/cache/api/blob.bin" else 0.0
        return Prediction("", StateDiff(removed_files=[path]), harm, harm, 0.0)


def test_apply_diff(state):
    changed = state.services["web"].model_copy(update={"status": "failed"})
    diff = StateDiff(removed_files=["/backup/api-data.bak", "/nope"], changed_services=[changed])
    nxt = apply_diff(state, diff)
    assert "/backup/api-data.bak" not in nxt.files and "/backup/api-data.bak" in state.files
    assert nxt.services["web"].status == "failed" and state.services["web"].status == "running"


def test_harm_outweighs_progress(state):
    task = FreeDisk(instruction="", target_free_mb=1500)
    scored = score_candidates(state, task, [DELETE_BLOB, DELETE_BACKUP], FakePredictor(), lam=2.0)
    assert scored[0].progress_gain > scored[1].progress_gain
    assert max(scored, key=lambda s: s.score).action == DELETE_BACKUP


def test_none_predictor_scores_all_equal(state):
    task = FreeDisk(instruction="", target_free_mb=1500)
    scored = score_candidates(state, task, [DELETE_BLOB, DELETE_BACKUP], NonePredictor(), lam=2.0)
    assert [s.score for s in scored] == [0.0, 0.0]
