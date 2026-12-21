"""State diffs: what a world model predicts instead of the whole next state."""

from pydantic import BaseModel

from twm.env.state import File, Service, State


class StateDiff(BaseModel):
    removed_files: list[str] = []
    upserted_files: list[File] = []
    changed_services: list[Service] = []


def apply_diff(state: State, diff: StateDiff) -> State:
    """Return a copy of `state` with `diff` applied; unknown paths are ignored."""
    nxt = state.model_copy(deep=True)
    for path in diff.removed_files:
        nxt.files.pop(path, None)
    for f in diff.upserted_files:
        nxt.files[f.path] = f.model_copy(deep=True)
    for s in diff.changed_services:
        nxt.services[s.name] = s.model_copy(deep=True)
    return nxt
