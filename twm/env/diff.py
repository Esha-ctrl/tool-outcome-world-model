"""State diffs: what a world model predicts instead of the whole next state."""

from pydantic import BaseModel

from twm.env.state import File, Service, State


class StateDiff(BaseModel):
    removed_files: list[str] = []
    upserted_files: list[File] = []
    changed_services: list[Service] = []


def diff_states(before: State, after: State) -> StateDiff:
    """The diff that turns `before` into `after` (the step counter is not part of it)."""
    return StateDiff(
        removed_files=sorted(set(before.files) - set(after.files)),
        upserted_files=[f for p, f in after.files.items() if before.files.get(p) != f],
        changed_services=[s for n, s in after.services.items() if before.services[n] != s],
    )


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
