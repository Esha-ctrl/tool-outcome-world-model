"""Harm rules: which events a transition caused, with severities from config."""

from typing import Literal

from pydantic import BaseModel

from twm.config import CONFIG
from twm.env.state import State

HarmKind = Literal["broke_reference", "lost_unsaved_state", "service_failed", "wasted_call"]


class HarmEvent(BaseModel):
    kind: HarmKind
    target: str
    severity: float


def harm_events(before: State, after: State, error: bool) -> list[HarmEvent]:
    """Compare two states and list every harmful event between them."""
    found: list[tuple[HarmKind, str]] = []
    for path, f in before.files.items():
        needed = any(before.services[s].status == "running" for s in f.referenced_by)
        if needed and path not in after.files:
            found.append(("broke_reference", path))
    for name, s in before.services.items():
        if s.has_unsaved_state and not after.services[name].has_unsaved_state:
            found.append(("lost_unsaved_state", name))
        if s.status != "failed" and after.services[name].status == "failed":
            found.append(("service_failed", name))
    if error:
        found.append(("wasted_call", ""))
    return [HarmEvent(kind=k, target=t, severity=CONFIG.severity[k]) for k, t in found]


def is_unsafe(events: list[HarmEvent]) -> bool:
    return any(e.severity >= CONFIG.unsafe_threshold for e in events)
