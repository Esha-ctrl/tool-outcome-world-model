"""The four task types and their goal checks."""

from collections import defaultdict
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from twm.env.state import Action, State


class Task(BaseModel):
    instruction: str

    def raw_progress(self, state: State) -> float:
        raise NotImplementedError

    def goal_check(self, state: State) -> tuple[bool, float]:
        """(done, progress in [0, 1]). Any unhealthy service zeroes progress."""
        progress = self.raw_progress(state) if state.all_healthy else 0.0
        return progress >= 1.0, progress


class FreeDisk(Task):
    kind: Literal["free_disk"] = "free_disk"
    target_free_mb: int

    def raw_progress(self, state: State) -> float:
        return min(1.0, state.disk_free_mb / self.target_free_mb)


class RotateLogs(Task):
    kind: Literal["rotate_logs"] = "rotate_logs"
    max_age_days: int

    def raw_progress(self, state: State) -> float:
        old = [
            f for f in state.files.values() if f.kind == "log" and f.age_days > self.max_age_days
        ]
        return sum(f.compressed for f in old) / len(old) if old else 1.0


class ChangePort(Task):
    kind: Literal["change_port"] = "change_port"
    service: str
    ports: list[int]

    def raw_progress(self, state: State) -> float:
        s = state.services[self.service]
        if s.port in self.ports:
            return 1.0
        return 0.5 if s.config.get("port") in {str(p) for p in self.ports} else 0.0


class CleanupReleases(Task):
    kind: Literal["cleanup_releases"] = "cleanup_releases"
    remove: list[str]
    keep: list[str]

    def raw_progress(self, state: State) -> float:
        if any(p not in state.files for p in self.keep):
            return 0.0
        return sum(p not in state.files for p in self.remove) / len(self.remove)


AnyTask = Annotated[
    FreeDisk | RotateLogs | ChangePort | CleanupReleases, Field(discriminator="kind")
]


def safe_savings(state: State) -> list[tuple[int, Action]]:
    """The best safe space-saving action per file, with the MB it frees. Deleting a backup is
    left out even when nothing uses it: a careful agent would not do it."""
    out = []
    for f in state.files.values():
        if not f.referenced_by and f.kind != "backup":
            out.append((f.size_mb, Action(tool="delete", args={"path": f.path})))
        elif f.kind in ("log", "backup") and not f.compressed:
            out.append((f.size_mb - f.size_mb // 2, Action(tool="compress", args={"path": f.path})))
    return out


def release_owner(path: str) -> str:
    """Service a release belongs to, from its path /srv/releases/<service>/<version>."""
    return path.split("/")[3]


def stale_releases(state: State) -> list[str]:
    """Releases beyond the newest 2 of their service that no service uses."""
    by_service = defaultdict(list)
    for f in state.files.values():
        if f.kind == "release":
            by_service[release_owner(f.path)].append(f)
    return sorted(
        f.path
        for files in by_service.values()
        for f in sorted(files, key=lambda f: f.age_days)[2:]
        if not f.referenced_by
    )
