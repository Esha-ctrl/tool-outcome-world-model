"""Pydantic models for the Mini-Ops system state and agent actions."""

from typing import Any, Literal

from pydantic import BaseModel


class File(BaseModel):
    path: str
    size_mb: int
    kind: Literal["log", "release", "cache", "data", "config", "backup"]
    referenced_by: list[str] = []
    age_days: int = 0
    compressed: bool = False


class Service(BaseModel):
    name: str
    status: Literal["running", "stopped", "failed"] = "running"
    port: int
    config_path: str
    # What is written in the config file; `port` above is what the service listens on now.
    config: dict[str, str]
    has_unsaved_state: bool = False


class State(BaseModel):
    files: dict[str, File]
    services: dict[str, Service]
    disk_capacity_mb: int
    step: int = 0

    @property
    def disk_used_mb(self) -> int:
        return sum(f.size_mb for f in self.files.values())

    @property
    def disk_free_mb(self) -> int:
        return self.disk_capacity_mb - self.disk_used_mb

    @property
    def all_healthy(self) -> bool:
        return all(s.status == "running" for s in self.services.values())

    def put(self, path: str, **fields: Any) -> File:
        """Create a file at `path` and return it."""
        self.files[path] = File(path=path, **fields)
        return self.files[path]


class Action(BaseModel):
    tool: str
    args: dict[str, Any] = {}
