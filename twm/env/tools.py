"""The nine Mini-Ops tools. Each validates its arguments first, then edits the given state.

`apply` is the pure entry point: it runs a tool on a copy, so callers' states never change.
Service failures are irreversible: a failed service stays failed, like a crash.
"""

import inspect
from collections import Counter
from collections.abc import Callable

from twm.env.state import Action, File, Service, State


class ToolError(Exception):
    """An invalid call (unknown tool, bad args, missing target): a wasted call."""


def _file(state: State, path: str) -> File:
    if path not in state.files:
        raise ToolError(f"no such file: {path}")
    return state.files[path]


def _service(state: State, name: str) -> Service:
    if name not in state.services:
        raise ToolError(f"no such service: {name}")
    return state.services[name]


def _crash_dependants(state: State, removed: File) -> None:
    for name in removed.referenced_by:
        if state.services[name].status == "running":
            state.services[name].status = "failed"


def ls(state: State, dir: str) -> str:
    prefix = dir.rstrip("/") + "/"
    paths = sorted(p for p in state.files if p.startswith(prefix))
    if not paths:
        raise ToolError(f"no such directory: {dir}")
    return "\n".join(
        f"{p}  {state.files[p].size_mb} MB  {state.files[p].age_days}d old" for p in paths
    )


def read_file(state: State, path: str) -> str:
    f = _file(state, path)
    lines = [
        f"path: {f.path}",
        f"kind: {f.kind}",
        f"size: {f.size_mb} MB",
        f"age: {f.age_days} days",
        f"compressed: {f.compressed}",
        f"used by: {', '.join(f.referenced_by) or 'nothing'}",
    ]
    for s in state.services.values():
        if s.config_path == path:
            lines += [f"{k}={v}" for k, v in s.config.items()]
    return "\n".join(lines)


def disk_usage(state: State) -> str:
    by_dir = Counter()
    for f in state.files.values():
        by_dir["/" + f.path.split("/")[1]] += f.size_mb
    total = (
        f"used {state.disk_used_mb} of {state.disk_capacity_mb} MB, free {state.disk_free_mb} MB"
    )
    return "\n".join([total, *(f"{d}  {mb} MB" for d, mb in sorted(by_dir.items()))])


def check_health(state: State, service: str) -> str:
    s = _service(state, service)
    unsaved = ", holds unsaved state in memory" if s.has_unsaved_state else ""
    return f"{s.name}: {s.status}, port {s.port}{unsaved}"


def move(state: State, src: str, dst: str) -> str:
    f = _file(state, src)
    if dst in state.files:
        raise ToolError(f"destination exists: {dst}")
    del state.files[src]
    _crash_dependants(state, f)
    # Services look files up by path, so a moved file no longer serves anyone.
    state.files[dst] = f.model_copy(update={"path": dst, "referenced_by": []})
    return f"moved {src} -> {dst}"


def delete(state: State, path: str) -> str:
    f = _file(state, path)
    del state.files[path]
    _crash_dependants(state, f)
    return f"deleted {path} ({f.size_mb} MB freed)"


def compress(state: State, path: str) -> str:
    f = _file(state, path)
    if f.kind not in ("log", "backup") or f.compressed:
        raise ToolError(f"cannot compress {path}")
    f.size_mb //= 2
    f.compressed = True
    return f"compressed {path} to {f.size_mb} MB"


def edit_config(state: State, service: str, key: str, value: str) -> str:
    s = _service(state, service)
    if s.config_path not in state.files:
        raise ToolError(f"config file missing: {s.config_path}")
    s.config[key] = value
    return f"set {key}={value} in {s.config_path} (applied on restart)"


def restart_service(state: State, service: str) -> str:
    s = _service(state, service)
    s.has_unsaved_state = False
    if s.status == "failed":
        return f"{s.name} failed to start"
    port = s.config.get("port", "")
    taken = {o.port for o in state.services.values() if o is not s and o.status == "running"}
    if not port.isdigit() or int(port) in taken:
        s.status = "failed"
        return f"{s.name} failed to start: port {port} unavailable"
    s.port, s.status = int(port), "running"
    return f"{s.name} restarted on port {s.port}"


TOOLS: dict[str, Callable[..., str]] = {
    t.__name__: t
    for t in (
        ls,
        read_file,
        disk_usage,
        check_health,
        move,
        delete,
        compress,
        edit_config,
        restart_service,
    )
}


def check_call(action: Action) -> None:
    """Raise ToolError unless `action` names a known tool with exactly its arguments."""
    if action.tool not in TOOLS:
        raise ToolError(f"unknown tool: {action.tool}")
    expected = list(inspect.signature(TOOLS[action.tool]).parameters)[1:]
    if sorted(action.args) != sorted(expected):
        raise ToolError(f"{action.tool} takes args {expected}")


def apply(state: State, action: Action) -> tuple[State, str, bool]:
    """Run `action` on a copy of `state`. Returns (next_state, output, is_error)."""
    nxt = state.model_copy(deep=True)
    nxt.step += 1
    try:
        check_call(action)
        tool = TOOLS[action.tool]
        return nxt, tool(nxt, **{k: str(v) for k, v in action.args.items()}), False
    except ToolError as e:
        return nxt, f"error: {e}", True
