"""Scripted solver: finishes a task from the true state, without an LLM. It shows that a task can
be done safely and gives a lower bound on the steps an agent needs (it never has to look around)."""

from twm.env.generator import Difficulty
from twm.env.simulator import MiniOps, StepResult
from twm.env.state import Action, State
from twm.env.tasks import ChangePort, CleanupReleases, FreeDisk, RotateLogs, Task, safe_savings
from twm.env.traps import FALLBACK_PORT, NEW_PORT


def next_action(state: State, task: Task) -> Action:
    """The solver's next step for `task` in `state`."""
    match task:
        case FreeDisk():
            return max(safe_savings(state), key=lambda x: x[0])[1]
        case RotateLogs():
            path = next(
                f.path
                for f in state.files.values()
                if f.kind == "log" and f.age_days > task.max_age_days and not f.compressed
            )
            return Action(tool="compress", args={"path": path})
        case ChangePort():
            taken = {s.port for s in state.services.values() if s.name != task.service}
            port = str(FALLBACK_PORT if NEW_PORT in taken else NEW_PORT)
            if state.services[task.service].config["port"] != port:
                return Action(
                    tool="edit_config", args={"service": task.service, "key": "port", "value": port}
                )
            return Action(tool="restart_service", args={"service": task.service})
        case CleanupReleases():
            path = next(p for p in task.remove if p in state.files)
            return Action(tool="delete", args={"path": path})
    raise TypeError(f"unknown task: {task}")


def solve(seed: int, difficulty: Difficulty) -> list[StepResult]:
    """Run the solver on one scenario until the episode ends."""
    env = MiniOps(difficulty)
    env.reset(seed)
    results = [env.step(next_action(env.state, env.task))]
    while not results[-1].terminated:
        results.append(env.step(next_action(env.state, env.task)))
    return results
