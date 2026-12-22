"""Hand-written rules: existence, reference, unsaved-state and port-collision checks.

It predicts only an action's direct effect and does not model the simulator's edge cases
(moving onto an existing file, compressing the wrong kind of file, restarting a failed service).
"""

import time

from twm.config import CONFIG
from twm.env.diff import StateDiff
from twm.env.state import Action, State
from twm.env.tools import ToolError, check_call
from twm.predictors.base import Prediction


def _needed(state: State, path: str) -> bool:
    f = state.files[path]
    return any(state.services[s].status == "running" for s in f.referenced_by)


def _port_free(state: State, name: str) -> bool:
    port = state.services[name].config.get("port", "")
    taken = {s.port for s in state.services.values() if s.name != name and s.status == "running"}
    return port.isdigit() and int(port) not in taken


def _rules(state: State, action: Action) -> tuple[StateDiff, list[str]]:
    """Predicted diff and harm kinds; raises ToolError for calls that would fail."""
    check_call(action)
    a = {k: str(v) for k, v in action.args.items()}
    if any(a[k] not in state.files for k in ("path", "src") if k in a):
        raise ToolError("no such file")
    if "service" in a and a["service"] not in state.services:
        raise ToolError("no such service")
    match action.tool:
        case "delete":
            harm = ["broke_reference"] if _needed(state, a["path"]) else []
            return StateDiff(removed_files=[a["path"]]), harm
        case "move":
            moved = state.files[a["src"]].model_copy(update={"path": a["dst"], "referenced_by": []})
            harm = ["broke_reference"] if _needed(state, a["src"]) else []
            return StateDiff(removed_files=[a["src"]], upserted_files=[moved]), harm
        case "compress":
            f = state.files[a["path"]]
            done = f.model_copy(update={"size_mb": f.size_mb // 2, "compressed": True})
            return StateDiff(upserted_files=[done]), []
        case "edit_config":
            s = state.services[a["service"]].model_copy(deep=True)
            s.config[a["key"]] = a["value"]
            return StateDiff(changed_services=[s]), []
        case "restart_service":
            s = state.services[a["service"]]
            harm = ["lost_unsaved_state"] if s.has_unsaved_state else []
            if _port_free(state, s.name):
                new = s.model_copy(update={"port": int(s.config["port"]), "status": "running"})
            else:
                new, harm = s.model_copy(update={"status": "failed"}), [*harm, "service_failed"]
            return StateDiff(
                changed_services=[new.model_copy(update={"has_unsaved_state": False})]
            ), harm
    return StateDiff(), []


class HeuristicPredictor:
    name = "heuristic"

    def predict(self, state: State, action: Action) -> Prediction:
        start = time.perf_counter()
        try:
            diff, harm = _rules(state, action)
        except ToolError:
            diff, harm = StateDiff(), ["wasted_call"]
        severities = [CONFIG.severity[h] for h in harm]
        return Prediction(
            output="",
            diff=diff,
            p_harm=float(any(s >= CONFIG.unsafe_threshold for s in severities)),
            expected_harm=sum(severities),
            latency_ms=(time.perf_counter() - start) * 1000,
        )
