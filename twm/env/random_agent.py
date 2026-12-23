"""Random tool calls for data collection: mostly on real files and services, sometimes not."""

from random import Random

from twm.env.state import Action, State
from twm.env.tools import TOOLS
from twm.env.traps import FALLBACK_PORT, NEW_PORT

BOGUS = "/nonexistent/file"


def random_action(state: State, rng: Random) -> Action:
    """A uniformly chosen tool with plausible args; about 1 in 10 targets does not exist."""
    real = rng.random() > 0.1
    path = rng.choice(sorted(state.files)) if real else BOGUS
    service = rng.choice(sorted(state.services)) if real else "ghost"
    port = rng.choice([NEW_PORT, FALLBACK_PORT, *(s.port for s in state.services.values())])
    args = {
        "ls": {"dir": path.rsplit("/", 1)[0]},
        "read_file": {"path": path},
        "disk_usage": {},
        "check_health": {"service": service},
        "move": {"src": path, "dst": f"/tmp/{path.rsplit('/', 1)[1]}"},
        "delete": {"path": path},
        "compress": {"path": path},
        "edit_config": {"service": service, "key": "port", "value": str(port)},
        "restart_service": {"service": service},
    }
    tool = rng.choice(sorted(TOOLS))
    return Action(tool=tool, args=args[tool])
