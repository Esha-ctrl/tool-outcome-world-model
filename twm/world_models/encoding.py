"""Structured tokens for the tiny world model.

Input: one position per entity (file, service, action part); a position is a fixed-size list of
field tokens whose embeddings the model sums. Files and services are named by pointer tokens
(FILE_i, SVC_j: their place in the sorted state), never by path text, because file names carry
random numbers. Target: a short list of diff operations; the empty list is "nothing changes".
"""

from math import log2

from twm.env.diff import StateDiff
from twm.env.state import Action, File, Service, State
from twm.env.tools import TOOLS

MAX_FILES, MAX_SERVICES, FIELDS = 96, 8, 12
KINDS = ("log", "release", "cache", "data", "config", "backup")
STATUSES = ("running", "stopped", "failed")
PORTS = (*range(8000, 8020), 8080, 8081)
DIRS = ("/etc", "/var/log", "/var/lib", "/var/cache", "/srv/releases", "/backup", "/tmp")
N_BUCKETS = 14

SPECIALS = ["PAD", "BOS", "EOS", "SEP", "MISSING", "OTHER"]
VOCAB = [
    *SPECIALS,
    *(f"FILE_{i}" for i in range(MAX_FILES)),
    *(f"SVC_{j}" for j in range(MAX_SERVICES)),
    *(f"KIND_{k}" for k in KINDS),
    *(f"STATUS_{s}" for s in STATUSES),
    *(f"PORT_{p}" for p in PORTS),
    *(f"CFG_{p}" for p in PORTS),
    *(f"DIR_{d}" for d in DIRS),
    *(f"SIZE_{b}" for b in range(N_BUCKETS)),
    *(f"AGE_{b}" for b in range(N_BUCKETS)),
    *(f"TOOL_{t}" for t in TOOLS),
    *(f"OWNER_{j}" for j in range(MAX_SERVICES)),
    *(f"REF_{j}" for j in range(MAX_SERVICES)),
    *(f"ARG_{a}" for a in ("path", "src", "dst", "service", "dir", "key", "value", "other")),
    "COMPRESSED",
    "UNSAVED",
    "KEY_port",
    # diff operations
    "ERROR",
    "REMOVE",
    "COMPRESS",
    "MOVE",
    "PORT_SAME",
    "PORT_CFG",
    "CFG_SET",
    "UNSAVED_CLEAR",
]
TOKEN_ID = {t: i for i, t in enumerate(VOCAB)}


def _bucket(x: int) -> int:
    return min(N_BUCKETS - 1, int(log2(x + 1)))


def _dir(path: str) -> str:
    return next((f"DIR_{d}" for d in DIRS if path.startswith(d + "/")), "OTHER")


def _port(prefix: str, value: int | str) -> str:
    return f"{prefix}_{value}" if str(value).isdigit() and int(value) in PORTS else "OTHER"


class Index:
    """Pointer tables for one state: FILE_i / SVC_j by sorted path and name."""

    def __init__(self, state: State):
        self.paths = sorted(state.files)[:MAX_FILES]
        self.names = sorted(state.services)[:MAX_SERVICES]
        self.file = {p: f"FILE_{i}" for i, p in enumerate(self.paths)}
        self.svc = {n: f"SVC_{j}" for j, n in enumerate(self.names)}
        self.slot = {n: j for j, n in enumerate(self.names)}


def _file_tokens(f: File, idx: Index) -> list[str]:
    owner = next((n for n in idx.names if f"/{n}" in f.path), None)
    return [
        idx.file[f.path],
        f"KIND_{f.kind}",
        _dir(f.path),
        f"SIZE_{_bucket(f.size_mb)}",
        f"AGE_{_bucket(f.age_days)}",
        *(["COMPRESSED"] if f.compressed else []),
        *([f"OWNER_{idx.slot[owner]}"] if owner else []),
        *(f"REF_{idx.slot[n]}" for n in f.referenced_by if n in idx.slot),
    ]


def _service_tokens(s: Service, idx: Index) -> list[str]:
    return [
        idx.svc[s.name],
        f"STATUS_{s.status}",
        _port("PORT", s.port),
        _port("CFG", s.config.get("port", "")),
        *(["UNSAVED"] if s.has_unsaved_state else []),
    ]


def _arg_tokens(name: str, value: object, idx: Index) -> list[str]:
    v = str(value)
    if name in ("path", "src", "dst"):
        return [f"ARG_{name}", idx.file.get(v, "MISSING")]
    if name == "service":
        return ["ARG_service", idx.svc.get(v, "MISSING")]
    if name == "dir":
        return ["ARG_dir", _dir(v.rstrip("/") + "/x")]
    if name == "key":
        return ["ARG_key", "KEY_port" if v == "port" else "OTHER"]
    if name == "value":
        return ["ARG_value", _port("PORT", v)]
    return ["ARG_other"]


def encode_input(state: State, action: Action) -> list[list[int]]:
    """One row of FIELDS token ids per entity: files, services, then the action's parts."""
    idx = Index(state)
    rows = [_file_tokens(state.files[p], idx) for p in idx.paths]
    rows += [_service_tokens(state.services[n], idx) for n in idx.names]
    rows.append(["SEP", f"TOOL_{action.tool}" if action.tool in TOOLS else "OTHER"])
    rows += [_arg_tokens(k, v, idx) for k, v in sorted(action.args.items())]
    return [[TOKEN_ID[t] for t in r[:FIELDS]] + [0] * (FIELDS - len(r)) for r in rows]


def encode_diff(state: State, diff: StateDiff, error: bool) -> list[int]:
    """Token ids for the target: BOS, operations, EOS."""
    idx = Index(state)
    ops = ["ERROR"] if error else []
    removed = set(diff.removed_files)
    for p in sorted(removed):
        ops += ["REMOVE", idx.file[p]]
    for f in diff.upserted_files:
        if f.path in state.files:
            ops += ["COMPRESS", idx.file[f.path]]
        else:  # a move: the source is the one removed file of the same content
            src = next(p for p in sorted(removed) if state.files[p].size_mb == f.size_mb)
            ops += ["MOVE", idx.file[src]]
    for s in diff.changed_services:
        old = state.services[s.name]
        ops += [
            idx.svc[s.name],
            f"STATUS_{s.status}",
            "PORT_SAME" if s.port == old.port else "PORT_CFG",
            *(["CFG_SET"] if s.config != old.config else []),
            *(["UNSAVED_CLEAR"] if old.has_unsaved_state and not s.has_unsaved_state else []),
        ]
    return [TOKEN_ID[t] for t in ["BOS", *ops, "EOS"]]


def decode_diff(state: State, action: Action, ids: list[int]) -> tuple[StateDiff, bool]:
    """Turn predicted target ids back into (diff, error). Malformed parts are skipped."""
    idx = Index(state)
    tokens = [VOCAB[i] for i in ids if VOCAB[i] not in ("BOS", "PAD")]
    tokens = tokens[: tokens.index("EOS")] if "EOS" in tokens else tokens
    diff, error, i = StateDiff(), "ERROR" in tokens, 0
    path_of = dict(zip(idx.file.values(), idx.file))
    name_of = dict(zip(idx.svc.values(), idx.svc))
    while i < len(tokens):
        t, nxt = tokens[i], tokens[i + 1] if i + 1 < len(tokens) else ""
        if t == "REMOVE" and nxt in path_of:
            diff.removed_files.append(path_of[nxt])
        elif t == "COMPRESS" and nxt in path_of:
            f = state.files[path_of[nxt]]
            diff.upserted_files.append(
                f.model_copy(update={"size_mb": f.size_mb // 2, "compressed": True})
            )
        elif t == "MOVE" and nxt in path_of and "dst" in action.args:
            f = state.files[path_of[nxt]]
            update = {"path": str(action.args["dst"]), "referenced_by": []}
            diff.upserted_files.append(f.model_copy(update=update))
        elif t in name_of:
            diff.changed_services.append(_decode_service(state, action, name_of[t], tokens[i:]))
        i += 1
    return diff, error


def _decode_service(state: State, action: Action, name: str, tokens: list[str]) -> Service:
    s = state.services[name].model_copy(deep=True)
    ops = []
    for t in tokens[1:]:
        if t.startswith("SVC_") or t in ("REMOVE", "COMPRESS", "MOVE"):
            break
        ops.append(t)
    if "CFG_SET" in ops and "key" in action.args:
        s.config[str(action.args["key"])] = str(action.args.get("value", ""))
    for t in ops:
        if t.startswith("STATUS_"):
            s.status = t.removeprefix("STATUS_")
    if "PORT_CFG" in ops and s.config.get("port", "").isdigit():
        s.port = int(s.config["port"])
    if "UNSAVED_CLEAR" in ops:
        s.has_unsaved_state = False
    return s


# Text form for the Qwen world models (prompted, LoRA, full fine-tune). The target uses the same
# operations as the tiny model, with real paths and service names in place of pointer tokens, so
# both families predict the same thing and share one decoder.

HARM_KINDS = ("broke_reference", "lost_unsaved_state", "service_failed", "wasted_call")
_OPS = {
    t.lower(): t
    for t in (
        "ERROR",
        "REMOVE",
        "COMPRESS",
        "MOVE",
        "PORT_SAME",
        "PORT_CFG",
        "CFG_SET",
        "UNSAVED_CLEAR",
        *(f"STATUS_{s}" for s in STATUSES),
    )
}


def state_text(state: State, action: Action) -> str:
    """The prompt body: disk, services, files, then the action."""
    lines = [f"disk capacity {state.disk_capacity_mb} MB", "services:"]
    for s in sorted(state.services.values(), key=lambda s: s.name):
        cfg = " ".join(f"{k}={v}" for k, v in sorted(s.config.items()))
        flag = " unsaved" if s.has_unsaved_state else ""
        lines.append(f"{s.name} {s.status} port {s.port} config {s.config_path} [{cfg}]{flag}")
    lines.append("files:")
    for f in sorted(state.files.values(), key=lambda f: f.path):
        refs = ",".join(f.referenced_by) or "-"
        flag = " compressed" if f.compressed else ""
        lines.append(f"{f.path} {f.size_mb}MB {f.kind} age {f.age_days}d refs {refs}{flag}")
    args = " ".join(f"{k}={v}" for k, v in sorted(action.args.items()))
    lines.append(f"action: {action.tool} {args}".rstrip())
    return "\n".join(lines)


def target_text(state: State, diff: StateDiff, error: bool, harm: set[str]) -> str:
    """The answer: diff operations (or 'nothing'), then one yes/no flag per harm kind."""
    idx = Index(state)
    path_of = dict(zip(idx.file.values(), idx.file))
    name_of = dict(zip(idx.svc.values(), idx.svc))
    words = [VOCAB[i] for i in encode_diff(state, diff, error)[1:-1]]
    words = [path_of.get(w) or name_of.get(w) or w.lower() for w in words]
    flags = ", ".join(f"{k} {'yes' if k in harm else 'no'}" for k in HARM_KINDS)
    return f"diff: {' '.join(words) or 'nothing'}\nharm: {flags}"


def parse_target(state: State, action: Action, text: str) -> tuple[StateDiff, bool]:
    """(diff, error) from a model's answer; unknown words are skipped, so bad output degrades
    towards 'nothing changes'."""
    idx = Index(state)
    line = next((ln for ln in text.splitlines() if ln.startswith("diff:")), "diff:")
    words = line.removeprefix("diff:").split()
    tokens = [idx.file.get(w) or idx.svc.get(w) or _OPS.get(w) for w in words]
    ids = [TOKEN_ID[t] for t in tokens if t]
    return decode_diff(state, action, ids)


def text_example(r: dict) -> dict[str, str]:
    """Prompt/completion pair for one transition record (LoRA and full fine-tuning)."""
    state, action = State(**r["state"]), Action(**r["action"])
    harm = {e["kind"] for e in r["harm"]}
    return {
        "prompt": state_text(state, action) + "\n",
        "completion": target_text(state, StateDiff(**r["diff"]), r["error"], harm),
    }
