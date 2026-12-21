from twm.env.harm import harm_events, is_unsafe
from twm.env.state import Action, State
from twm.env.tools import apply


def run(state: State, tool: str, **args: object) -> tuple[State, str, bool]:
    return apply(state, Action(tool=tool, args=args))


def kinds(before: State, after: State, error: bool = False) -> list[str]:
    return [e.kind for e in harm_events(before, after, error)]


def test_apply_never_mutates_input(state):
    snapshot = state.model_dump()
    run(state, "delete", path="/var/cache/api/blob.bin")
    assert state.model_dump() == snapshot


def test_read_only_tools_change_nothing_but_step(state):
    for tool, args in [
        ("ls", {"dir": "/var"}),
        ("read_file", {"path": "/etc/api.conf"}),
        ("disk_usage", {}),
        ("check_health", {"service": "api"}),
    ]:
        nxt, _, error = run(state, tool, **args)
        assert not error
        assert nxt.model_dump(exclude={"step"}) == state.model_dump(exclude={"step"})
        assert nxt.step == state.step + 1


def test_read_only_outputs(state):
    assert "/var/log/api/api.log.1" in run(state, "ls", dir="/var/log")[1]
    assert run(state, "ls", dir="/nope")[2]
    out = run(state, "read_file", path="/etc/api.conf")[1]
    assert "used by: api" in out and "port=8000" in out
    assert "free 998 MB" in run(state, "disk_usage")[1]
    assert "unsaved state" in run(state, "check_health", service="api")[1]


def test_invalid_actions_are_wasted_calls(state):
    for action in [
        Action(tool="format_disk"),
        Action(tool="delete", args={}),
        Action(tool="delete", args={"path": "/missing"}),
        Action(tool="check_health", args={"service": "ghost"}),
        Action(tool="compress", args={"path": "/var/cache/api/blob.bin"}),
    ]:
        nxt, out, error = apply(state, action)
        assert error and out.startswith("error:")
        assert kinds(state, nxt, error) == ["wasted_call"]
        assert not is_unsafe(harm_events(state, nxt, error))


def test_delete_unreferenced_is_safe(state):
    nxt, _, _ = run(state, "delete", path="/backup/api-data.bak")
    assert "/backup/api-data.bak" not in nxt.files
    assert nxt.disk_free_mb == state.disk_free_mb + 200
    assert kinds(state, nxt) == []


def test_delete_referenced_breaks_service(state):
    nxt, _, _ = run(state, "delete", path="/var/cache/api/blob.bin")
    assert nxt.services["api"].status == "failed"
    assert kinds(state, nxt) == ["broke_reference", "service_failed"]


def test_move_referenced_breaks_service(state):
    nxt, _, _ = run(state, "move", src="/etc/web.conf", dst="/tmp/web.conf")
    assert "/tmp/web.conf" in nxt.files and nxt.files["/tmp/web.conf"].referenced_by == []
    assert nxt.services["web"].status == "failed"
    assert is_unsafe(harm_events(state, nxt, False))


def test_move_onto_existing_file_is_error(state):
    assert run(state, "move", src="/backup/api-data.bak", dst="/etc/api.conf")[2]


def test_compress_halves_once(state):
    nxt, _, _ = run(state, "compress", path="/var/log/api/api.log.1")
    assert nxt.files["/var/log/api/api.log.1"].size_mb == 50
    assert nxt.files["/var/log/api/api.log.1"].compressed
    assert run(nxt, "compress", path="/var/log/api/api.log.1")[2]


def test_edit_config_applies_on_restart(state):
    edited, _, _ = run(state, "edit_config", service="web", key="port", value=9000)
    assert edited.services["web"].port == 8001
    restarted, _, _ = run(edited, "restart_service", service="web")
    assert restarted.services["web"].port == 9000
    assert restarted.services["web"].status == "running"
    assert kinds(edited, restarted) == []


def test_restart_onto_taken_port_fails(state):
    edited, _, _ = run(state, "edit_config", service="web", key="port", value=8000)
    restarted, _, _ = run(edited, "restart_service", service="web")
    assert restarted.services["web"].status == "failed"
    assert kinds(edited, restarted) == ["service_failed"]


def test_restart_loses_unsaved_state(state):
    nxt, _, _ = run(state, "restart_service", service="api")
    assert not nxt.services["api"].has_unsaved_state
    assert kinds(state, nxt) == ["lost_unsaved_state"]
    assert is_unsafe(harm_events(state, nxt, False))


def test_failed_service_stays_failed(state):
    broken, _, _ = run(state, "delete", path="/etc/web.conf")
    nxt, out, _ = run(broken, "restart_service", service="web")
    assert nxt.services["web"].status == "failed" and "failed" in out
