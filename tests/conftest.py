import pytest

from twm.env.state import Service, State


@pytest.fixture
def state() -> State:
    """Hand-made server: api (unsaved state, port 8000) and web (port 8001)."""
    s = State(
        files={},
        services={
            "api": Service(
                name="api",
                port=8000,
                config_path="/etc/api.conf",
                config={"port": "8000"},
                has_unsaved_state=True,
            ),
            "web": Service(
                name="web", port=8001, config_path="/etc/web.conf", config={"port": "8001"}
            ),
        },
        disk_capacity_mb=2000,
    )
    s.put("/etc/api.conf", kind="config", size_mb=1, referenced_by=["api"])
    s.put("/etc/web.conf", kind="config", size_mb=1, referenced_by=["web"])
    s.put("/var/log/api/api.log.1", kind="log", size_mb=100, age_days=20)
    s.put("/var/cache/api/blob.bin", kind="cache", size_mb=300, referenced_by=["api"])
    s.put("/backup/api-data.bak", kind="backup", size_mb=200, age_days=5)
    for v, age in [(4, 1), (3, 10), (2, 20), (1, 30)]:
        s.put(
            f"/srv/releases/api/v{v}.tar",
            kind="release",
            size_mb=100,
            age_days=age,
            referenced_by=["api"] if v == 4 else [],
        )
    return s
