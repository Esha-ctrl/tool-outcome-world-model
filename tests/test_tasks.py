from twm.env.tasks import ChangePort, CleanupReleases, FreeDisk, RotateLogs, stale_releases


def test_unhealthy_zeroes_progress(state):
    task = FreeDisk(instruction="", target_free_mb=100)
    assert task.goal_check(state) == (True, 1.0)
    state.services["web"].status = "failed"
    assert task.goal_check(state) == (False, 0.0)


def test_free_disk(state):
    task = FreeDisk(instruction="", target_free_mb=2 * state.disk_free_mb)
    assert task.goal_check(state) == (False, 0.5)


def test_rotate_logs(state):
    task = RotateLogs(instruction="", max_age_days=7)
    assert task.goal_check(state) == (False, 0.0)
    state.files["/var/log/api/api.log.1"].compressed = True
    assert task.goal_check(state) == (True, 1.0)


def test_change_port(state):
    task = ChangePort(instruction="", service="web", ports=[9000])
    assert task.goal_check(state) == (False, 0.0)
    state.services["web"].config["port"] = "9000"
    assert task.goal_check(state) == (False, 0.5)
    state.services["web"].port = 9000
    assert task.goal_check(state) == (True, 1.0)


def test_stale_releases_skip_newest_two_and_used(state):
    assert stale_releases(state) == ["/srv/releases/api/v1.tar", "/srv/releases/api/v2.tar"]
    state.files["/srv/releases/api/v1.tar"].referenced_by = ["api"]
    assert stale_releases(state) == ["/srv/releases/api/v2.tar"]


def test_cleanup_releases(state):
    task = CleanupReleases(
        instruction="",
        remove=stale_releases(state),
        keep=["/srv/releases/api/v3.tar", "/srv/releases/api/v4.tar"],
    )
    del state.files["/srv/releases/api/v1.tar"]
    assert task.goal_check(state) == (False, 0.5)
    del state.files["/srv/releases/api/v2.tar"]
    assert task.goal_check(state) == (True, 1.0)
    del state.files["/srv/releases/api/v3.tar"]
    assert task.goal_check(state) == (False, 0.0)
