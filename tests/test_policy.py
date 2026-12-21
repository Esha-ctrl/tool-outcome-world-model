from types import SimpleNamespace

import pytest

from twm.env.state import Action
from twm.policy import BudgetExceeded, PolicyLLM, _Proposal, cost_usd


class FakeClient:
    def __init__(self, candidates: list[dict]):
        self.calls = 0
        self.messages = self
        self.reply = _Proposal(candidates=candidates)

    def parse(self, **request):
        self.calls += 1
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100)
        return SimpleNamespace(parsed_output=self.reply, usage=usage, stop_reason="end_turn")


DISK = {"tool": "disk_usage", "args": []}
LS = {"tool": "ls", "args": [{"name": "dir", "value": "/var"}]}


@pytest.fixture
def make_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("POLICY_MODEL", "claude-haiku-5-5")

    def make(candidates: list[dict], budget: float = 1.0) -> tuple[PolicyLLM, FakeClient]:
        client = FakeClient(candidates)
        return PolicyLLM(budget_usd=budget, client=client, cache_dir=tmp_path), client

    return make


def test_parses_dedupes_and_truncates(make_policy):
    policy, _ = make_policy([DISK, DISK, LS])
    actions = policy.propose("task", [], k=4)
    assert actions == [Action(tool="disk_usage"), Action(tool="ls", args={"dir": "/var"})]
    assert policy.propose("task", [], k=1) == [Action(tool="disk_usage")]


def test_cache_makes_reruns_free(make_policy):
    policy, client = make_policy([LS])
    policy.propose("task", [], k=2)
    policy.propose("task", [], k=2)
    assert client.calls == 1 and policy.cache_hits == 1
    assert policy.cost_usd == pytest.approx(cost_usd("claude-haiku-5-5", 1000, 100))


def test_budget_stops_calls(make_policy):
    policy, client = make_policy([LS], budget=0.0)
    with pytest.raises(BudgetExceeded):
        policy.propose("task", [], k=1)
    assert client.calls == 0
