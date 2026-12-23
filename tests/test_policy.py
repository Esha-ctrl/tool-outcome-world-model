from types import SimpleNamespace

import pytest

from twm.config import CONFIG
from twm.env.state import Action
from twm.policy import BudgetExceeded, PolicyError, PolicyLLM, _Proposal, cost_usd


class FakeClient:
    def __init__(self, candidates: list[dict], cut_offs: int = 0, empty: bool = False):
        self.calls = 0
        self.cut_offs = cut_offs
        self.empty = empty  # cut off before any answer, instead of mid-JSON
        self.max_tokens = []
        self.messages = self
        self.reply = _Proposal(candidates=candidates)

    def parse(self, **request):
        self.calls += 1
        self.max_tokens.append(request["max_tokens"])
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100)
        if self.calls <= self.cut_offs:
            if self.empty:
                return SimpleNamespace(parsed_output=None, usage=usage, stop_reason="max_tokens")
            _Proposal.model_validate_json('{"candidates": [{"tool"')
        return SimpleNamespace(parsed_output=self.reply, usage=usage, stop_reason="end_turn")


DISK = {"tool": "disk_usage", "args": []}
LS = {"tool": "ls", "args": [{"name": "dir", "value": "/var"}]}


@pytest.fixture
def make_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("POLICY_MODEL", "claude-haiku-5-5")

    def make(
        candidates: list[dict], budget: float = 1.0, cut_offs: int = 0, empty: bool = False
    ) -> tuple[PolicyLLM, FakeClient]:
        client = FakeClient(candidates, cut_offs, empty)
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


@pytest.mark.parametrize("empty", [False, True])
def test_cut_off_answer_is_retried_with_more_room(make_policy, empty):
    policy, client = make_policy([LS], cut_offs=1, empty=empty)
    assert policy.propose("task", [], k=1) == [Action(tool="ls", args={"dir": "/var"})]
    assert client.max_tokens == [CONFIG.policy_max_tokens, 4 * CONFIG.policy_max_tokens]
    assert policy.propose("task", [], k=1) and policy.cache_hits == 1


def test_answer_cut_off_twice_raises(make_policy):
    policy, _ = make_policy([LS], cut_offs=2)
    with pytest.raises(PolicyError):
        policy.propose("task", [], k=1)


def test_budget_stops_calls(make_policy):
    policy, client = make_policy([LS], budget=0.0)
    with pytest.raises(BudgetExceeded):
        policy.propose("task", [], k=1)
    assert client.calls == 0
