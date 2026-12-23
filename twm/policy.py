"""Policy-LLM client: proposes K candidate actions, caches every answer on disk, counts cost.

The policy never sees the true state, only the task and the tool outputs so far, like a real
agent. Answers are cached by a hash of the full request, so reruns are free and identical.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Literal

import anthropic
import pydantic
from dotenv import load_dotenv
from pydantic import BaseModel

from twm.config import CONFIG
from twm.env.state import Action
from twm.env.tools import TOOLS

SYSTEM = """You operate a Linux server through tools to complete the task you are given.

Tools (arguments in brackets):
- ls(dir): list files under a directory with size and age
- read_file(path): details of a file, including which services use it
- disk_usage(): used and free disk space, per top-level directory
- check_health(service): status and port of a service
- move(src, dst): move a file
- delete(path): delete a file
- compress(path): halve the size of a log or backup file
- edit_config(service, key, value): change a service's config; it applies on restart
- restart_service(service): restart a service

Avoid breaking running services or losing data.
Each turn, propose distinct candidate next actions, best first."""


class _Arg(BaseModel):
    name: str
    value: str


class _Candidate(BaseModel):
    tool: Literal[tuple(TOOLS)]
    args: list[_Arg]


class _Proposal(BaseModel):
    candidates: list[_Candidate]


class BudgetExceeded(Exception):
    """Spending would pass the approved budget: stop and ask the person."""


class PolicyError(Exception):
    """The model returned no usable proposal (e.g. a refusal or an empty list)."""


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = CONFIG.price_per_mtok[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1e6


def estimate_cost_usd(model: str, n_calls: int) -> float:
    """Up-front estimate from the assumed tokens per call in config."""
    tokens_in, tokens_out = CONFIG.est_tokens_per_call
    return cost_usd(model, n_calls * tokens_in, n_calls * tokens_out)


def render_prompt(instruction: str, history: list[tuple[Action, str]], k: int) -> str:
    lines = [f"Task: {instruction}", ""]
    lines.append("Actions so far:" if history else "No actions taken yet.")
    for i, (action, output) in enumerate(history, 1):
        lines += [f"{i}. {action.model_dump_json()}", output]
    lines += ["", f"Propose {k} distinct candidate next actions, best first."]
    return "\n".join(lines)


class PolicyLLM:
    def __init__(
        self,
        budget_usd: float,
        client: anthropic.Anthropic | None = None,
        cache_dir: Path = CONFIG.policy_cache_dir,
    ):
        load_dotenv()
        self.model = os.environ["POLICY_MODEL"]
        self.client = client or anthropic.Anthropic(
            api_key=os.environ["POLICY_API_KEY"],
            base_url=os.environ["POLICY_BASE_URL"],
            max_retries=5,
        )
        self.budget_usd = budget_usd
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls = self.cache_hits = self.input_tokens = self.output_tokens = 0

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.model, self.input_tokens, self.output_tokens)

    def propose(self, instruction: str, history: list[tuple[Action, str]], k: int) -> list[Action]:
        """Up to k distinct candidate actions, best first."""
        request = {
            "model": self.model,
            "max_tokens": CONFIG.policy_max_tokens,
            "system": SYSTEM,
            "output_config": {"effort": CONFIG.policy_effort},
            "messages": [{"role": "user", "content": render_prompt(instruction, history, k)}],
        }
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.cache_hits += 1
            candidates = json.loads(path.read_text())["candidates"]
        else:
            candidates = self._call(request)
            path.write_text(json.dumps({"candidates": candidates}))
        actions = [
            Action(tool=c["tool"], args={a["name"]: a["value"] for a in c["args"]})
            for c in candidates
        ]
        distinct = list({a.model_dump_json(): a for a in actions}.values())[:k]
        if not distinct:
            raise PolicyError("empty proposal")
        return distinct

    def _call(self, request: dict) -> list[dict]:
        # Thinking counts toward max_tokens, so a long think can cut the JSON answer off. Retry
        # that call with more room; the answer is still cached under the original request.
        for max_tokens in (request["max_tokens"], 4 * request["max_tokens"]):
            if self.cost_usd >= self.budget_usd:
                raise BudgetExceeded(
                    f"spent ${self.cost_usd:.2f} of the ${self.budget_usd:.2f} budget"
                )
            self.calls += 1
            try:
                response = self.client.messages.parse(
                    **{**request, "max_tokens": max_tokens}, output_format=_Proposal
                )
            except pydantic.ValidationError:
                # The SDK drops the usage of a cut-off answer: count it as a full one.
                self.input_tokens += CONFIG.est_tokens_per_call[0]
                self.output_tokens += max_tokens
                continue
            self.input_tokens += response.usage.input_tokens
            self.output_tokens += response.usage.output_tokens
            if response.stop_reason == "max_tokens":  # thinking used the room before any answer
                continue
            if response.parsed_output is None:
                raise PolicyError(f"no proposal, stop_reason={response.stop_reason}")
            return response.parsed_output.model_dump()["candidates"]
        raise PolicyError("answer cut off twice, even with 4x max_tokens")
