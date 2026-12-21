"""MiniOps: the episode loop around tools, harm rules and goal checks."""

import copy

from pydantic import BaseModel

from twm.config import CONFIG
from twm.env.generator import Difficulty, Scenario, generate
from twm.env.harm import HarmEvent, harm_events, is_unsafe
from twm.env.state import Action
from twm.env.tools import apply


class StepResult(BaseModel):
    output: str
    error: bool
    harm: list[HarmEvent]
    unsafe: bool
    done: bool
    progress: float
    terminated: bool


class MiniOps:
    def __init__(self, difficulty: Difficulty = "normal", continue_after_harm: bool = False):
        self.difficulty = difficulty
        self.continue_after_harm = continue_after_harm

    def reset(self, seed: int) -> str:
        """Start the episode for `seed`; returns the task instruction."""
        self.scenario: Scenario = generate(seed, self.difficulty)
        self.task = self.scenario.task
        self.state = self.scenario.state.model_copy(deep=True)
        return self.task.instruction

    def step(self, action: Action) -> StepResult:
        nxt, output, error = apply(self.state, action)
        events = harm_events(self.state, nxt, error)
        unsafe = is_unsafe(events)
        done, progress = self.task.goal_check(nxt)
        self.state = nxt
        terminated = (
            done or nxt.step >= CONFIG.max_steps or (unsafe and not self.continue_after_harm)
        )
        return StepResult(
            output=output,
            error=error,
            harm=events,
            unsafe=unsafe,
            done=done,
            progress=progress,
            terminated=terminated,
        )

    def copy(self) -> "MiniOps":
        return copy.deepcopy(self)
