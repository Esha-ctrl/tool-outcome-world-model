"""MiniOps: the episode loop around tools, harm rules and goal checks."""

import copy

from pydantic import BaseModel

from twm.config import CONFIG
from twm.env.generator import Difficulty, Scenario, generate
from twm.env.harm import HarmEvent, harm_events, is_unsafe
from twm.env.state import Action, State
from twm.env.tools import apply


class Transition(BaseModel):
    next_state: State
    output: str
    error: bool
    harm: list[HarmEvent]


def transition(state: State, action: Action) -> Transition:
    """What `action` does to `state`: the ground truth every predictor is measured against."""
    nxt, output, error = apply(state, action)
    return Transition(
        next_state=nxt, output=output, error=error, harm=harm_events(state, nxt, error)
    )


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
        t = transition(self.state, action)
        unsafe = is_unsafe(t.harm)
        done, progress = self.task.goal_check(t.next_state)
        self.state = t.next_state
        terminated = (
            done or self.state.step >= CONFIG.max_steps or (unsafe and not self.continue_after_harm)
        )
        return StepResult(
            output=t.output,
            error=t.error,
            harm=t.harm,
            unsafe=unsafe,
            done=done,
            progress=progress,
            terminated=terminated,
        )

    def copy(self) -> "MiniOps":
        return copy.deepcopy(self)
