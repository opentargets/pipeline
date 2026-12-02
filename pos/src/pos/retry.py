"""Retrying a call under a configurable policy, built on tenacity.

A policy says how long to keep trying. A classifier, owned by the module that talks to a service,
says which errors are transient and whether the server asked for a particular wait.
"""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self, TypeVar

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, model_validator
from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt, stop_before_delay

T = TypeVar('T')


class RetryPolicy(BaseModel):
    """How long to keep retrying a call; a task Spec takes one as a field.

    attempts: calls in total, the first included
    initial_delay: the first wait, in seconds; each later wait is `multiplier` times longer
    max_delay: the longest single wait, in seconds
    jitter: each wait varies by up to this fraction either way, so retries do not line up
    deadline: no wait starts that would end more than this many seconds after the first call
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    attempts: int = Field(default=6, ge=1)
    initial_delay: float = Field(default=2.0, gt=0)
    multiplier: float = Field(default=2.0, ge=1)
    max_delay: float = Field(default=60.0, gt=0)
    jitter: float = Field(default=0.25, ge=0, lt=1)
    deadline: float = Field(default=600.0, gt=0)

    @model_validator(mode='after')
    def _max_delay_covers_the_first(self) -> Self:
        if self.max_delay < self.initial_delay:
            raise ValueError(f'max_delay {self.max_delay} is shorter than initial_delay {self.initial_delay}')
        return self

    def delay(self, attempt: int, rng: Callable[[], float] = random.random) -> float:
        """The wait after failed attempt `attempt` (1-based), jittered and capped at `max_delay`."""
        base = min(self.max_delay, self.initial_delay * self.multiplier ** (attempt - 1))
        return min(self.max_delay, base * (1 + self.jitter * (2 * rng() - 1)))


@dataclass(frozen=True)
class Transient:
    """A classifier's verdict that an error is worth retrying; `wait` is the server's requested delay."""

    wait: float | None = None


# None means the error is not transient: it is raised at once
Classifier = Callable[[BaseException], Transient | None]


def call(
    fn: Callable[[], T],
    *,
    policy: RetryPolicy,
    classify: Classifier,
    what: str,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> T:
    """Call `fn` until it returns, its error is not transient, or the policy gives up; then re-raise.

    Each wait is logged at WARNING with the attempt, the error and the delay.
    """

    def wait(state: RetryCallState) -> float:
        delay = policy.delay(state.attempt_number, rng)
        verdict = classify(_error(state))
        if verdict is not None and verdict.wait is not None:
            delay = min(policy.max_delay, max(delay, verdict.wait))
        return delay

    def log(state: RetryCallState) -> None:
        upcoming = state.next_action.sleep if state.next_action else 0.0
        logger.warning(
            f'{what}: attempt {state.attempt_number}/{policy.attempts} failed ({_error(state)!r}), '
            f'retrying in {upcoming:.1f}s'
        )

    retrying = Retrying(
        stop=stop_after_attempt(policy.attempts) | stop_before_delay(policy.deadline),
        wait=wait,
        retry=retry_if_exception(lambda e: classify(e) is not None),
        sleep=sleep,
        before_sleep=log,
        reraise=True,
    )
    return retrying(fn)


def _error(state: RetryCallState) -> BaseException:
    exception = state.outcome.exception() if state.outcome else None
    if exception is None:
        raise RuntimeError('retry state has no error')
    return exception
