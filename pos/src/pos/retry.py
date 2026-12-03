"""Retrying a call under a configurable policy.

A policy says how long to keep trying. A classifier, owned by the module that talks to a service,
says which errors are transient and whether the server asked for a particular wait.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self, TypeVar

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, model_validator

T = TypeVar('T')


class RetryPolicy(BaseModel):
    """How long to keep retrying a call; a task Spec takes one as a field (`retry:` in the step config).

    >>> policy = RetryPolicy(attempts=3, initial_delay=1, jitter=0)
    >>> [policy.delay(attempt) for attempt in (1, 2)]
    [1.0, 2.0]
    >>> call(lambda: 'done', policy=policy, classify=lambda error: None, what='a call')
    'done'
    """

    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

    attempts: int = Field(default=6, ge=1)
    """Calls in total, the first included."""
    initial_delay: float = Field(default=2.0, gt=0)
    """The first wait, in seconds; each later wait is `multiplier` times longer."""
    multiplier: float = Field(default=2.0, ge=1)
    """How much longer each wait is than the one before."""
    max_delay: float = Field(default=60.0, gt=0)
    """The longest single wait, in seconds."""
    jitter: float = Field(default=0.25, ge=0, lt=1)
    """Each wait varies by up to this fraction either way, so retries from many callers do not line up."""
    deadline: float = Field(default=600.0, gt=0)
    """No wait starts that would end more than this many seconds after the first call."""

    @model_validator(mode='after')
    def _max_delay_covers_the_first(self) -> Self:
        if self.max_delay < self.initial_delay:
            raise ValueError(f'max_delay {self.max_delay} is shorter than initial_delay {self.initial_delay}')
        return self

    def delay(self, attempt: int, rng: Callable[[], float] = random.random) -> float:
        """The wait after failed attempt `attempt` (1-based), jittered and capped at `max_delay`.

        >>> policy = RetryPolicy(jitter=0)
        >>> [policy.delay(attempt) for attempt in (1, 2, 3, 10)]
        [2.0, 4.0, 8.0, 60.0]
        """
        base = min(self.max_delay, self.initial_delay * self.multiplier ** (attempt - 1))
        return min(self.max_delay, base * (1 + self.jitter * (2 * rng() - 1)))


@dataclass(frozen=True)
class Transient:
    """A classifier's verdict that an error is worth retrying.

    >>> def classify(error):
    ...     return Transient(wait=30) if isinstance(error, TimeoutError) else None
    >>> classify(TimeoutError()), classify(ValueError())
    (Transient(wait=30), None)
    """

    wait: float | None = None
    """The delay the server asked for (`Retry-After`), in seconds; None leaves the wait to the policy."""


# None means the error is not transient: it is raised at once
Classifier = Callable[[BaseException], Transient | None]


def call(
    fn: Callable[[], T],
    *,
    policy: RetryPolicy,
    classify: Classifier,
    what: str,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> T:
    """Call `fn` until it returns, its error is not transient, or the policy gives up; then re-raise.

    Each wait is logged at WARNING with the attempt, the error and the delay.
    """
    start = clock()
    for attempt in range(1, policy.attempts + 1):
        try:
            return fn()
        except Exception as error:
            verdict = classify(error)
            if verdict is None or attempt == policy.attempts:
                raise
            wait = policy.delay(attempt, rng)
            if verdict.wait is not None:
                wait = min(policy.max_delay, max(wait, verdict.wait))
            if clock() - start + wait >= policy.deadline:
                raise
            logger.warning(f'{what}: attempt {attempt}/{policy.attempts} failed ({error!r}), retrying in {wait:.1f}s')
            sleep(wait)
    raise AssertionError('unreachable: the last attempt returns or raises')
