"""pos.retry: backoff, jitter, the deadline, server-requested waits, and what is never retried."""

import pytest
from loguru import logger
from pydantic import ValidationError

from pos.retry import RetryPolicy, Transient, call


class FlakyError(Exception):
    pass


class FatalError(Exception):
    pass


def _transient(error: BaseException) -> Transient | None:
    return Transient(wait=getattr(error, 'wait', None)) if isinstance(error, FlakyError) else None


def _failing(times: int, error: Exception | None = None):
    calls: list[int] = []

    def fn() -> str:
        calls.append(1)
        if len(calls) <= times:
            raise error or FlakyError()
        return 'ok'

    return fn, calls


@pytest.fixture
def clock():
    """A sleep that advances a fake clock; returns the keyword arguments for `call` and the sleeps."""
    now = [0.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    return {'sleep': sleep, 'clock': lambda: now[0]}, sleeps


@pytest.fixture
def messages():
    seen: list[str] = []
    sink = logger.add(lambda m: seen.append(m.record['message']), level='WARNING')
    yield seen
    logger.remove(sink)


NO_JITTER = 0.5  # rng() = 0.5 leaves every wait at its base


def test_waits_grow_by_the_multiplier_until_the_call_succeeds(clock):
    timing, sleeps = clock
    fn, calls = _failing(4)
    assert call(fn, policy=RetryPolicy(), classify=_transient, what='x', **timing, rng=lambda: NO_JITTER) == 'ok'
    assert len(calls) == 5
    assert sleeps == [2, 4, 8, 16]


def test_a_wait_never_exceeds_max_delay(clock):
    timing, sleeps = clock
    fn, _ = _failing(4)
    policy = RetryPolicy(initial_delay=10, multiplier=3, max_delay=30, deadline=1000)
    call(fn, policy=policy, classify=_transient, what='x', **timing, rng=lambda: NO_JITTER)
    assert sleeps == [10, 30, 30, 30]


@pytest.mark.parametrize(('rng', 'expected'), [(0.0, 1.5), (0.999999, 2.5)])
def test_jitter_stays_within_its_fraction(clock, rng: float, expected: float):
    timing, sleeps = clock
    fn, _ = _failing(1)
    call(fn, policy=RetryPolicy(), classify=_transient, what='x', **timing, rng=lambda: rng)
    assert sleeps == [pytest.approx(expected, abs=1e-4)]


def test_the_last_error_is_raised_after_the_attempts(clock):
    timing, _ = clock
    fn, calls = _failing(10)
    with pytest.raises(FlakyError):
        call(fn, policy=RetryPolicy(attempts=3), classify=_transient, what='x', **timing, rng=lambda: NO_JITTER)
    assert len(calls) == 3


def test_no_wait_starts_that_would_cross_the_deadline(clock):
    timing, sleeps = clock
    fn, calls = _failing(10)
    with pytest.raises(FlakyError):
        call(fn, policy=RetryPolicy(deadline=10), classify=_transient, what='x', **timing, rng=lambda: NO_JITTER)
    # waits of 2 and 4 end at 6 s; the next (8 s) would end at 14 s
    assert sleeps == [2, 4]
    assert len(calls) == 3


def test_a_wait_that_ends_at_the_deadline_starts(clock):
    timing, sleeps = clock
    fn, calls = _failing(10)
    with pytest.raises(FlakyError):
        call(fn, policy=RetryPolicy(deadline=6), classify=_transient, what='x', **timing, rng=lambda: NO_JITTER)
    # the wait of 4 s ends at 6 s, on the deadline
    assert sleeps == [2, 4]
    assert len(calls) == 3


@pytest.mark.parametrize(('asked', 'slept'), [(30, 30), (0.5, 2), (500, 60)])
def test_a_server_requested_wait_is_honoured_up_to_max_delay(clock, asked: float, slept: float):
    timing, sleeps = clock
    error = FlakyError()
    error.wait = asked  # ty: ignore[missing-attribute]
    fn, _ = _failing(1, error)
    call(fn, policy=RetryPolicy(), classify=_transient, what='x', **timing, rng=lambda: NO_JITTER)
    assert sleeps == [slept]


def test_an_error_that_is_not_transient_is_raised_at_once(clock):
    timing, sleeps = clock
    fn, calls = _failing(1, FatalError())
    with pytest.raises(FatalError):
        call(fn, policy=RetryPolicy(), classify=_transient, what='x', **timing)
    assert (len(calls), sleeps) == (1, [])


def test_every_wait_is_logged(clock, messages):
    timing, _ = clock
    fn, _ = _failing(2)
    call(fn, policy=RetryPolicy(), classify=_transient, what='list refs', **timing, rng=lambda: NO_JITTER)
    assert messages == [
        'list refs: attempt 1/6 failed (FlakyError()), retrying in 2.0s',
        'list refs: attempt 2/6 failed (FlakyError()), retrying in 4.0s',
    ]


@pytest.mark.parametrize(
    'fields',
    [{'attempts': 0}, {'initial_delay': 0}, {'multiplier': 0.5}, {'jitter': 1}, {'max_delay': 1, 'initial_delay': 2},
     {'unknown': 1}],
)  # fmt: skip
def test_an_invalid_policy_is_refused(fields: dict):
    with pytest.raises(ValidationError):
        RetryPolicy(**fields)
