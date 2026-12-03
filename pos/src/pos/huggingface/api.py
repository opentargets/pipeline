"""The Hugging Face Hub, called through operations that are retried as a whole under one policy.

An operation (`pos.huggingface.ops`) is one call to the Hub, safe to repeat: a retry after a lost
reply finds its work done. `HfHubApi.run` retries an operation while `transient` says its error is
worth another attempt, and raises any other error at once.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

import httpx2
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

from pos import retry
from pos.retry import RetryPolicy, Transient

T_co = TypeVar('T_co', covariant=True)
T = TypeVar('T')

# answers the Hub (or a proxy in front of it) gives when a later attempt can succeed
TRANSIENT_STATUS = frozenset({408, 429, 500, 502, 503, 504})
TRANSIENT_NETWORK = (httpx2.TimeoutException, httpx2.ConnectError, httpx2.RemoteProtocolError)


class HfHubOperation(Protocol[T_co]):
    """One call to the Hub, safe to repeat; `str()` names it in logs."""

    def __call__(self, api: HfApi) -> T_co: ...


@dataclass(frozen=True)
class HfHubApiContext:
    """How to reach the Hub: the credentials and how long each operation is retried.

    >>> context = HfHubApiContext(policy=RetryPolicy(attempts=3, deadline=60))
    >>> context.token is None, context.policy.attempts
    (True, 3)
    >>> api = HfHubApi(context)
    """

    token: str | None = None
    """The token to call with; None reads `HF_TOKEN` or `HF_TOKEN_PATH`, as huggingface_hub does."""
    policy: RetryPolicy = field(default_factory=RetryPolicy)
    """How long each operation is retried; a task takes it from its spec's `retry:`."""


class HfHubApi:
    """Runs operations against the Hub, each retried as a whole under the context's policy.

    >>> from pos.huggingface.ops import ListRefs
    >>> api = HfHubApi(HfHubApiContext())
    >>> api.run(ListRefs('opentargets/locus_to_gene')).tags  # doctest: +SKIP
    ['25.06', '25.09', '25.12', '26.03', '26.06', '26.09']

    An operation that fails with a transient error is called again:

    >>> calls = []
    >>> def flaky(api):
    ...     calls.append(api)
    ...     if len(calls) == 1:
    ...         raise httpx2.ConnectError('reset')
    ...     return 'done'
    >>> HfHubApi(sleep=lambda _: None).run(flaky), len(calls)
    ('done', 2)
    """

    def __init__(
        self,
        context: HfHubApiContext | None = None,
        api: HfApi | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.context = context or HfHubApiContext()
        self._api = api or HfApi(token=self.context.token)
        self._sleep = sleep

    def run(self, op: HfHubOperation[T]) -> T:
        """Call `op` until it returns, its error is not transient, or the policy gives up; then re-raise."""
        return retry.call(
            lambda: op(self._api), policy=self.context.policy, classify=transient, what=str(op), sleep=self._sleep
        )


def transient(error: BaseException) -> Transient | None:
    """Which Hub errors to retry: timeouts, dropped connections, 408, 429 and 5xx; honours `Retry-After`.

    >>> transient(httpx2.ConnectError('reset'))
    Transient(wait=None)
    >>> transient(ValueError('a bug')) is None
    True
    """
    if isinstance(error, TRANSIENT_NETWORK):
        return Transient()
    if isinstance(error, HfHubHTTPError) and error.response is not None:
        if error.response.status_code in TRANSIENT_STATUS:
            return Transient(wait=_retry_after(error.response.headers.get('Retry-After')))
    return None


def _retry_after(value: str | None) -> float | None:
    """`Retry-After` in seconds; the HTTP-date form is ignored.

    >>> _retry_after('30'), _retry_after('Wed, 02 Dec 2026 15:00:00 GMT'), _retry_after(None)
    (30.0, None, None)
    """
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None
