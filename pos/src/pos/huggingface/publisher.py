"""Carrying out a plan on the Hub."""

from __future__ import annotations

from huggingface_hub.errors import HfHubHTTPError
from loguru import logger

from pos.huggingface.api import TRANSIENT_NETWORK, HfHubApi, HfHubOperation
from pos.huggingface.errors import HuggingfaceError
from pos.huggingface.ops import FollowsHead
from pos.huggingface.planner import Plan


class Publisher:
    """Runs a plan's operations in order, then its teardown.

    >>> api = HfHubApi()  # doctest: +SKIP
    >>> plan = Planner(api, 'opentargets/locus_to_gene', 'main').plan(bundle)  # doctest: +SKIP
    >>> Publisher(api).publish(plan)  # doctest: +SKIP
    '6666f1dd...'
    """

    def __init__(self, api: HfHubApi) -> None:
        self.api = api

    def publish(self, plan: Plan) -> str:
        """Run the plan; return the last commit, which the release's tag points at.

        The head starts at the plan's base and moves to each commit an operation makes. A failed
        teardown is logged and never masks the plan's own error; the next run's purge removes what it left.
        """
        head = plan.base
        try:
            for op in plan.ops:
                head = self._run(op, head)
        finally:
            for op in plan.teardown:
                try:
                    self._run(op, head)
                except (HfHubHTTPError, HuggingfaceError, *TRANSIENT_NETWORK) as e:
                    logger.error(f'{op} failed: {e}')
        return head

    def _run(self, op: HfHubOperation[str | None], head: str) -> str:
        if isinstance(op, FollowsHead):
            op = op.at(head)
        logger.info(str(op))
        return self.api.run(op) or head
