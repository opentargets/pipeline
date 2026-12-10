"""Task to run a pps step function in-process, without Spark."""

from typing import Self

from loguru import logger
from otter.task.model import Task, TaskContext
from otter.task.task_reporter import report
from pps.step import StepSpec

from pps_polars.session import Session

PolarsSpec = StepSpec
"""The spec of a polars task: the step and its settings."""


class Polars(Task):
    """Task to run a pps step function in the task's process, with a `pps_polars.session.Session`.

    The step and its settings are resolved and validated when the task is built, so a
    misconfigured step fails before any work starts.
    """

    def __init__(self, spec: StepSpec, context: TaskContext) -> None:
        """Resolve the step and validate its settings when the task is built."""
        super().__init__(spec, context)
        self.spec: StepSpec
        self.run_step = spec.bound()

    @report
    def run(self) -> Self:
        """Run the step in a polars session."""
        logger.info(f'running step {self.spec.step} with settings {self.spec.settings}')
        self.run_step(Session())
        return self
