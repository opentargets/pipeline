"""Task to run a pps step function in-process, without Spark."""

from typing import Any, Self

from loguru import logger
from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report
from pps.step import resolve_step

from pps_polars.session import Session


class PolarsSpec(Spec):
    """Specification for a polars task."""

    step: str
    """The step to run, as `<member>.<function>`, e.g. `smoke_polars.write_smoke`."""
    settings: dict[str, Any] = {}
    """Settings for the step, validated against the step's settings model."""


class Polars(Task):
    """Task to run a pps step function in the task's process, with a `pps_polars.session.Session`.

    The step and its settings are resolved and validated when the task is built, so a
    misconfigured step fails before any work starts.
    """

    def __init__(self, spec: PolarsSpec, context: TaskContext) -> None:
        """Resolve the step and validate its settings when the task is built."""
        super().__init__(spec, context)
        self.spec: PolarsSpec
        self.step, settings_model = resolve_step(spec.step)
        self.settings = settings_model.model_validate(spec.settings)

    @report
    def run(self) -> Self:
        """Run the step with its settings."""
        logger.info(f'running step {self.spec.step} with settings {self.settings}')
        self.step(Session(), self.settings)
        return self
