"""Task to run a pps step function in a spark session."""

import inspect
from typing import Any, Self

from loguru import logger
from otter.task.model import Task, TaskContext
from otter.task.task_reporter import report
from pps.step import StepSpec

from pps_spark.errors import InvalidSessionSettingsError
from pps_spark.session import Session, jvm_launched_by_spark_submit


class PysparkSpec(StepSpec):
    """The spec of a pyspark task: the step, its settings and its session settings."""

    session: dict[str, Any] = {}
    """Keyword arguments for the `pps_spark.session.Session` the step runs in, e.g.
    `write_mode`, `output_partitions` or `start_hail`."""


def session_kwargs(session: dict[str, Any]) -> dict[str, Any]:
    """Keyword arguments for the `Session` of a task, checked against its signature.

    Unless set, the spark master is yarn when running under spark-submit (e.g. as a
    dataproc job), and local otherwise.

    Raises:
        InvalidSessionSettingsError: If an argument is not accepted by `Session`.
    """
    spark_uri = 'yarn' if jvm_launched_by_spark_submit() else 'local[*]'
    kwargs = {'spark_uri': spark_uri, 'app_name': 'pps', **session}
    try:
        inspect.signature(Session).bind(**kwargs)
    except TypeError as e:
        raise InvalidSessionSettingsError(f'invalid session settings {session}: {e}') from e
    return kwargs


class Pyspark(Task):
    """Task to run a pps step function in a spark session.

    The step, its settings and the session settings are resolved and validated when
    the task is built, so a misconfigured step fails before any spark work starts.
    """

    def __init__(self, spec: PysparkSpec, context: TaskContext) -> None:
        """Resolve the step, validate its settings and check the session settings when the task is built."""
        super().__init__(spec, context)
        self.spec: PysparkSpec
        self.run_step = spec.bound()
        self.session_kwargs = session_kwargs(spec.session)

    @report
    def run(self) -> Self:
        """Start the Spark session and run the step in it."""
        logger.info(f'running step {self.spec.step} with settings {self.spec.settings}')
        self.run_step(Session(**self.session_kwargs))
        return self
