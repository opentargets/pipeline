"""Core module for the PPS application."""

import asyncio
import sys
from collections.abc import Callable
from importlib.metadata import entry_points

from loguru import logger
from otter import Runner
from otter.manifest.model import Result

from pps import decisions, scaffold, schema, status
from pps.local import ENV_OPTION, with_environment

TOOLS: dict[str, Callable[[list[str]], int]] = {
    'adr': decisions.main,
    'scaffold': scaffold.main,
    'schema': schema.main,
    'status': status.main,
}
"""Tooling subcommands, picked by the first argument; each takes the remaining arguments."""
TASKS_ENTRY_POINT_GROUP = 'pps.tasks'
"""Entry-point group in which an installed member declares its package of Otter task types."""


def task_packages() -> list[str]:
    """List the packages holding otter tasks.

    Each installed member can declare one in the ``pps.tasks`` entry point group, e.g.
    ``spark = "pps_spark.tasks"``.
    """
    return sorted(ep.value for ep in entry_points(group=TASKS_ENTRY_POINT_GROUP))


def main(argv: list[str] | None = None) -> None:
    """Run a tooling subcommand (`pps adr check`), or else a step with the Otter runner.

    The Otter runner reads its arguments (`-s <step> -c <config>`) from `sys.argv`. With
    `--env <name>`, `-c` is a DAG folder's `pps.yaml`, run with the values of that
    environment of its `config.yaml` (`pps.local`).
    """
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in TOOLS:
        raise SystemExit(TOOLS[argv[0]](argv[1:]))
    if any(arg == ENV_OPTION or arg.startswith(f'{ENV_OPTION}=') for arg in argv):
        sys.argv = [sys.argv[0], *with_environment(argv)]
    run_step()


def run_step() -> None:
    """Run one step with the Otter runner."""
    runner = Runner('pps')
    runner.start()
    for package in task_packages():
        runner.register_tasks(package)
    s = asyncio.run(runner.run())

    if s.manifest.result not in [Result.PENDING, Result.SUCCESS]:
        logger.error(f'step {s.name} failed')
        raise SystemExit(1)
