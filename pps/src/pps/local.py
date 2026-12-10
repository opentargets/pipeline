"""Local runs of a staging DAG's pps step, with the values of an environment of its `config.yaml`.

`pps -c <dag>/pps.yaml -s <step>` runs the step with the `pps.yaml` defaults. With
`--env test`, it runs the one-step config the DAG builder uploads for that environment:
the environment, flattened into scratchpad keys (`input.<name>`, `output` and each
scratchpad key, values as strings), merged over the defaults. `output` is then moved to
`<env output>/local/<UTC timestamp>`, so a local run never overwrites the DAG run's output.

The rules repeat those of the builder in orchestration, which pps does not import. The
golden files in `orchestration/tests/fixtures/pps_step_configs/` pin both equal.
"""

import argparse
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from pps.errors import PpsError, UnknownEnvironmentError, UnknownStepError

ENV_OPTION = '--env'
"""The option selecting the environment of `config.yaml` a local run takes its values from."""
LOCAL_FOLDER = 'local'
"""The folder of the environment output holding the local runs, one per UTC timestamp."""


def stringify(value: Any) -> Any:
    """Return a YAML scalar as the string of a placeholder value; any other value as it is.

    Examples:
        >>> [stringify(v) for v in (100, 0.5, True, 'x', None, ['a'])]
        ['100', '0.5', 'true', 'x', None, ['a']]
    """
    match value:
        case bool():
            return str(value).lower()
        case int() | float():
            return str(value)
        case _:
            return value


def flatten(environment: dict[str, Any]) -> dict[str, Any]:
    """Return the scratchpad keys of an environment of `config.yaml`.

    Examples:
        >>> flatten({'input': {'source': 'gs://in'}, 'output': 'gs://out/test/1', 'scratchpad': {'rows': 2}})
        {'input.source': 'gs://in', 'output': 'gs://out/test/1', 'rows': '2'}
    """
    return {
        **{f'input.{name}': root for name, root in (environment.get('input') or {}).items()},
        'output': environment['output'],
        **{key: stringify(value) for key, value in (environment.get('scratchpad') or {}).items()},
    }


def step_config(pps_path: Path, step: str, env: str) -> dict[str, Any]:
    """Return the one-step config of `step` with the values of `env`, from the `config.yaml` next to `pps_path`.

    Raises:
        UnknownEnvironmentError: If `env` is not an environment of `config.yaml`.
        UnknownStepError: If `step` is not a step of `pps.yaml`.
    """
    pps = yaml.safe_load(pps_path.read_text())
    config_path = pps_path.parent / 'config.yaml'
    environments = yaml.safe_load(config_path.read_text()).get('environments') or {}
    if env not in environments:
        raise UnknownEnvironmentError(f'environment {env} is not in {config_path}: {sorted(environments)}')
    if step not in pps.get('steps', {}):
        raise UnknownStepError(f'step {step} is not in {pps_path}: {sorted(pps.get("steps", {}))}')
    defaults = {
        key: [stringify(item) for item in value] if isinstance(value, list) else stringify(value)
        for key, value in (pps.get('scratchpad') or {}).items()
    }
    return {'scratchpad': {**defaults, **flatten(environments[env])}, 'steps': {step: pps['steps'][step]}}


def local_output(output: str, now: datetime | None = None) -> str:
    """Return the folder of a local run under an environment `output`.

    Examples:
        >>> local_output('gs://bucket/test/20261209T205935', datetime(2026, 12, 9, 23, 1, 2, tzinfo=UTC))
        'gs://bucket/test/20261209T205935/local/20261209T230102'
    """
    return f'{output}/{LOCAL_FOLDER}/{(now or datetime.now(UTC)):%Y%m%dT%H%M%S}'


def with_environment(argv: list[str], now: datetime | None = None) -> list[str]:
    """Return the Otter arguments of a run with `--env`: its one-step config written to a temporary file.

    Raises:
        SystemExit: If `-c` is missing, or the environment or step is not in the DAG folder.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(ENV_OPTION, required=True)
    parser.add_argument('-c', '--config-path', type=Path)
    parser.add_argument('-s', '--step', required=True)
    known, rest = parser.parse_known_args(argv)
    if known.config_path is None:
        raise SystemExit(f'{ENV_OPTION} needs -c <dag folder>/pps.yaml')
    try:
        config = step_config(known.config_path, known.step, known.env)
    except PpsError as e:
        raise SystemExit(str(e)) from e
    output = config['scratchpad']['output'] = local_output(config['scratchpad']['output'], now)
    print(f'pps: local run of {known.step} in {known.env}, output {output}', file=sys.stderr)  # noqa: T201
    path = Path(tempfile.mkdtemp(prefix='pps-')) / f'{known.step}.{known.env}.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return [*rest, '-s', known.step, '-c', str(path)]
