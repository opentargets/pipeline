"""Validation of a DAG's `pps.yaml` against the settings schema of the member at its pin.

Each environment of `config.yaml` pins the member of `pps.yaml` (`package`) with its
`pps_version`. The member's `steps.schema.json` at the tag `<package>@v<pps_version>` maps
each step it can run to the JSON Schema of its settings. Each task's `step` must be in it, and
its `settings`, rendered with the scratchpad the builder writes for that environment, must
validate against it. A step on Batch runs the member image, so `pps/Dockerfile` at the tag
must have the member stage. Settings are closed: a key the schema does not declare is a renamed or
removed setting. A string produced by a placeholder is read as pydantic's lax mode reads
it at run time: `'100'` is a valid integer, `'0.5'` a number, `'true'` a boolean; a literal
string stays a string. The schema is read from git history, so no pps environment is needed:

    uv run --frozen --all-groups python -m orchestration.utils.pps_pins [<dag_dir> ...]

Without a DAG folder, every DAG folder holding a `pps.yaml` is validated.
"""

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, ValidationError, validators

from orchestration.dags.config.app_config import AppConfig
from orchestration.models.staging_dag import StagingEnvironments
from orchestration.models.staging_dag.pps import PPS_VERSION_KEY, PpsConfig
from orchestration.models.staging_dag.pps_checks import OtterTemplate, canonical_name, dockerfile_stages

DAGS = Path(__file__).resolve().parents[1] / 'dags'

REPO = Path(__file__).resolve().parents[4]

SOURCES = 'pps/sources'

SCHEMA_FILE = 'steps.schema.json'

DOCKERFILE = 'pps/Dockerfile'

LAX_BOOLEANS = {
    **dict.fromkeys(('0', 'off', 'f', 'false', 'n', 'no'), False),
    **dict.fromkeys(('1', 'on', 't', 'true', 'y', 'yes'), True),
}

"""The strings pydantic's lax mode reads as booleans, lowercased."""

NUMERIC_KEYWORDS = ('minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf')


class Rendered(str):
    """A setting string produced by `${…}` substitution."""

    __slots__ = ()


class PinError(ValueError):
    """A pin whose schema cannot be read."""


@cache
def read_schema(repo: Path, package: str, version: str) -> dict[str, Any]:
    """Read the settings schema of `package` at the tag of `version`, by normalised step reference.

    Raises:
        PinError: If the tag or the member's schema file at the tag is missing.
    """
    tag = f'{package}@v{version}'
    if _git(repo, 'rev-parse', '--verify', '--quiet', f'refs/tags/{tag}^{{commit}}').returncode != 0:
        raise PinError(f'pin {version} has no tag {tag} (are the tags fetched?)')
    folder = _member_folder(repo, tag, package)
    shown = _git(repo, 'show', f'{tag}:{folder}/{SCHEMA_FILE}')
    if shown.returncode != 0:
        raise PinError(f'tag {tag} has no {folder}/{SCHEMA_FILE}')
    return {_normalise(reference): schema for reference, schema in json.loads(shown.stdout).items()}


@cache
def has_image(repo: Path, package: str, version: str) -> bool:
    """Whether the workspace Dockerfile at the tag of `version` has the stage of `package`, so the tag has an image."""
    tag = f'{package}@v{version}'
    stages = dockerfile_stages(_git(repo, 'show', f'{tag}:{DOCKERFILE}').stdout)
    return Path(_member_folder(repo, tag, package)).name.lower() in stages


def closed(schema: Any) -> Any:
    """Return `schema` with every object schema declaring properties closed to other keys."""
    match schema:
        case list():
            return [closed(s) for s in schema]
        case dict():
            result = {k: closed(v) for k, v in schema.items()}
            if result.get('type') == 'object' and 'properties' in result and 'additionalProperties' not in result:
                result['additionalProperties'] = False
            return result
        case _:
            return schema


def render(value: Any, scratchpad: dict[str, Any]) -> Any:
    """Substitute the `${…}` placeholders in every string of `value`, as Otter does.

    Raises:
        KeyError: If a placeholder has no value in `scratchpad`.
    """
    match value:
        case str():
            template = OtterTemplate(value)
            rendered = template.substitute(scratchpad)
            return Rendered(rendered) if template.get_identifiers() else rendered
        case dict():
            return {k: render(v, scratchpad) for k, v in value.items()}
        case list():
            return [render(v, scratchpad) for v in value]
        case _:
            return value


def lax_values(value: str) -> dict[str, Any]:
    """The scalars pydantic's lax mode reads `value` as, by JSON Schema type.

    Examples:
        >>> lax_values(' 100 '), lax_values('0.5'), lax_values('Yes'), lax_values('abc')
        ({'integer': 100, 'number': 100.0}, {'number': 0.5}, {'boolean': True}, {})
    """
    text = value.strip()
    values: dict[str, Any] = {}
    if re.fullmatch(r'[+-]?\d+', text):
        values['integer'] = int(text)
    try:
        values['number'] = float(text)
    except ValueError:
        pass
    if text.lower() in LAX_BOOLEANS:
        values['boolean'] = LAX_BOOLEANS[text.lower()]
    return values


Keyword = Callable[[Any, Any, Any, dict[str, Any]], Iterator[ValidationError]]


def validate(dag_dir: Path, repo: Path = REPO) -> list[str]:
    """Return the errors of the `pps.yaml` of `dag_dir` in each environment, against the schema at its pin."""
    raw = AppConfig.from_file(dag_dir / 'config.yaml').config
    environments = StagingEnvironments.model_validate(raw)
    pps = PpsConfig.from_file(dag_dir / 'pps.yaml')
    steps = raw.get('steps') or {}
    batch = [n for n in pps.steps if isinstance(steps.get(n), dict) and steps[n].get('kind') == 'batch']
    errors: list[str] = []
    for env_name, environment in environments.environments.items():
        prefix = f'dag {dag_dir.name}, environment {env_name}'
        version = environment.scratchpad.get(PPS_VERSION_KEY)
        if version is None:
            errors.append(f'{prefix}: the scratchpad has no {PPS_VERSION_KEY}')
            continue
        try:
            schema = read_schema(repo.resolve(), pps.package, version)
        except PinError as e:
            errors.append(f'{prefix}: {e}')
            continue
        if batch and not has_image(repo.resolve(), pps.package, version):
            folder = Path(_member_folder(repo.resolve(), f'{pps.package}@v{version}', pps.package)).name
            errors.append(
                f'{prefix}: step {batch[0]} runs on batch, but tag {pps.package}@v{version} '
                f'has no {DOCKERFILE} stage {folder}'
            )
        for step_name, tasks in pps.steps.items():
            scratchpad = pps.step_config(step_name, environment)['scratchpad']
            for task in tasks:
                if 'step' not in task:
                    continue  # an Otter task running no pps step
                errors.extend(
                    f'{prefix}, step {step_name}, task {task.get("name")}: {error}'
                    for error in _task_errors(schema, f'{pps.package}@v{version}', task, scratchpad)
                )
    return errors


def main(argv: list[str]) -> int:
    """Validate the `pps.yaml` of each DAG folder; exit 1 on any error."""
    parser = argparse.ArgumentParser(prog='pps_pins', description='Validate pps.yaml against the schema at its pin.')
    parser.add_argument('dag_dirs', nargs='*', type=Path, help='DAG folders (default: every one with a pps.yaml)')
    parser.add_argument(
        '--repo', type=Path, default=REPO, help='git repository holding the tags (default: %(default)s)'
    )
    args = parser.parse_args(argv)
    dag_dirs = args.dag_dirs or sorted(p.parent for p in DAGS.glob('*/pps.yaml'))

    failed = False
    for dag_dir in dag_dirs:
        if errors := validate(dag_dir, args.repo):
            failed = True
            for error in errors:
                print(error, file=sys.stderr)  # noqa: T201
        else:
            print(f'{dag_dir}: valid')  # noqa: T201
    return 1 if failed else 0


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run `git` in `repo`, returning its result without raising on a failure."""
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=False)


def _member_folder(repo: Path, tag: str, package: str) -> str:
    """The folder of `package` under `pps/sources/` at `tag`, or a placeholder if it has none."""
    folders = _git(repo, 'ls-tree', '--name-only', tag, f'{SOURCES}/').stdout.split()
    return next((f for f in folders if canonical_name(f'pps-{Path(f).name}') == package), f'{SOURCES}/<member>')


def _normalise(reference: str) -> str:
    """A step reference with the member as its folder name: `smoke-spark.f` is `smoke_spark.f`."""
    member, _, function = reference.rpartition('.')
    return f'{member.replace("-", "_")}.{function}'


def _lax_type(original: Keyword) -> Keyword:
    """The `type` keyword, accepting a rendered string that reads as one of the types."""

    def check(validator: Any, types: Any, instance: Any, schema: dict[str, Any]) -> Iterator[ValidationError]:
        errors = list(original(validator, types, instance, schema))
        if errors and isinstance(instance, Rendered):
            values = lax_values(instance)
            if any(t in values for t in ([types] if isinstance(types, str) else types)):
                return
        yield from errors

    return check


def _lax_numeric(original: Keyword) -> Keyword:
    """A numeric bound keyword, applied to the number a rendered string reads as."""

    def check(validator: Any, value: Any, instance: Any, schema: dict[str, Any]) -> Iterator[ValidationError]:
        if isinstance(instance, Rendered):
            values = lax_values(instance)
            instance = values.get('integer', values.get('number', instance))
        yield from original(validator, value, instance, schema)

    return check


def _lax_choice(original: Keyword) -> Keyword:
    """The `enum` or `const` keyword, accepting a rendered string whose reading is allowed."""

    def check(validator: Any, value: Any, instance: Any, schema: dict[str, Any]) -> Iterator[ValidationError]:
        errors = list(original(validator, value, instance, schema))
        if errors and isinstance(instance, Rendered):
            for candidate in lax_values(instance).values():
                if not list(original(validator, value, candidate, schema)):
                    return
        yield from errors

    return check


@cache
def _lax_validator() -> Any:
    """Draft 2020-12, reading the strings produced by placeholders as pydantic's lax mode does."""
    keywords = Draft202012Validator.VALIDATORS
    return validators.extend(
        Draft202012Validator,
        {
            'type': _lax_type(keywords['type']),
            'enum': _lax_choice(keywords['enum']),
            'const': _lax_choice(keywords['const']),
            **{k: _lax_numeric(keywords[k]) for k in NUMERIC_KEYWORDS},
        },
    )


def _task_errors(schema: dict[str, Any], pin: str, task: dict[str, Any], scratchpad: dict[str, Any]) -> list[str]:
    """The errors of one task: an unknown step, an unrendered placeholder, or settings breaking the schema."""
    reference = task['step']
    if _normalise(reference) not in schema:
        return [f'{reference} is not a step of {pin} (steps: {", ".join(sorted(schema)) or "none"})']
    try:
        settings = render(task.get('settings') or {}, scratchpad)
    except KeyError as e:
        return [f'settings: ${{{e.args[0]}}} has no value']
    except ValueError as e:  # a `$` Otter cannot read, e.g. `${x}`: names take two characters or more
        return [f'settings: {e}']
    validator = _lax_validator()(closed(schema[_normalise(reference)]))
    return [
        f'{".".join(["settings", *map(str, error.absolute_path)])}: {error.message}'
        for error in sorted(validator.iter_errors(settings), key=lambda e: list(map(str, e.absolute_path)))
    ]


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
