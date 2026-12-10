"""The settings schema of a member: `pps schema --package pps-<member> [--check]`.

`sources/<member>/steps.schema.json` maps each step the member can run, its own and those
of its workspace dependencies, by its reference in `pps.yaml` (`<member>.<function>`), to the
JSON Schema of its settings model. Orchestration CI validates a DAG's `pps.yaml` against the
file at the DAG's pin, without installing pps. A member without steps has an empty schema.

Generation imports the steps, so it runs in the member's environment:

    make -C pps schema MEMBER=smoke_spark
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

from pps.errors import NotAMemberError, PpsError
from pps.step import STEPS_MODULE, step_functions
from pps.workspace import ROOT, canonical_name, dependencies, members

SCHEMA_FILE = 'steps.schema.json'


def _steps_module(name: str) -> ModuleType | None:
    """The steps module of the member in `sources/<name>/`, or None if it has none."""
    module_name = f'pps_{name.replace("-", "_")}.{STEPS_MODULE}'
    try:
        return import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name == module_name:
            return None
        raise


def member_schema(package: str, root: Path = ROOT) -> dict[str, Any]:
    """The JSON Schema of the settings of each step `package` can run, by step reference.

    The steps are what `pps.step.resolve_step` accepts: every attribute of a steps module
    whose `settings` argument is annotated with a pydantic model.

    Raises:
        NotAMemberError: If `package` is not a workspace member.
    """
    all_members = members(root)
    by_package = {m.package: m for m in all_members if m.name}
    package = canonical_name(package)
    if package not in by_package:
        raise NotAMemberError(f'{package} is not a workspace member in {root / "sources"}')
    schema: dict[str, Any] = {}
    for p in sorted({package, *dependencies(all_members, package)} & set(by_package)):
        name = by_package[p].name
        module = _steps_module(name)
        for function, settings_model in (step_functions(module) if module else {}).items():
            schema[f'{name}.{function}'] = settings_model.model_json_schema()
    return schema


def render(schema: dict[str, Any]) -> str:
    """The text of a schema file: sorted keys, two-space indent, a trailing newline."""
    return json.dumps(schema, indent=2, sort_keys=True) + '\n'


def main(argv: list[str]) -> int:
    """Run `pps schema --package pps-<member> [--check]`."""
    parser = argparse.ArgumentParser(prog='pps schema', description='Write or check the settings schema of a member.')
    parser.add_argument('--package', required=True, help='the member, e.g. pps-smoke-spark')
    parser.add_argument('--check', action='store_true', help=f'fail if {SCHEMA_FILE} is missing or stale')
    parser.add_argument('--root', type=Path, default=ROOT, help='pps workspace folder (default: %(default)s)')
    args = parser.parse_args(argv)
    root = args.root.resolve()

    try:
        text = render(member_schema(args.package, root))
    except PpsError as e:
        print(e, file=sys.stderr)  # noqa: T201
        return 1
    member = next(m for m in members(root) if m.package == canonical_name(args.package))
    path = root / member.path / SCHEMA_FILE
    if not args.check:
        path.write_text(text)
        return 0
    if not path.exists() or path.read_text() != text:
        print(f'{path} is stale: run `pps schema --package {member.package}`', file=sys.stderr)  # noqa: T201
        return 1
    return 0
