"""Members of the pps workspace and the members a change affects.

Standard library only, so CI can run it before installing anything:

    git diff --name-only HEAD^1 HEAD | PYTHONPATH=pps/src python -m pps.workspace affected
    PYTHONPATH=pps/src python -m pps.workspace members
    echo pps-spark | PYTHONPATH=pps/src python -m pps.workspace dependants
    PYTHONPATH=pps/src python -m pps.workspace stages

The first three print a JSON list of ``{"member": <name>, "package": <distribution>}``,
with an empty name for core; ``stages`` prints the named stages of the workspace
Dockerfile.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = 'sources'
DOCS = 'docs'
TASKS_ENTRY_POINT_GROUP = 'pps.tasks'
DOCKERFILE = 'Dockerfile'
REPO_TRIGGERS = frozenset({'ruff.toml', '.github/workflows/check.yaml'})
"""Repository files outside the workspace whose change affects every member."""
REPO_TRIGGER_FOLDERS = (
    'orchestration/tests/fixtures/pps_step_configs/',
    'orchestration/src/orchestration/dags/pps_smoke/',
    'orchestration/src/orchestration/dags/pps_smoke_batch/',
)
"""Repository folders outside the workspace whose change affects every member: golden files and smoke DAGs."""


def canonical_name(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


@dataclass(frozen=True)
class Member:
    name: str
    """Folder name under `sources/`, empty for core."""
    package: str
    """Canonical distribution name, e.g. `pps-spark`."""
    path: Path
    """Folder relative to the workspace root."""
    requirements: tuple[str, ...]
    """Declared dependencies, as in `project.dependencies`."""
    workspace_dependencies: frozenset[str]
    """Packages of the members it depends on."""
    task_types: frozenset[str]
    """Otter task types in its `pps.tasks` entry points: the modules of each declared package."""


def _task_types(src: Path, packages: list[str]) -> frozenset[str]:
    """Module names in each task package, found in `src` without importing anything."""
    folders = [src / package.replace('.', '/') for package in packages]
    return frozenset(m.stem for folder in folders for m in folder.glob('*.py') if m.stem != '__init__')


def _member(root: Path, path: Path) -> Member:
    pyproject = tomllib.loads((root / path / 'pyproject.toml').read_text())
    sources = pyproject.get('tool', {}).get('uv', {}).get('sources', {})
    task_packages = list(pyproject['project'].get('entry-points', {}).get(TASKS_ENTRY_POINT_GROUP, {}).values())
    return Member(
        name=path.name if path != Path() else '',
        package=canonical_name(pyproject['project']['name']),
        path=path,
        requirements=tuple(pyproject['project'].get('dependencies', [])),
        workspace_dependencies=frozenset(canonical_name(n) for n, s in sources.items() if s.get('workspace')),
        task_types=_task_types(root / path / 'src', task_packages),
    )


def members(root: Path = ROOT) -> list[Member]:
    """Core, then every folder in `sources/` holding a `pyproject.toml`, by name."""
    paths = sorted(p.parent.relative_to(root) for p in (root / SOURCES).glob('*/pyproject.toml'))
    return [_member(root, Path()), *(_member(root, p) for p in paths)]


def task_type_collisions(root: Path = ROOT) -> dict[str, list[str]]:
    """Task types declared by more than one member, with the packages declaring them.

    Otter keys tasks by module name, so one would silently override the other.
    """
    declaring: dict[str, list[str]] = {}
    for member in members(root):
        for task_type in member.task_types:
            declaring.setdefault(task_type, []).append(member.package)
    return {t: packages for t, packages in sorted(declaring.items()) if len(packages) > 1}


def dependencies(all_members: list[Member], package: str) -> set[str]:
    """Packages of the members `package` depends on, directly or not."""
    by_package = {m.package: m for m in all_members}
    found: set[str] = set()
    pending = set(by_package[package].workspace_dependencies)
    while pending:
        found |= pending
        pending = {d for p in pending for d in by_package[p].workspace_dependencies} - found
    return found


def dependants(all_members: list[Member], packages: set[str]) -> list[Member]:
    """The members of `packages` and every member depending on one of them, directly or not."""
    return [m for m in all_members if m.package in packages or dependencies(all_members, m.package) & packages]


def dockerfile_stages(text: str) -> dict[str, str]:
    """Each named stage of a Dockerfile, from its `FROM … AS <name>` line to the next `FROM`.

    Names are lowercase, as Docker matches them. The text outside named stages is under ''.
    """
    stages: dict[str, str] = {'': ''}
    name = ''
    for line in text.splitlines(keepends=True):
        if m := re.match(r'\s*FROM\s+(?:--\S+\s+)*\S+(?:\s+AS\s+(\S+))?\s*$', line, re.IGNORECASE):
            name = (m.group(1) or '').lower()
            stages.setdefault(name, '')
        stages[name] += line
    return stages


def affected(root: Path, changed: list[str]) -> list[Member]:
    """Members to check after a change to `changed`, paths relative to the repository root.

    A change in a member's folder affects the member and every member depending on it,
    directly or not. A change in `docs/` affects no member. Any other change in the
    workspace (core, lockfile, Dockerfile), to a file in `REPO_TRIGGERS` or in
    `REPO_TRIGGER_FOLDERS` affects every member. The workspace sits at the top of the repository.
    """
    all_members = members(root)
    prefix = f'{root.name}/'
    by_name = {m.name: m for m in all_members if m.name}
    selected: set[str] = set()
    for path in changed:
        if path in REPO_TRIGGERS or path.startswith(REPO_TRIGGER_FOLDERS):
            return all_members
        if not path.startswith(prefix):
            continue
        parts = Path(path.removeprefix(prefix)).parts
        if parts[0] == DOCS:
            continue
        if parts[0] != SOURCES:
            return all_members
        if len(parts) > 1 and parts[1] in by_name:
            selected.add(by_name[parts[1]].package)
    return dependants(all_members, selected)


def _print(selected: list[Member]) -> None:
    print(json.dumps([{'member': m.name, 'package': m.package} for m in selected]))  # noqa: T201


def main(argv: list[str]) -> int:
    match argv:
        case ['affected']:
            _print(affected(ROOT, [line.strip() for line in sys.stdin if line.strip()]))
        case ['members']:
            _print(members())
        case ['dependants']:
            _print(dependants(members(), {canonical_name(line.strip()) for line in sys.stdin if line.strip()}))
        case ['stages']:
            stages = dockerfile_stages((ROOT / DOCKERFILE).read_text())
            print(json.dumps(sorted(n for n in stages if n)))  # noqa: T201
        case _:
            print('usage: python -m pps.workspace {affected|members|dependants|stages}', file=sys.stderr)  # noqa: T201
            return 2
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
