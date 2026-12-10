"""Members of the workspace, the members a change affects, and their lockfile exports."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from pps.workspace import (
    Member,
    affected,
    canonical_name,
    dependants,
    dependencies,
    dockerfile_stages,
    members,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_member(root: Path, path: str, name: str, workspace_deps: tuple[str, ...] = ()) -> None:
    sources = ''.join(f'{d} = {{ workspace = true }}\n' for d in workspace_deps)
    (root / path).mkdir(parents=True, exist_ok=True)
    (root / path / 'pyproject.toml').write_text(
        f'[project]\nname = "{name}"\nversion = "0"\ndependencies = {list(workspace_deps)!r}\n'
        f'[tool.uv.sources]\n{sources}'
    )


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A workspace at `pps/`: core, `a`, `b` depending on `a`, `c` depending on `b`, and `d`."""
    root = tmp_path / 'pps'
    _write_member(root, '.', 'PPS')
    _write_member(root, 'sources/a', 'pps-a', ('pps',))
    _write_member(root, 'sources/b', 'pps-b', ('pps', 'pps-a'))
    _write_member(root, 'sources/c', 'pps-c', ('pps-b',))
    _write_member(root, 'sources/d', 'pps-d', ('pps',))
    (root / 'sources' / 'not_a_member').mkdir()
    return root


def _packages(selected: list[Member]) -> list[str]:
    return [m.package for m in selected]


def naming_problems(root: Path) -> list[str]:
    """Members breaking the convention: folder `<f>`, distribution `pps-<canonical f>`, import `pps_<f>`."""
    problems = []
    for member in members(root):
        if not member.name:
            continue
        name = tomllib.loads((root / member.path / 'pyproject.toml').read_text())['project']['name']
        if name != f'pps-{canonical_name(member.name)}':
            problems.append(f'{member.path}: distribution {name}, not pps-{canonical_name(member.name)}')
        if not (root / member.path / 'src' / f'pps_{member.name}').is_dir():
            problems.append(f'{member.path}: no source package src/pps_{member.name}')
    return problems


def test_every_member_follows_the_naming_convention():
    assert [m.name for m in members(ROOT) if m.name]
    assert naming_problems(ROOT) == []


def test_a_member_breaking_the_naming_convention_is_caught(tmp_path: Path):
    root = tmp_path / 'pps'
    _write_member(root, '.', 'pps')
    for folder, name in (('gwas_catalog', 'pps-gwas-catalog'), ('finngen', 'pps-fin-gen'), ('ukb', 'pps-ukb')):
        _write_member(root, f'sources/{folder}', name)
        (root / 'sources' / folder / 'src' / f'pps_{folder}').mkdir(parents=True)
    (root / 'sources' / 'ukb' / 'src' / 'pps_ukb').rename(root / 'sources' / 'ukb' / 'src' / 'ukb')

    assert naming_problems(root) == [
        'sources/finngen: distribution pps-fin-gen, not pps-finngen',
        'sources/ukb: no source package src/pps_ukb',
    ]


def test_members_lists_core_then_sources(workspace: Path):
    found = members(workspace)

    assert [(m.name, m.package, m.path) for m in found] == [
        ('', 'pps', Path()),
        ('a', 'pps-a', Path('sources/a')),
        ('b', 'pps-b', Path('sources/b')),
        ('c', 'pps-c', Path('sources/c')),
        ('d', 'pps-d', Path('sources/d')),
    ]
    assert found[2].workspace_dependencies == frozenset({'pps', 'pps-a'})


def test_spark_member_depends_on_core():
    spark = {m.package: m for m in members(ROOT)}['pps-spark']

    assert spark.name == 'spark'
    assert spark.workspace_dependencies == frozenset({'pps'})


@pytest.mark.parametrize(
    ('changed', 'expected'),
    [
        (['pps/sources/b/src/pps_b/steps.py'], ['pps-b', 'pps-c']),
        (['pps/sources/a/tests/test_x.py'], ['pps-a', 'pps-b', 'pps-c']),
        (['pps/sources/d/pyproject.toml', 'pps/sources/c/README.md'], ['pps-c', 'pps-d']),
        (['pps/sources/gone/pyproject.toml'], []),
        (['pis/src/pis/core.py', 'pps-like/file'], []),
        (['pps/docs/decisions/0001-use-a-uv-workspace.md', 'pps/docs/sources/a/status.yaml'], []),
    ],
)
def test_a_member_change_selects_the_member_and_its_dependants(
    workspace: Path, changed: list[str], expected: list[str]
):
    assert _packages(affected(workspace, changed)) == expected


@pytest.mark.parametrize(
    'changed',
    [
        'pps/src/pps/core.py',
        'pps/tests/test_core.py',
        'pps/uv.lock',
        'pps/Dockerfile',
        'pps/pyproject.toml',
        'ruff.toml',
        '.github/workflows/check.yaml',
        'orchestration/tests/fixtures/pps_step_configs/pps_smoke.smoke.yaml',
        'orchestration/src/orchestration/dags/pps_smoke/config.yaml',
        'orchestration/src/orchestration/dags/pps_smoke_batch/pps.yaml',
    ],
)
def test_a_shared_change_selects_every_member(workspace: Path, changed: str):
    assert _packages(affected(workspace, [changed])) == ['pps', 'pps-a', 'pps-b', 'pps-c', 'pps-d']


def test_cli_prints_the_affected_members_as_json_with_the_standard_library_only():
    result = subprocess.run(
        [sys.executable, '-S', '-m', 'pps.workspace', 'affected'],
        input='pis/x.py\npps/sources/spark/src/pps_spark/session.py\n',
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
    )

    # with its dependants, e.g. pps-smoke-spark
    assert {'member': 'spark', 'package': 'pps-spark'} in json.loads(result.stdout)


def test_cli_prints_every_member():
    result = subprocess.run(
        [sys.executable, '-S', '-m', 'pps.workspace', 'members'],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
    )

    assert json.loads(result.stdout) == [{'member': m.name, 'package': m.package} for m in members(ROOT)]


def test_dependants_are_the_members_and_every_member_depending_on_them(workspace: Path):
    assert _packages(dependants(members(workspace), {'pps-a', 'pps-d'})) == ['pps-a', 'pps-b', 'pps-c', 'pps-d']


def test_dependencies_are_every_member_a_member_depends_on(workspace: Path):
    assert dependencies(members(workspace), 'pps-c') == {'pps', 'pps-a', 'pps-b'}


def test_cli_prints_the_members_and_their_dependants():
    result = subprocess.run(
        [sys.executable, '-S', '-m', 'pps.workspace', 'dependants'],
        input='pps-spark\n',
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
    )

    expected = dependants(members(ROOT), {'pps-spark'})
    assert json.loads(result.stdout) == [{'member': m.name, 'package': m.package} for m in expected]
    assert {'member': 'smoke_spark', 'package': 'pps-smoke-spark'} in json.loads(result.stdout)


DOCKERFILE = """# syntax=docker/dockerfile:1
ARG PY=3.11
FROM python:${PY}-slim AS base
RUN echo base

from base as Spark
RUN echo spark
FROM base
RUN echo last
"""


def test_dockerfile_stages_run_from_their_from_line_to_the_next():
    assert dockerfile_stages(DOCKERFILE) == {
        '': '# syntax=docker/dockerfile:1\nARG PY=3.11\nFROM base\nRUN echo last\n',
        'base': 'FROM python:${PY}-slim AS base\nRUN echo base\n\n',
        'spark': 'from base as Spark\nRUN echo spark\n',
    }


def test_cli_prints_the_stages_of_the_workspace_dockerfile():
    result = subprocess.run(
        [sys.executable, '-S', '-m', 'pps.workspace', 'stages'],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
    )

    assert json.loads(result.stdout) == sorted(n for n in dockerfile_stages((ROOT / 'Dockerfile').read_text()) if n)


BASE_STAGE = 'base'
"""The workspace Dockerfile stage holding core, which every member stage builds on."""


def test_each_workspace_dockerfile_stage_but_base_is_a_member_folder():
    """A stage named after no member folder would build no member image, silently."""
    stages = {n for n in dockerfile_stages((ROOT / 'Dockerfile').read_text()) if n}
    folders = {m.name for m in members(ROOT) if m.name}

    assert BASE_STAGE in stages
    assert stages - {BASE_STAGE} <= folders


def test_member_stage_installs_its_member_on_core():
    stages = dockerfile_stages((ROOT / 'Dockerfile').read_text())

    assert re.match(rf'FROM {BASE_STAGE} AS smoke_polars\n', stages['smoke_polars'], re.IGNORECASE)
    assert 'uv sync --frozen --no-dev --package pps-smoke-polars' in stages['smoke_polars']


def test_default_target_is_core():
    """`docker build pps`, as the core image is published, builds the base stage only."""
    text = (ROOT / 'Dockerfile').read_text()
    froms = [line.strip() for line in text.splitlines() if re.match(r'\s*FROM\s', line, re.IGNORECASE)]

    assert froms[-1] == f'FROM {BASE_STAGE}'


def _declare_tasks(root: Path, path: str, package: str, modules: tuple[str, ...]) -> None:
    pyproject = root / path / 'pyproject.toml'
    pyproject.write_text(pyproject.read_text() + f'[project.entry-points."pps.tasks"]\ntasks = "{package}"\n')
    folder = root / path / 'src' / package.replace('.', '/')
    folder.mkdir(parents=True)
    for name in ('__init__', *modules):
        (folder / f'{name}.py').touch()
    (folder / 'helpers').mkdir()


def _pyproject(root: Path, member: Member) -> dict:
    return tomllib.loads((root / member.path / 'pyproject.toml').read_text())


def _task_types(root: Path, member: Member) -> frozenset[str]:
    """Otter task types of `member`: the modules of each package in its `pps.tasks` entry points."""
    packages = _pyproject(root, member)['project'].get('entry-points', {}).get('pps.tasks', {}).values()
    folders = [root / member.path / 'src' / package.replace('.', '/') for package in packages]
    return frozenset(m.stem for folder in folders for m in folder.glob('*.py') if m.stem != '__init__')


def _task_type_collisions(root: Path) -> dict[str, list[str]]:
    """Task types declared by more than one member, with the packages declaring them."""
    declaring: dict[str, list[str]] = {}
    for member in members(root):
        for task_type in _task_types(root, member):
            declaring.setdefault(task_type, []).append(member.package)
    return {t: packages for t, packages in sorted(declaring.items()) if len(packages) > 1}


def test_task_type_collisions_name_the_members_declaring_a_task_type_twice(workspace: Path):
    _declare_tasks(workspace, 'sources/a', 'pps_a.tasks', ('pyspark', 'fetch'))
    _declare_tasks(workspace, 'sources/b', 'pps_b.tasks', ('pyspark',))
    _declare_tasks(workspace, 'sources/d', 'pps_d.tasks', ('helpers_task',))

    assert _task_type_collisions(workspace) == {'pyspark': ['pps-a', 'pps-b']}


def test_no_two_members_declare_the_same_task_type():
    """Otter keys tasks by module name, so a duplicate would silently override another task."""
    assert _task_type_collisions(ROOT) == {}


def test_the_spark_member_declares_the_pyspark_task():
    assert _task_types(ROOT, {m.package: m for m in members(ROOT)}['pps-spark']) == frozenset({'pyspark'})


def _export(package: str) -> set[str]:
    """Names in the lockfile export of `package`, workspace members by their package name."""
    uv = shutil.which('uv')
    assert uv, 'uv not found on PATH'
    result = subprocess.run(
        [uv, 'export', '--frozen', '--no-hashes', '--no-header', '--no-dev', '--package', package],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    by_path = {m.path: m.package for m in members(ROOT)}
    names = set()
    for line in result.stdout.splitlines():
        if line.startswith('-e '):
            names.add(by_path[Path(line.removeprefix('-e '))])
        elif m := re.match(r'([A-Za-z0-9][A-Za-z0-9._-]*)==', line):
            names.add(canonicalize_name(m.group(1)))
    return names


def _extra_dependencies(package: str, extra: str) -> set[str]:
    lock = tomllib.loads((ROOT / 'uv.lock').read_text())
    entry = next(p for p in lock['package'] if p['name'] == package)
    return {canonicalize_name(d['name']) for d in entry.get('optional-dependencies', {}).get(extra, [])}


def _declared_closure(member: Member) -> set[str]:
    """`member`, its declared dependencies and the dependencies of their extras, through workspace members."""
    by_package = {m.package: m for m in members(ROOT)}
    closure = {member.package}
    for requirement in map(Requirement, _pyproject(ROOT, member)['project'].get('dependencies', [])):
        name = canonicalize_name(requirement.name)
        if name in member.workspace_dependencies:
            closure |= _declared_closure(by_package[name])
            continue
        closure.add(name)
        for extra in requirement.extras:
            closure |= _extra_dependencies(name, extra)
    return closure


@pytest.mark.parametrize('member', members(ROOT), ids=lambda m: m.package)
def test_export_contains_the_declared_dependency_closure(member: Member):
    assert _declared_closure(member) - _export(member.package) == set()


def test_core_export_has_no_spark():
    assert {'pyspark', 'delta-spark', 'hail'} & _export('pps') == set()
