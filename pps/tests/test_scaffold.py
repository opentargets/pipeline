"""Tests for `pps scaffold <name> --kind one-time|incremental|shared --engine polars|spark`.

Each scaffold runs in a copy of the workspace, in a throwaway repository. The default tier
scaffolds without the relock. The `network` tier relocks, which reads the package index
(after `uv sync --frozen` the uv cache holds core's wheels but not the index pages a
resolution needs), and runs the member's checks offline, from the wheels core installed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from pps import scaffold as scaffold_module
from pps import status
from pps.core import TOOLS
from pps.errors import RelockError
from pps.scaffold import Engine, main, scaffold
from pps.workspace import ROOT, affected, dockerfile_stages, members

REPO = ROOT.parent
NAME = 'example_source'
PACKAGE = 'pps-example-source'
IGNORED = shutil.ignore_patterns('.venv', '__pycache__', '.ruff_cache', '.pytest_cache', 'docs')


def git(repo: Path, *args: str) -> None:
    subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True)


def workspace_copy(repo: Path) -> Path:
    """A copy of the pps workspace, without its docs, in a git repository at `repo`."""
    shutil.copytree(ROOT, repo / 'pps', ignore=IGNORED)
    for path in ('ruff.toml', 'common.mk'):
        shutil.copy(REPO / path, repo / path)
    git(repo, 'init', '-q', '-b', 'main')
    return repo / 'pps'


def make(root: Path, target: str, member: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in {'VIRTUAL_ENV', 'UV_PROJECT_ENVIRONMENT'}}
    return subprocess.run(
        ['make', '-C', str(root), target, f'MEMBER={member}'],
        capture_output=True,
        text=True,
        env={**env, 'UV_OFFLINE': '1'},
        check=False,
    )


def locked_packages(root: Path) -> set[str]:
    return {p['name'] for p in tomllib.loads((root / 'uv.lock').read_text())['package']}


@pytest.fixture(scope='module')
def datasource(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A workspace copy with the incremental datasource `example_source` scaffolded, not relocked."""
    root = workspace_copy(tmp_path_factory.mktemp('repo'))
    scaffold(root, NAME, 'incremental', Engine.POLARS, lock=None)
    return root


@pytest.fixture(scope='module')
def locked(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A workspace copy with `example_source` scaffolded and relocked by `pps scaffold`."""
    root = workspace_copy(tmp_path_factory.mktemp('repo'))
    assert main([NAME, '--kind', 'incremental', '--engine', 'polars', '--root', str(root)]) == 0
    return root


def test_scaffold_is_a_tool():
    assert 'scaffold' in TOOLS


@pytest.mark.parametrize('name', ['Example', 'example-source', '1source', 'example__source', 'source_'])
def test_a_name_that_is_no_snake_case_identifier_is_rejected(tmp_path: Path, name: str):
    (tmp_path / 'pps').mkdir()

    assert main([name, '--kind', 'shared', '--engine', 'polars', '--root', str(tmp_path / 'pps')]) == 1
    assert list((tmp_path / 'pps').iterdir()) == []


@pytest.mark.parametrize(
    ('existing', 'kind'),
    [('sources/example_source/pyproject.toml', 'shared'), ('docs/sources/example_source/status.yaml', 'one-time')],
)
def test_an_existing_member_or_datasource_is_kept(tmp_path: Path, existing: str, kind: str):
    root = tmp_path / 'pps'
    (root / existing).parent.mkdir(parents=True)
    (root / existing).write_text('kept\n')
    before = sorted(root.rglob('*'))

    assert main([NAME, '--kind', kind, '--engine', 'polars', '--root', str(root)]) == 1
    assert sorted(root.rglob('*')) == before
    assert (root / existing).read_text() == 'kept\n'


def test_the_member_depends_on_core_through_the_workspace(datasource: Path):
    pyproject = tomllib.loads((datasource / 'sources' / NAME / 'pyproject.toml').read_text())
    core = tomllib.loads((datasource / 'pyproject.toml').read_text())

    assert pyproject['project']['name'] == PACKAGE
    assert 'pps' in pyproject['project']['dependencies']
    assert pyproject['tool']['uv']['sources'] == {'pps': {'workspace': True}, 'pps-polars': {'workspace': True}}
    assert pyproject['dependency-groups']['dev'] == core['dependency-groups']['dev']
    assert pyproject['build-system'] == core['build-system']
    assert pyproject['tool']['ruff'] == {'extend': '../../../ruff.toml'}
    assert 'test' in pyproject['dependency-groups']


def test_the_member_has_an_example_step_its_test_and_schema(datasource: Path):
    member = datasource / 'sources' / NAME

    assert (member / 'src' / 'pps_example_source' / '__init__.py').exists()
    assert 'def example(' in (member / 'src' / 'pps_example_source' / 'steps.py').read_text()
    assert list((member / 'tests').glob('test_*.py'))
    assert list(json.loads((member / 'steps.schema.json').read_text())) == [f'{NAME}.example']


def test_a_datasource_starts_verifying_with_an_empty_decisions_folder(datasource: Path):
    docs = datasource / 'docs' / 'sources' / NAME
    record = status.Status.model_validate(yaml.safe_load((docs / 'status.yaml').read_text()))

    expected = status.Status(source=NAME, kind=status.Kind.INCREMENTAL, phase=status.Phase.VERIFYING, member=PACKAGE)
    assert record == expected
    assert [p.name for p in (docs / 'decisions').iterdir()] == ['.gitkeep']
    assert status.check(datasource) == []


def test_no_dag_folder_is_created(datasource: Path):
    assert not (datasource.parent / status.DAGS).exists()


@pytest.mark.network
def test_the_relock_adds_only_the_member(locked: Path):
    before = tomllib.loads((ROOT / 'uv.lock').read_text())
    after = tomllib.loads((locked / 'uv.lock').read_text())

    assert after['revision'] == before['revision'] == 5
    assert locked_packages(locked) == locked_packages(ROOT) | {PACKAGE}


def test_ci_and_the_release_scripts_discover_the_member(datasource: Path):
    assert PACKAGE in {m.package for m in members(datasource)}
    changed = [f'pps/sources/{NAME}/src/pps_example_source/steps.py']
    assert [m.package for m in affected(datasource, changed)] == [PACKAGE]

    script = f'import sys; sys.path.insert(0, {str(REPO / "scripts")!r}); import tag; print(sorted(tag.member_dirs()))'
    found = subprocess.run(
        [sys.executable, '-c', script], cwd=datasource.parent, capture_output=True, text=True, check=True
    )
    assert PACKAGE in found.stdout


@pytest.mark.network
@pytest.mark.parametrize('target', ['test', 'lint', 'schema-check'])
def test_the_member_passes_its_own_checks(locked: Path, target: str):
    result = make(locked, target, NAME)

    assert result.returncode == 0, result.stdout + result.stderr


def test_a_shared_member_has_no_docs(tmp_path: Path):
    root = workspace_copy(tmp_path)

    scaffold(root, 'shared_io', 'shared', Engine.SPARK, lock=None)

    assert (root / 'sources' / 'shared_io' / 'pyproject.toml').exists()
    assert not (root / 'docs').exists()


def test_the_lock_command_is_resolved_before_anything_is_written(tmp_path: Path):
    root = workspace_copy(tmp_path)
    (root / 'Dockerfile').write_text('FROM python:3.11-slim\n')

    assert main([NAME, '--kind', 'incremental', '--engine', 'polars', '--root', str(root)]) == 1
    assert not (root / 'sources' / NAME).exists()
    assert not (root / 'docs').exists()


def test_a_failed_relock_removes_what_the_scaffold_wrote(tmp_path: Path):
    root = workspace_copy(tmp_path)
    lockfile = (root / 'uv.lock').read_text()

    with pytest.raises(RelockError, match='`false` failed'):
        scaffold(root, NAME, 'incremental', Engine.POLARS, lock=['false'])

    assert not (root / 'sources' / NAME).exists()
    assert not (root / 'docs').exists()
    assert (root / 'uv.lock').read_text() == lockfile
    scaffold(root, NAME, 'incremental', Engine.POLARS, lock=None)


def test_a_failed_schema_generation_removes_what_the_scaffold_wrote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = workspace_copy(tmp_path)
    (root / 'docs' / 'sources').mkdir(parents=True)

    def broken(package: str, root: Path) -> dict:
        raise RuntimeError('import failed')

    monkeypatch.setattr(scaffold_module, 'member_schema', broken)

    with pytest.raises(RuntimeError, match='import failed'):
        scaffold(root, NAME, 'one-time', Engine.POLARS, lock=None)
    assert not (root / 'sources' / NAME).exists()
    assert list((root / 'docs' / 'sources').iterdir()) == []


def test_a_polars_member_gets_its_dockerfile_stage(datasource: Path):
    stage = dockerfile_stages((datasource / 'Dockerfile').read_text())[NAME]

    assert f'uv sync --frozen --no-dev --package {PACKAGE}' in stage


def test_a_member_depends_on_its_engine(datasource: Path, tmp_path: Path):
    polars = tomllib.loads((datasource / 'sources' / NAME / 'pyproject.toml').read_text())
    root = workspace_copy(tmp_path)
    scaffold(root, 'spark_source', 'one-time', Engine.SPARK, lock=None)
    spark = tomllib.loads((root / 'sources' / 'spark_source' / 'pyproject.toml').read_text())

    assert 'pps-polars' in polars['project']['dependencies']
    assert spark['tool']['uv']['sources']['pps-spark'] == {'workspace': True}
    assert 'spark_source' not in dockerfile_stages((root / 'Dockerfile').read_text())


def test_a_failed_scaffold_restores_the_dockerfile(tmp_path: Path):
    root = workspace_copy(tmp_path)
    dockerfile = (root / 'Dockerfile').read_text()

    with pytest.raises(RelockError):
        scaffold(root, NAME, 'incremental', Engine.POLARS, lock=['false'])

    assert (root / 'Dockerfile').read_text() == dockerfile


@pytest.mark.network
def test_the_member_runs_its_example_step_through_pps(locked: Path, tmp_path: Path):
    assert make(locked, 'sync', NAME).returncode == 0
    destination = tmp_path / 'output' / 'example.txt'
    step = {'name': 'polars example', 'step': f'{NAME}.example', 'settings': {'destination': str(destination)}}
    (tmp_path / 'pps.yaml').write_text(yaml.safe_dump({'steps': {'example': [step]}}))
    pps = locked / 'sources' / NAME / '.venv' / 'bin' / 'pps'

    result = subprocess.run(
        [str(pps), '-c', 'pps.yaml', '-s', 'example', '-w', 'work'], cwd=tmp_path, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert destination.read_text() == f'hello from {PACKAGE}\n'
