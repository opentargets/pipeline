"""Tests for scaffolding a pep: `pep scaffold <name> [--add-pts]`."""

import subprocess
import tomllib
from pathlib import Path

import pytest

from pep_tools.cli import main
from pep_tools.errors import LockError, PepExistsError
from pep_tools.scaffold import scaffold
from pep_tools.status import DAGS, check

TOOLS_PYPROJECT = """\
[project]
name = "pep-tools"
version = "27.3.0rc0"
dependencies = []

[dependency-groups]
dev = ["ruff==0.17.6", "ty==0.0.115"]
test = ["pytest>=9.0.3"]

[build-system]
requires = ["uv_build>=0.13.13,<0.14.0"]
build-backend = "uv_build"
"""

WORKSPACE = """\
// pipeline.code-workspace
{
\t"folders": [
\t\t{
\t\t\t"name": "pts",
\t\t\t"path": "pts"
\t\t},
\t\t{
\t\t\t"name": "pipeline (root)",
\t\t\t"path": "."
\t\t}
\t],
\t"settings": {
\t\t"files.exclude": {
\t\t\t"pep": true,
\t\t}
\t}
}
"""


def git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True).stdout


def fake_lock(folder: Path) -> None:
    """Lock as `uv lock` does, without the network: a lockfile next to the pyproject."""
    (folder / 'uv.lock').write_text('version = 1\nrevision = 5\n')


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with pep-tools, the VS Code workspace and pts release tags."""
    git(tmp_path, 'init', '-q', '-b', 'main')
    git(tmp_path, 'config', 'user.email', 'pep@opentargets.org')
    git(tmp_path, 'config', 'user.name', 'pep')
    (tmp_path / 'pep' / 'tools').mkdir(parents=True)
    (tmp_path / 'pep' / 'tools' / 'pyproject.toml').write_text(TOOLS_PYPROJECT)
    (tmp_path / 'pipeline.code-workspace').write_text(WORKSPACE)
    (tmp_path / DAGS).mkdir(parents=True)
    git(tmp_path, 'add', '-A')
    git(tmp_path, 'commit', '-q', '-m', 'repository')
    for tag in ('pts@v27.3.0rc9', 'pts@v27.3.0rc10', 'pts@v27.3.0rc11.dev1.feat-x.abc1234'):
        git(tmp_path, 'tag', tag)
    return tmp_path


def test_a_scaffold_writes_the_module_the_dag_folder_and_the_status(repo: Path) -> None:
    created = scaffold(repo, 'ukb_ppp', lock=fake_lock).files
    module = repo / 'pep' / 'pipelines' / 'ukb_ppp'
    assert {p.relative_to(repo).as_posix() for p in created} == {
        'pep/pipelines/ukb_ppp/pyproject.toml',
        'pep/pipelines/ukb_ppp/uv.lock',
        'pep/pipelines/ukb_ppp/src/pep_ukb_ppp/__init__.py',
        'pep/pipelines/ukb_ppp/tests/test_pep_ukb_ppp.py',
        f'{DAGS}/ukb_ppp/config.yaml',
        f'{DAGS}/ukb_ppp/__init__.py',
        f'{DAGS}/ukb_ppp/.airflowignore',
        'pep/docs/ukb_ppp/status.toml',
    }
    pyproject = tomllib.loads((module / 'pyproject.toml').read_text())
    assert pyproject['project']['name'] == 'pep-ukb-ppp'
    assert pyproject['project']['dependencies'] == []
    assert pyproject['dependency-groups'] == {'dev': ['ruff==0.17.6', 'ty==0.0.115'], 'test': ['pytest>=9.0.3']}
    assert pyproject['build-system']['requires'] == ['uv_build>=0.13.13,<0.14.0']
    assert pyproject['tool']['ruff']['extend'] == '../../../ruff.toml'
    assert check(repo).problems == ()


def test_the_dag_config_has_every_top_level_field_empty(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', lock=fake_lock)
    config = (repo / DAGS / 'ukb_ppp' / 'config.yaml').read_text()
    for line in ("description: ''", 'env: test', '  prod:', '  test:', "      pep_ref: ''", 'setup: []', 'steps: {}'):
        assert f'\n{line}' in config
    assert 'build_staging_dag(config)' in (repo / DAGS / 'ukb_ppp' / '__init__.py').read_text()


def test_airflow_skips_the_dag_folder_until_its_config_is_filled_in(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', lock=fake_lock)
    ignore = (repo / DAGS / 'ukb_ppp' / '.airflowignore').read_text()
    assert ignore.splitlines()[-1] == '*'


def test_add_pts_depends_on_the_latest_pts_release_from_its_tag(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', add_pts=True, lock=fake_lock)
    pyproject = tomllib.loads((repo / 'pep' / 'pipelines' / 'ukb_ppp' / 'pyproject.toml').read_text())
    assert pyproject['project']['dependencies'] == [
        'pts @ git+https://github.com/opentargets/pipeline@pts%40v27.3.0rc10#subdirectory=pts'
    ]


def test_the_pep_is_added_to_the_vs_code_workspace_before_the_root(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', lock=fake_lock)
    workspace = (repo / 'pipeline.code-workspace').read_text()
    assert workspace == WORKSPACE.replace(
        '\t\t{\n\t\t\t"name": "pipeline (root)"',
        '\t\t{\n\t\t\t"name": "pep: ukb_ppp",\n\t\t\t"path": "pep/pipelines/ukb_ppp"\n\t\t},\n'
        '\t\t{\n\t\t\t"name": "pipeline (root)"',
    )


def test_a_workspace_without_the_root_folder_is_left_alone(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (repo / 'pipeline.code-workspace').write_text('{"folders": []}\n')
    assert main(['scaffold', 'ukb_ppp', '--repo', str(repo)], lock=fake_lock) == 0
    assert (repo / 'pipeline.code-workspace').read_text() == '{"folders": []}\n'
    assert '"path": "pep/pipelines/ukb_ppp"' in capsys.readouterr().out


def test_an_existing_pep_is_not_overwritten(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', lock=fake_lock)
    with pytest.raises(PepExistsError, match='pep/pipelines/ukb_ppp exists'):
        scaffold(repo, 'ukb_ppp', lock=fake_lock)


def test_a_failed_lock_leaves_no_partial_pep(repo: Path) -> None:
    def failing_lock(folder: Path) -> None:
        raise LockError(f'uv lock failed in {folder}: No solution found')

    before = git(repo, 'status', '--porcelain', '--untracked-files=all')
    with pytest.raises(LockError):
        scaffold(repo, 'ukb_ppp', lock=failing_lock)
    assert git(repo, 'status', '--porcelain', '--untracked-files=all') == before
    assert not (repo / 'pep' / 'pipelines').exists()


def test_the_command_line_rejects_a_name_that_is_not_snake_case(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(['scaffold', 'UkbPpp', '--repo', str(repo)], lock=fake_lock) == 1
    assert capsys.readouterr().err == "pep: 'UkbPpp' is not a snake_case name, e.g. ukb_ppp\n"


def test_a_pep_from_tested_on_has_a_live_dag_folder(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', lock=fake_lock)
    status = repo / 'pep' / 'docs' / 'ukb_ppp' / 'status.toml'
    status.write_text(
        'pep = "ukb_ppp"\nphase = "tested"\n\n[[history]]\nphase = "approved"\npr = 1\nmerged = 2026-12-10\n'
        '\n[[history]]\nphase = "tested"\npr = 2\nmerged = 2026-12-11\n'
    )
    assert check(repo).problems == (
        f'pep/docs/ukb_ppp/status.toml: phase tested runs the DAG, so {DAGS}/ukb_ppp/.airflowignore is gone',
    )
