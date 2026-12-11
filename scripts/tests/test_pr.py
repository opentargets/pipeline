"""scripts/pr.py on a throwaway repository with packages, pep-tools, two peps and a local origin.

Run from the repository root (pytest and packaging, as the scripts use):

    uv run --no-project --with pytest==9.0.3 --with packaging==26.2 pytest scripts/tests -rxs
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PACKAGES = ('orchestration', 'pis', 'pts', 'pos', 'datamodels')
INITIAL = '1.0.0rc1'
PEP_INITIAL = '2026.1.1'
PEPS = ('alpha', 'beta')
"""Peps of the throwaway repository, each its own uv project in pep/pipelines/."""
ENV = {
    **os.environ,
    'UV_OFFLINE': '1',
    'UV_NO_PROGRESS': '1',
    'GIT_CONFIG_GLOBAL': os.devnull,
}


def run(cwd: Path, *cmd: str) -> str:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=ENV)
    assert result.returncode == 0, f'{cmd} failed:\n{result.stdout}\n{result.stderr}'
    return result.stdout.strip()


def write(root: Path, files: dict[str, str]) -> None:
    for path, content in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(content)


def pyproject(name: str, version: str, dependencies: list[str]) -> str:
    return (
        f'[project]\nname = "{name}"\nversion = "{version}"\nrequires-python = ">=3.11"\n'
        f'dependencies = {dependencies!r}\n'.replace("'", '"')
    )


def commit(repo: Path, files: dict[str, str], message: str = 'change') -> None:
    write(repo, files)
    run(repo, 'git', 'add', '-A')
    run(repo, 'git', 'commit', '-qm', message)


def tags(repo: Path) -> set[str]:
    return set(run(repo, 'git', 'tag').splitlines())


def head(repo: Path) -> str:
    return run(repo, 'git', 'rev-parse', 'HEAD')


def bump(repo: Path) -> set[str]:
    """Run pr.py as the bump workflow does, and return the tags it created."""
    before = tags(repo)
    run(repo, sys.executable, 'scripts/pr.py')
    return tags(repo) - before


def version_of(repo: Path, folder: str) -> str:
    return tomllib.loads((repo / folder / 'pyproject.toml').read_text())['project']['version']


@pytest.fixture(scope='session')
def uv() -> str:
    found = shutil.which('uv')
    assert found, 'uv not found on PATH'
    return found


@pytest.fixture
def repo(tmp_path: Path, uv: str) -> Path:
    """Released packages, pep-tools, and the peps `alpha` and `beta`, each with its own lock."""
    origin, repo = tmp_path / 'origin.git', tmp_path / 'repo'
    run(tmp_path, 'git', 'init', '-q', '--bare', '-b', 'main', str(origin))
    run(tmp_path, 'git', 'clone', '-q', str(origin), str(repo))
    run(repo, 'git', 'config', 'user.name', 'test')
    run(repo, 'git', 'config', 'user.email', 'test@example.com')

    shutil.copytree(REPO / 'scripts', repo / 'scripts', ignore=shutil.ignore_patterns('tests', '__pycache__'))
    write(
        repo,
        {
            '.gitignore': '.venv/\n__pycache__/\n',
            **{f'{p}/pyproject.toml': pyproject(p, INITIAL, []) for p in PACKAGES},
            'pep/tools/pyproject.toml': pyproject('pep-tools', INITIAL, []),
            **{f'pep/pipelines/{name}/pyproject.toml': pyproject(f'pep-{name}', PEP_INITIAL, []) for name in PEPS},
        },
    )
    for package in (*PACKAGES, 'pep/tools', *(f'pep/pipelines/{name}' for name in PEPS)):
        run(repo / package, uv, 'lock', '-q')
    run(repo, 'git', 'add', '-A')
    run(repo, 'git', 'commit', '-qm', 'initial')
    for package in PACKAGES:
        run(repo, 'git', 'tag', f'{package}@v{INITIAL}')
    run(repo, 'git', 'tag', f'pep-tools@v{INITIAL}')
    for name in PEPS:
        run(repo, 'git', 'tag', f'pep-{name}@v{PEP_INITIAL}')
    run(repo, 'git', 'push', '-q', '--tags', 'origin', 'HEAD:main')
    run(repo, 'git', 'fetch', '-q', 'origin')
    return repo


def test_several_releases_land_in_one_commit_with_their_tags(repo: Path):
    commit(repo, {'pep/pipelines/alpha/run.sh': 'echo a\n', 'pis/x.py': '', 'pos/x.py': ''})
    before = head(repo)

    released = bump(repo)

    assert released == {'pis@v1.0.0rc2', 'pos@v1.0.0rc2'}
    assert run(repo, 'git', 'rev-parse', 'HEAD^') == before
    assert set(run(repo, 'git', 'tag', '--points-at', 'HEAD').splitlines()) == released
    assert run(repo, 'git', 'ls-remote', 'origin', 'refs/heads/main').split()[0] == head(repo)
    assert {f'refs/tags/{t}' for t in released} <= set(run(repo, 'git', 'ls-remote', '--tags', 'origin').split())
    assert run(repo, 'git', 'status', '--porcelain', '--untracked-files=no') == ''


def test_datamodels_bumps_pts_and_pos_as_before(repo: Path):
    commit(repo, {'datamodels/src/x.py': ''})

    assert bump(repo) == {'datamodels@v1.0.0rc2', 'pts@v1.0.0rc2', 'pos@v1.0.0rc2'}
    assert run(repo, 'git', 'log', '-1', '--format=%B') == (
        'Bump versions\n\ndatamodels to 1.0.0rc2, pts to 1.0.0rc2, pos to 1.0.0rc2'
    )


@pytest.mark.parametrize('package', ['pis', 'pts', 'pos', 'orchestration'])
def test_a_package_change_bumps_only_that_package(repo: Path, package: str):
    commit(repo, {f'{package}/README.md': 'docs count for packages\n'})

    assert bump(repo) == {f'{package}@v1.0.0rc2'}
    assert version_of(repo, package) == '1.0.0rc2'


def test_nothing_changed_releases_nothing(repo: Path):
    before = head(repo)

    assert bump(repo) == set()
    assert head(repo) == before


def test_a_changed_member_is_released_by_its_agent_not_here(repo: Path):
    commit(repo, {'pep/pipelines/alpha/src/pep_alpha/__init__.py': '"""alpha."""\n'})
    assert bump(repo) == set()
    assert version_of(repo, 'pep/pipelines/alpha') == PEP_INITIAL


def test_a_pep_tools_change_takes_the_next_rc(repo: Path):
    commit(repo, {'pep/tools/src/pep_tools/__init__.py': '"""pep-tools."""\n'})
    assert bump(repo) == {'pep-tools@v1.0.0rc2'}
    assert version_of(repo, 'pep/tools') == '1.0.0rc2'


def test_no_package_of_the_unified_pipeline_depends_on_a_pep():
    """Dependencies go from a pep to up only, as pep/AGENTS.md states."""
    sys.path[:0] = [str(REPO / 'scripts')]
    from tag import PACKAGES, package_folder

    for package in PACKAGES:
        pyproject = tomllib.loads((REPO / package_folder(package) / 'pyproject.toml').read_text())
        project = pyproject['project']
        groups = pyproject.get('dependency-groups', {})
        requirements = [
            *project.get('dependencies', []),
            *(r for extra in project.get('optional-dependencies', {}).values() for r in extra),
            *(r for group in groups.values() for r in group if isinstance(r, str)),
        ]
        names = {re.split(r'[\s<>=!~;\[@]', r, maxsplit=1)[0].lower().replace('_', '-') for r in requirements}
        sources = pyproject.get('tool', {}).get('uv', {}).get('sources', {})
        assert not {n for n in names if n.startswith('pep-') and n != 'pep-tools'}, package
        assert not [s for s in sources.values() if 'pep/pipelines' in str(s)], package
