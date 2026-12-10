"""scripts/pr.py on a throwaway repository with a small pps workspace and a local origin.

Run from the repository root (pytest and packaging, as the scripts use):

    uv run --no-project --with pytest==9.0.3 --with packaging==26.2 pytest scripts/tests -rxs
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PACKAGES = ('orchestration', 'pis', 'pts', 'pos', 'datamodels')
INITIAL = '1.0.0rc1'
MEMBER_INITIAL = '2026.1.1'
PEPS = ('alpha', 'beta')
"""Peps of the throwaway repository, each its own uv project in pep/pipelines/."""
TODAY = '2030-06-05'
"""The UTC date pr.py releases on, through `PR_RELEASE_DATE`."""
DATE = '2030.6.5'
DOCKERFILE = 'FROM python:3.11-slim\nRUN echo core\n\nFROM python:3.11-slim AS other\nRUN echo other\n'
ENV = {
    **os.environ,
    'UV_OFFLINE': '1',
    'UV_NO_PROGRESS': '1',
    'GIT_CONFIG_GLOBAL': os.devnull,
    'PR_RELEASE_DATE': TODAY,
}


def run(cwd: Path, *cmd: str) -> str:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=ENV)
    assert result.returncode == 0, f'{cmd} failed:\n{result.stdout}\n{result.stderr}'
    return result.stdout.strip()


def write(root: Path, files: dict[str, str]) -> None:
    for path, content in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(content)


def add_wheel(root: Path, name: str, version: str) -> None:
    """A minimal wheel in the local `wheels/` index."""
    dist = f'{name}-{version}.dist-info'
    files = {
        f'{dist}/METADATA': f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n',
        f'{dist}/WHEEL': 'Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
    }
    files[f'{dist}/RECORD'] = ''.join(f'{p},,\n' for p in files) + f'{dist}/RECORD,,\n'
    (root / 'wheels').mkdir(exist_ok=True)
    with zipfile.ZipFile(root / 'wheels' / f'{name}-{version}-py3-none-any.whl', 'w') as wheel:
        for path, content in files.items():
            wheel.writestr(path, content)


def pyproject(
    name: str, version: str, dependencies: list[str], workspace: list[str] | None = None, extra: str = ''
) -> str:
    sources = ''.join(f'{d} = {{ workspace = true }}\n' for d in workspace or [])
    build = '[build-system]\nrequires = ["uv_build>=0.13.13,<0.14.0"]\nbuild-backend = "uv_build"\n'
    return (
        f'[project]\nname = "{name}"\nversion = "{version}"\nrequires-python = ">=3.11"\n'
        f'dependencies = {dependencies!r}\n'.replace("'", '"')
        + (f'[tool.uv.sources]\n{sources}' if sources else '')
        + extra
        + (build if workspace or extra else '')
    )


def member(name: str, dependencies: list[str], version: str = MEMBER_INITIAL) -> dict[str, str]:
    workspace = [d for d in dependencies if d.startswith('pps')]
    return {f'pps/sources/{name}/pyproject.toml': pyproject(f'pps-{name}', version, dependencies, workspace)}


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


def locked_version(repo: Path, package: str) -> str:
    lock = tomllib.loads((repo / 'pps' / 'uv.lock').read_text())
    return next(p['version'] for p in lock['package'] if p['name'] == package)


@pytest.fixture(scope='session')
def uv() -> str:
    found = shutil.which('uv')
    assert found, 'uv not found on PATH'
    return found


@pytest.fixture
def repo(tmp_path: Path, uv: str) -> Path:
    """Released packages, a workspace, pep-tools and two peps.

    The workspace has core (`libc`), `base` (`liba`), `leaf` on `base` and `other` (`libb`); every
    member depends on core, and `other` has a Dockerfile stage. The peps `alpha` and `beta` each
    have their own lock.
    """
    origin, repo = tmp_path / 'origin.git', tmp_path / 'repo'
    run(tmp_path, 'git', 'init', '-q', '--bare', '-b', 'main', str(origin))
    run(tmp_path, 'git', 'clone', '-q', str(origin), str(repo))
    run(repo, 'git', 'config', 'user.name', 'test')
    run(repo, 'git', 'config', 'user.email', 'test@example.com')

    for name in ('liba', 'libb', 'libc'):
        add_wheel(repo, name, '1.0')
    shutil.copytree(REPO / 'scripts', repo / 'scripts', ignore=shutil.ignore_patterns('tests', '__pycache__'))
    workspace_config = (
        '[tool.uv.workspace]\nmembers = ["sources/*"]\n[tool.uv]\nno-index = true\nfind-links = ["../wheels"]\n'
    )
    write(
        repo,
        {
            '.gitignore': '.venv/\n__pycache__/\n',
            **{f'{p}/pyproject.toml': pyproject(p, INITIAL, []) for p in PACKAGES},
            'pps/pyproject.toml': pyproject('PPS', INITIAL, ['libc'], extra=workspace_config),
            'pps/src/pps/__init__.py': '',
            'pps/src/pps/workspace.py': (REPO / 'pps' / 'src' / 'pps' / 'workspace.py').read_text(),
            'pps/Dockerfile': DOCKERFILE,
            **member('base', ['pps', 'liba']),
            **member('leaf', ['pps', 'pps-base']),
            **member('other', ['pps', 'libb']),
            'pep/tools/pyproject.toml': pyproject('pep-tools', INITIAL, []),
            **{f'pep/pipelines/{name}/pyproject.toml': pyproject(f'pep-{name}', MEMBER_INITIAL, []) for name in PEPS},
        },
    )
    for package in (*PACKAGES, 'pps', 'pep/tools', *(f'pep/pipelines/{name}' for name in PEPS)):
        run(repo / package, uv, 'lock', '-q')
    run(repo, 'git', 'add', '-A')
    run(repo, 'git', 'commit', '-qm', 'initial')
    for package in (*PACKAGES, 'pps'):
        run(repo, 'git', 'tag', f'{package}@v{INITIAL}')
    for name in ('base', 'leaf', 'other'):
        run(repo, 'git', 'tag', f'pps-{name}@v{MEMBER_INITIAL}')
    run(repo, 'git', 'tag', f'pep-tools@v{INITIAL}')
    for name in PEPS:
        run(repo, 'git', 'tag', f'pep-{name}@v{MEMBER_INITIAL}')
    run(repo, 'git', 'push', '-q', '--tags', 'origin', 'HEAD:main')
    run(repo, 'git', 'fetch', '-q', 'origin')
    return repo


def test_a_member_change_releases_the_member_and_its_dependants(repo: Path):
    commit(repo, {'pps/sources/base/src/pps_base/steps.py': 'x = 1\n'})

    assert bump(repo) == {f'pps-base@v{DATE}', f'pps-leaf@v{DATE}'}


def test_a_settings_schema_change_releases_the_member_and_its_dependants(repo: Path):
    commit(repo, {'pps/sources/base/steps.schema.json': '{}\n'})

    assert bump(repo) == {f'pps-base@v{DATE}', f'pps-leaf@v{DATE}'}


def test_a_dependant_change_releases_only_the_dependant(repo: Path):
    commit(repo, {'pps/sources/leaf/src/pps_leaf/steps.py': 'x = 1\n'})

    assert bump(repo) == {f'pps-leaf@v{DATE}'}


@pytest.mark.parametrize(
    'path',
    [
        'pps/sources/base/README.md',
        'pps/docs/sources/base/status.yaml',
        'pps/.agents/skills/x/SKILL.md',
        'pps/.agents/notes.txt',
        'pps/README.md',
        'pps/docs/decisions/0001-x.yaml',
    ],
)
def test_docs_skills_and_markdown_release_nothing(repo: Path, path: str):
    commit(repo, {path: 'docs\n'})
    before = head(repo)

    assert bump(repo) == set()
    assert head(repo) == before


def test_a_docs_folder_inside_a_source_tree_releases_the_member(repo: Path):
    commit(repo, {'pps/sources/base/src/pps_base/docs/render.py': 'x = 1\n'})

    assert bump(repo) == {f'pps-base@v{DATE}', f'pps-leaf@v{DATE}'}


def test_an_unreadable_lockfile_at_the_last_tag_fails_the_bump(repo: Path):
    lock = (repo / 'pps' / 'uv.lock').read_text()
    commit(repo, {'pps/uv.lock': 'not a lockfile\n'})
    run(repo, 'git', 'tag', 'pps-other@v2026.1.2')
    run(repo, 'git', 'push', '-q', '--tags', 'origin', 'HEAD:main')
    commit(repo, {'pps/uv.lock': lock})
    before = head(repo)

    result = subprocess.run([sys.executable, 'scripts/pr.py'], cwd=repo, capture_output=True, text=True, env=ENV)

    assert result.returncode != 0
    assert 'pps-other' in result.stderr
    assert 'pps-other@v2026.1.2' in result.stderr
    assert head(repo) == before


def test_a_lockfile_change_releases_only_the_members_whose_export_changed(repo: Path):
    add_wheel(repo, 'libb', '1.1')
    run(repo / 'pps', 'uv', 'lock', '-q', '--upgrade-package', 'libb')
    commit(repo, {})

    assert bump(repo) == {f'pps-other@v{DATE}'}


def test_a_change_to_a_member_dockerfile_stage_releases_the_member(repo: Path):
    commit(repo, {'pps/Dockerfile': DOCKERFILE.replace('echo other', 'echo other changed')})

    assert bump(repo) == {f'pps-other@v{DATE}'}


def test_a_change_to_core_outside_member_stages_bumps_core_and_its_dependants(repo: Path):
    commit(repo, {'pps/Dockerfile': DOCKERFILE.replace('echo core', 'echo core changed')})

    assert bump(repo) == {'pps@v1.0.0rc2', *(f'pps-{m}@v{DATE}' for m in ('base', 'leaf', 'other'))}


def test_a_core_change_bumps_the_core_rc(repo: Path):
    commit(repo, {'pps/src/pps/core.py': 'x = 1\n'})

    assert 'pps@v1.0.0rc2' in bump(repo)
    assert version_of(repo, 'pps') == '1.0.0rc2'


@pytest.mark.parametrize('path', ['pps/tests/test_core.py', 'pps/tests/data_samples/sample.json'])
def test_a_core_test_change_releases_nothing(repo: Path, path: str):
    commit(repo, {path: 'x = 1\n'})
    before = head(repo)

    assert bump(repo) == set()
    assert head(repo) == before


def test_a_core_change_with_a_test_change_still_releases_core_and_every_member(repo: Path):
    commit(repo, {'pps/src/pps/core.py': 'x = 1\n', 'pps/tests/test_core.py': 'x = 1\n'})

    assert bump(repo) == {'pps@v1.0.0rc2', *(f'pps-{m}@v{DATE}' for m in ('base', 'leaf', 'other'))}


@pytest.mark.parametrize(
    'files',
    [
        {'pps/sources/other/src/pps_other/steps.py': 'x = 1\n'},
        {'pps/Dockerfile': DOCKERFILE.replace('echo other', 'echo other changed')},
    ],
)
def test_core_is_not_bumped_for_member_changes(repo: Path, files: dict[str, str]):
    commit(repo, files)

    assert not {t for t in bump(repo) if t.startswith('pps@')}


def test_several_members_are_released_in_one_commit(repo: Path):
    commit(repo, {'pps/sources/base/x.py': '', 'pps/sources/other/x.py': ''})
    before = head(repo)

    released = bump(repo)

    assert released == {f'pps-{m}@v{DATE}' for m in ('base', 'leaf', 'other')}
    assert run(repo, 'git', 'rev-parse', 'HEAD^') == before
    assert set(run(repo, 'git', 'tag', '--points-at', 'HEAD').splitlines()) == released
    assert run(repo, 'git', 'ls-remote', 'origin', 'refs/heads/main').split()[0] == head(repo)
    assert {f'refs/tags/{t}' for t in released} <= set(run(repo, 'git', 'ls-remote', '--tags', 'origin').split())


def test_a_release_writes_the_version_and_the_lockfile_entry_together(repo: Path):
    commit(repo, {'pps/sources/other/x.py': ''})

    bump(repo)

    assert version_of(repo, 'pps/sources/other') == DATE
    assert locked_version(repo, 'pps-other') == DATE
    assert run(repo, 'git', 'status', '--porcelain', '--untracked-files=no') == ''


def test_same_day_releases_get_a_suffix(repo: Path):
    released = []
    for n in range(3):
        commit(repo, {'pps/sources/other/x.py': f'x = {n}\n'})
        released.append(bump(repo))

    assert released == [{f'pps-other@v{DATE}'}, {f'pps-other@v{DATE}.1'}, {f'pps-other@v{DATE}.2'}]


def test_a_new_member_is_released_on_its_first_push(repo: Path):
    write(repo, member('fresh', ['pps'], version='0.0.0.dev1'))
    run(repo / 'pps', 'uv', 'lock', '-q')
    commit(repo, {})

    assert bump(repo) == {f'pps-fresh@v{DATE}'}
    assert version_of(repo, 'pps/sources/fresh') == DATE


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


def pep_lock_version(repo: Path, name: str) -> str:
    lock = tomllib.loads((repo / 'pep' / 'pipelines' / name / 'uv.lock').read_text())
    return next(p['version'] for p in lock['package'] if p['name'] == f'pep-{name}')


def test_a_pep_change_releases_that_pep_with_a_date_version(repo: Path):
    commit(repo, {'pep/pipelines/alpha/src/pep_alpha/__init__.py': '"""alpha."""\n'})
    assert bump(repo) == {f'pep-alpha@v{DATE}'}
    assert version_of(repo, 'pep/pipelines/alpha') == DATE
    assert pep_lock_version(repo, 'alpha') == DATE
    assert version_of(repo, 'pep/pipelines/beta') == MEMBER_INITIAL


def test_a_second_pep_release_the_same_day_takes_a_suffix(repo: Path):
    commit(repo, {'pep/pipelines/alpha/run.sh': 'echo 1\n'})
    bump(repo)
    commit(repo, {'pep/pipelines/alpha/run.sh': 'echo 2\n'})
    assert bump(repo) == {f'pep-alpha@v{DATE}.1'}


def test_markdown_in_a_pep_releases_nothing(repo: Path):
    commit(repo, {'pep/pipelines/alpha/README.md': '# alpha\n'})
    assert bump(repo) == set()


def test_a_new_pep_is_released(repo: Path, uv: str):
    write(repo, {'pep/pipelines/gamma/pyproject.toml': pyproject('pep-gamma', '0.0.0', [])})
    run(repo / 'pep' / 'pipelines' / 'gamma', uv, 'lock', '-q')
    commit(repo, {})
    assert bump(repo) == {f'pep-gamma@v{DATE}'}


def test_a_pep_tools_change_takes_the_next_rc(repo: Path):
    commit(repo, {'pep/tools/src/pep_tools/__init__.py': '"""pep-tools."""\n'})
    assert bump(repo) == {'pep-tools@v1.0.0rc2'}
    assert version_of(repo, 'pep/tools') == '1.0.0rc2'


def test_a_pep_named_apart_from_its_folder_fails_the_bump(repo: Path):
    commit(repo, {'pep/pipelines/alpha/pyproject.toml': pyproject('pep_alpha', MEMBER_INITIAL, [])})
    result = subprocess.run([sys.executable, 'scripts/pr.py'], cwd=repo, capture_output=True, text=True, env=ENV)
    assert result.returncode == 1
    assert 'names the pep pep_alpha, not pep-alpha, the name of its folder' in result.stderr


def test_markdown_beside_code_in_a_pep_releases_it(repo: Path):
    commit(repo, {'pep/pipelines/beta/README.md': '# beta\n', 'pep/pipelines/beta/run.sh': 'echo beta\n'})
    assert bump(repo) == {f'pep-beta@v{DATE}'}
