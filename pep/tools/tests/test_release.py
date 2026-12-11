"""Tests for the member release tags: `pep release check <tag>…`."""

import subprocess
from pathlib import Path

import pytest

from pep_tools.cli import main
from pep_tools.release import check_tag

TAG = 'pep-ukb-ppp@v2026.12.11'


def git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True).stdout


def phase(repo: Path, value: str) -> str:
    """Commit the member `ukb_ppp` at `value`, and return the commit."""
    folder = repo / 'pep' / 'pipelines' / 'ukb_ppp'
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('facts.md', 'decisions.md', 'Makefile'):
        (folder / name).write_text('')
    (folder / 'status.toml').write_text(f'pep = "ukb_ppp"\nphase = "{value}"\n')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '--allow-empty', '-m', f'ukb_ppp to {value}')
    return git(repo, 'rev-parse', 'HEAD').strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A clone of a bare origin whose main holds the member `ukb_ppp` at development."""
    origin, repo = tmp_path / 'origin.git', tmp_path / 'repo'
    git(tmp_path, 'init', '-q', '--bare', '-b', 'main', str(origin))
    git(tmp_path, 'clone', '-q', str(origin), str(repo))
    git(repo, 'config', 'user.email', 'pep@opentargets.org')
    git(repo, 'config', 'user.name', 'pep')
    phase(repo, 'due-diligence')
    phase(repo, 'development')
    git(repo, 'push', '-q', 'origin', 'HEAD:main')
    git(repo, 'fetch', '-q', 'origin')
    return repo


def test_a_tag_on_main_after_a_development_merge_is_valid(repo: Path) -> None:
    git(repo, 'tag', TAG)
    assert check_tag(repo, TAG) == []
    git(repo, 'tag', f'{TAG}.1')
    assert check_tag(repo, f'{TAG}.1') == []


@pytest.mark.parametrize('tag', ['pep-ukb-ppp@v2026.12.09', 'pep-ukb-ppp@v1.0.0rc1', 'pep-ukb-ppp-2026.12.11'])
def test_a_tag_of_another_form_is_refused(repo: Path, tag: str) -> None:
    assert check_tag(repo, tag) == [f'{tag} is not pep-<kebab>@v<YYYY.M.D>[.N], e.g. pep-ukb-ppp@v2026.12.9']


def test_a_tag_naming_no_member_is_refused(repo: Path) -> None:
    assert check_tag(repo, 'pep-finngen@v2026.12.11') == [
        'pep-finngen@v2026.12.11 names no member: no folder under pep/pipelines/ is pep-finngen'
    ]


def test_a_tag_off_main_is_refused(repo: Path) -> None:
    git(repo, 'checkout', '-q', '-b', 'feature')
    sha = phase(repo, 'development')
    git(repo, 'tag', TAG)
    assert check_tag(repo, TAG) == [
        f'{TAG} tags {sha[:7]}, which is not on origin/main: tag main after the development PR merges'
    ]


@pytest.mark.parametrize('value', ['due-diligence', 'test', 'prod'])
def test_a_tag_where_the_member_is_not_at_development_is_refused(repo: Path, value: str) -> None:
    sha = phase(repo, value)
    git(repo, 'push', '-q', 'origin', 'HEAD:main')
    git(repo, 'fetch', '-q', 'origin')
    git(repo, 'tag', TAG)
    assert check_tag(repo, TAG) == [
        f'{TAG} tags {sha[:7]}, where ukb_ppp is at {value}: a release follows a development merge'
    ]


def test_a_missing_tag_is_refused(repo: Path) -> None:
    assert check_tag(repo, TAG) == [f'{TAG} is not a tag of the repository']


def test_the_command_line_checks_each_tag(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    git(repo, 'tag', TAG)
    assert main(['release', 'check', TAG, '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == '1 release tag(s) valid\n'
    assert main(['release', 'check', TAG, 'pep-ukb-ppp@v2026.12.12', '--repo', str(repo)]) == 1
    assert 'pep-ukb-ppp@v2026.12.12 is not a tag of the repository' in capsys.readouterr().err
