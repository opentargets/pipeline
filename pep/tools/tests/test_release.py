"""Tests for the member release tags: `pep release check <tag>…`."""

import datetime as dt
import subprocess
from pathlib import Path

import pytest

from pep_tools.cli import main
from pep_tools.errors import ReleaseError
from pep_tools.release import check_refs, check_tag, cut, latest

TAG = 'pep-ukb-ppp@v2026.12.11'
DAY = dt.date(2026, 12, 11)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True).stdout


def phase(repo: Path, value: str) -> str:
    """Commit the member `ukb_ppp` at `value`, and return the commit."""
    folder = repo / 'pep' / 'pipelines' / 'ukb_ppp'
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('facts.md', 'decisions.md', 'Makefile'):
        (folder / name).write_text('')
    (folder / 'status.toml').write_text(f'member = "ukb_ppp"\nphase = "{value}"\n')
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


def test_a_tag_naming_no_member_at_its_commit_is_refused(repo: Path) -> None:
    git(repo, 'tag', 'pep-finngen@v2026.12.11')
    sha = git(repo, 'rev-parse', 'HEAD').strip()
    assert check_tag(repo, 'pep-finngen@v2026.12.11') == [
        f'pep-finngen@v2026.12.11 names no member at {sha[:7]}: pep/pipelines/finngen/status.toml is missing'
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


def develop_again(repo: Path) -> str:
    """Move the member through test and back to development on the remote's main; return that merge."""
    phase(repo, 'test')
    sha = phase(repo, 'development')
    git(repo, 'push', '-q', 'origin', 'HEAD:main')
    return sha


def test_cut_tags_the_development_merge_with_the_next_release_and_pushes_it(repo: Path) -> None:
    merge = git(repo, 'rev-parse', 'HEAD').strip()
    git(repo, 'commit', '-q', '--allow-empty', '-m', 'another PR lands on main')
    git(repo, 'push', '-q', 'origin', 'HEAD:main')
    assert cut(repo, 'ukb_ppp', today=DAY) == TAG
    assert git(repo, 'rev-parse', f'{TAG}^{{commit}}').strip() == merge
    second = develop_again(repo)
    assert cut(repo, 'ukb_ppp', today=DAY) == f'{TAG}.1'
    assert git(repo, 'rev-parse', f'{TAG}.1^{{commit}}').strip() == second
    assert {f'refs/tags/{TAG}', f'refs/tags/{TAG}.1'} <= set(git(repo, 'ls-remote', '--tags', 'origin').split())


def merge_code(repo: Path, text: str) -> str:
    """Merge a PR that changes only the member's code, which stays at development; return the merge."""
    (repo / 'pep' / 'pipelines' / 'ukb_ppp' / 'code.py').write_text(text)
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', f'ukb_ppp code {text}')
    git(repo, 'push', '-q', 'origin', 'HEAD:main')
    return git(repo, 'rev-parse', 'HEAD').strip()


def test_a_fix_merged_after_the_development_merge_is_released(repo: Path) -> None:
    assert cut(repo, 'ukb_ppp', today=DAY) == TAG
    fix = merge_code(repo, 'v2')
    git(repo, 'commit', '-q', '--allow-empty', '-m', 'another PR lands on main')
    git(repo, 'push', '-q', 'origin', 'HEAD:main')
    assert cut(repo, 'ukb_ppp', today=DAY) == f'{TAG}.1'
    assert git(repo, 'rev-parse', f'{TAG}.1^{{commit}}').strip() == fix
    assert git(repo, 'show', f'{TAG}.1:pep/pipelines/ukb_ppp/code.py') == 'v2'


def test_a_development_merge_is_released_once(repo: Path) -> None:
    cut(repo, 'ukb_ppp', today=DAY)
    with pytest.raises(ReleaseError, match=f'released already at \\w+, its development merge, as {TAG}'):
        cut(repo, 'ukb_ppp', today=DAY)


def test_a_release_forgotten_before_the_move_to_test_is_still_cut_at_the_development_merge(repo: Path) -> None:
    merge = git(repo, 'rev-parse', 'HEAD').strip()
    phase(repo, 'test')
    git(repo, 'push', '-q', 'origin', 'HEAD:main')
    assert cut(repo, 'ukb_ppp', today=DAY) == TAG
    assert git(repo, 'rev-parse', f'{TAG}^{{commit}}').strip() == merge


def test_a_member_never_at_development_has_nothing_to_cut(tmp_path: Path) -> None:
    origin, repo = tmp_path / 'origin.git', tmp_path / 'repo'
    git(tmp_path, 'init', '-q', '--bare', '-b', 'main', str(origin))
    git(tmp_path, 'clone', '-q', str(origin), str(repo))
    git(repo, 'config', 'user.email', 'pep@opentargets.org')
    git(repo, 'config', 'user.name', 'pep')
    phase(repo, 'due-diligence')
    git(repo, 'push', '-q', 'origin', 'HEAD:main')
    with pytest.raises(ReleaseError, match='ukb_ppp has no development merge on origin/main'):
        cut(repo, 'ukb_ppp', today=DAY)


def test_cut_on_the_command_line(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(['release', 'cut', 'ukb_ppp', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out.startswith('pushed pep-ukb-ppp@v')


def test_a_failed_push_keeps_no_tag_here(repo: Path) -> None:
    git(repo, 'remote', 'set-url', '--push', 'origin', str(repo.parent / 'nowhere.git'))
    with pytest.raises(ReleaseError, match='is not pushed to origin, and not kept here'):
        cut(repo, 'ukb_ppp', today=DAY)
    assert git(repo, 'tag', '--list', 'pep-ukb-ppp@v*') == ''


def test_a_stale_local_tag_gives_way_to_the_remote_one(repo: Path) -> None:
    assert cut(repo, 'ukb_ppp', today=DAY) == TAG
    develop_again(repo)
    git(repo, 'tag', '-f', TAG, 'HEAD~1')
    assert cut(repo, 'ukb_ppp', today=DAY) == f'{TAG}.1'


def test_latest_is_the_highest_valid_release_on_the_remote(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cut(repo, 'ukb_ppp', today=dt.date(2026, 12, 9))
    develop_again(repo)
    cut(repo, 'ukb_ppp', today=DAY)
    git(repo, 'checkout', '-q', '-b', 'unmerged')
    phase(repo, 'development')
    git(repo, 'tag', 'pep-ukb-ppp@v2026.12.30')
    git(repo, 'push', '-q', 'origin', 'refs/tags/pep-ukb-ppp@v2026.12.30')
    git(repo, 'tag', 'pep-ukb-ppp@v2026.12.31')
    assert latest(repo, 'ukb_ppp') == TAG
    assert main(['release', 'latest', 'ukb_ppp', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == f'{TAG}\n'


def test_latest_of_a_member_without_a_release_is_an_error(repo: Path) -> None:
    with pytest.raises(ReleaseError, match='ukb_ppp has no valid release on origin'):
        latest(repo, 'ukb_ppp')


def test_each_member_at_test_or_prod_runs_its_latest_release(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cut(repo, 'ukb_ppp', today=DAY)
    phase(repo, 'test')
    dag = repo / 'orchestration' / 'src' / 'orchestration' / 'dags' / 'ukb_ppp'
    dag.mkdir(parents=True)
    config = (
        "environments:\n  prod:\n    scratchpad:\n      pep_ref: ''\n  test:\n    scratchpad:\n      pep_ref: {ref}\n"
    )
    (dag / 'config.yaml').write_text(config.format(ref=TAG))
    assert check_refs(repo).problems == ()
    (dag / 'config.yaml').write_text(config.format(ref="'0123456789abcdef0123456789abcdef01234567'"))
    assert main(['release', 'check-refs', '--repo', str(repo)]) == 1
    assert f'test pep_ref is 0123456789abcdef0123456789abcdef01234567, not the latest release {TAG}' in (
        capsys.readouterr().err
    )
