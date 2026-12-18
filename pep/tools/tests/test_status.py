"""Tests for the structure of the members: `pep status [check [--base <rev>] | advance]`."""

import subprocess
from pathlib import Path

import pytest

from pep_tools.cli import main
from pep_tools.errors import InvalidStatusError, MemberNotFoundError
from pep_tools.repository import DAGS
from pep_tools.status import Phase, Status, advance, check


def git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True).stdout


def member(
    repo: Path, phase: str = 'due-diligence', name: str = 'ukb_ppp', makefile: bool | None = None, dag: bool = True
) -> Path:
    """A member with its three files at `phase`, a Makefile from development on unless `makefile` says, and its DAG."""
    folder = repo / 'pep' / 'pipelines' / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'facts.md').write_text('# facts\n')
    (folder / 'decisions.md').write_text('# decisions\n')
    (folder / 'status.toml').write_text(f'member = "{name}"\nphase = "{phase}"\n')
    (folder / 'Makefile').unlink(missing_ok=True)
    if makefile if makefile is not None else phase != 'due-diligence':
        (folder / 'Makefile').write_text('dev:\ntest:\nlint:\n')
    if dag and phase in {'test', 'prod'}:
        (repo / DAGS / name).mkdir(parents=True, exist_ok=True)
        (repo / DAGS / name / 'config.yaml').write_text('env: test\n')
    return folder


def commit(repo: Path, message: str = 'change') -> str:
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '--allow-empty', '-m', message)
    return git(repo, 'rev-parse', 'HEAD').strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """An empty repository with one commit."""
    git(tmp_path, 'init', '-q', '-b', 'main')
    git(tmp_path, 'config', 'user.email', 'pep@opentargets.org')
    git(tmp_path, 'config', 'user.name', 'pep')
    commit(tmp_path, 'start')
    return tmp_path


def test_a_member_with_its_three_files_is_valid(repo: Path) -> None:
    member(repo)
    assert check(repo).problems == ()
    assert check(repo).valid == 1


@pytest.mark.parametrize('name', ['facts.md', 'decisions.md', 'status.toml'])
@pytest.mark.parametrize('phase', [p.value for p in Phase])
def test_each_of_the_three_files_is_required_in_every_phase(repo: Path, name: str, phase: str) -> None:
    (member(repo, phase) / name).unlink()
    assert check(repo).problems == (f'pep/pipelines/ukb_ppp: {name} is missing',)
    assert check(repo).valid == 0


def test_the_content_of_the_files_is_free(repo: Path) -> None:
    folder = member(repo)
    (folder / 'facts.md').write_text('')
    (folder / 'decisions.md').write_text('anything\n')
    assert check(repo).problems == ()


def test_an_unknown_phase_is_reported(repo: Path) -> None:
    (member(repo) / 'status.toml').write_text('member = "ukb_ppp"\nphase = "verifying"\n')
    [problem] = check(repo).problems
    assert problem.startswith('pep/pipelines/ukb_ppp/status.toml: phase verifying is none of due-diligence')


def test_a_status_naming_another_member_is_reported(repo: Path) -> None:
    (member(repo) / 'status.toml').write_text('member = "finngen"\nphase = "due-diligence"\n')
    assert check(repo).problems == (
        'pep/pipelines/ukb_ppp: status.toml names the member finngen, not ukb_ppp, its folder',
    )


@pytest.mark.parametrize('phase', ['development', 'test', 'prod'])
def test_a_built_phase_needs_a_makefile(repo: Path, phase: str) -> None:
    member(repo, phase, makefile=False)
    assert check(repo).problems == (
        f'pep/pipelines/ukb_ppp: phase {phase} needs a Makefile with the targets dev, test and lint',
    )


@pytest.mark.parametrize('phase', ['test', 'prod'])
def test_a_running_phase_needs_the_staging_dag(repo: Path, phase: str) -> None:
    member(repo, phase, dag=False)
    assert check(repo).problems == (
        f'pep/pipelines/ukb_ppp: phase {phase} needs the staging DAG orchestration/src/orchestration/dags/ukb_ppp',
    )


def test_a_member_in_due_diligence_is_valid_with_its_three_files_alone(repo: Path) -> None:
    member(repo, makefile=False)
    assert check(repo).problems == ()


def test_hidden_folders_are_not_members(repo: Path) -> None:
    (repo / 'pep' / 'pipelines' / '.ruff_cache').mkdir(parents=True)
    assert check(repo).problems == ()
    assert check(repo).valid == 0


def test_a_new_member_starts_at_due_diligence(repo: Path) -> None:
    base = commit(repo)
    member(repo, 'development')
    assert check(repo, base).problems == (f'pep/pipelines/ukb_ppp: is new at {base}, so it starts at due-diligence',)
    member(repo, 'due-diligence')
    assert check(repo, base).problems == ()


@pytest.mark.parametrize(
    ('old', 'new', 'allowed'),
    [
        ('due-diligence', 'development', True),
        ('development', 'test', True),
        ('test', 'prod', True),
        ('prod', 'due-diligence', True),
        ('prod', 'development', True),
        ('prod', 'test', True),
        ('test', 'test', True),
        ('due-diligence', 'test', False),
        ('development', 'prod', False),
        ('test', 'development', True),
        ('test', 'due-diligence', False),
    ],
)
def test_a_phase_moves_one_step_forward_or_back_from_test_or_prod(
    repo: Path, old: str, new: str, allowed: bool
) -> None:
    member(repo, old)
    base = commit(repo)
    member(repo, new)
    assert (check(repo, base).problems == ()) is allowed


def test_a_skipped_phase_names_the_allowed_move(repo: Path) -> None:
    member(repo, 'development')
    base = commit(repo)
    member(repo, 'prod')
    assert check(repo, base).problems == (
        f'pep/pipelines/ukb_ppp: moves from development to prod since {base}: a member moves one phase forward per PR, to test',  # noqa: E501
    )


def test_an_unknown_base_is_reported(repo: Path) -> None:
    member(repo)
    assert check(repo, 'nope').problems == ('base revision nope not found',)


def test_advance_writes_the_phase_and_a_history_entry(repo: Path) -> None:
    member(repo)
    path = advance(repo, 'ukb_ppp', Phase.DEVELOPMENT, pr=12)
    status = Status.from_toml(path.read_text())
    assert status.phase == Phase.DEVELOPMENT
    assert [(m.phase, m.pr) for m in status.history] == [(Phase.DEVELOPMENT, 12)]


def test_advance_back_from_prod_keeps_the_history(repo: Path) -> None:
    member(repo, 'prod')
    advance(repo, 'ukb_ppp', Phase.DEVELOPMENT)
    path = advance(repo, 'ukb_ppp', Phase.TEST)
    status = Status.from_toml(path.read_text())
    assert [(m.phase, m.pr) for m in status.history] == [(Phase.DEVELOPMENT, None), (Phase.TEST, None)]


def test_advance_refuses_a_skipped_phase(repo: Path) -> None:
    member(repo)
    with pytest.raises(InvalidStatusError, match='cannot move from due-diligence to test'):
        advance(repo, 'ukb_ppp', Phase.TEST)


def test_advance_of_an_unknown_member_is_an_error(repo: Path) -> None:
    with pytest.raises(MemberNotFoundError, match='member finngen has no status file'):
        advance(repo, 'finngen', Phase.DEVELOPMENT)


def test_the_command_line_checks_advances_and_summarises(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    member(repo)
    assert main(['status', 'check', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == '1 member(s) valid\n'
    assert main(['status', 'advance', 'ukb_ppp', 'development', '--pr', '3', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == 'pep/pipelines/ukb_ppp/status.toml: ukb_ppp moved to development\n'
    assert main(['status', 'check', '--repo', str(repo)]) == 1
    assert 'needs a Makefile' in capsys.readouterr().err
    assert main(['status', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out.splitlines()[1].split() == ['ukb_ppp', 'development']


def test_a_pr_number_below_one_is_refused_and_the_status_kept(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    status = member(repo) / 'status.toml'
    before = status.read_text()
    with pytest.raises(SystemExit):
        main(['status', 'advance', 'ukb_ppp', 'development', '--pr', '0', '--repo', str(repo)])
    assert "'0' is not a positive integer" in capsys.readouterr().err
    assert status.read_text() == before
