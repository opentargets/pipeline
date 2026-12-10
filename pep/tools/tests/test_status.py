"""Tests for the pep status files: `pep status [check [--base <rev>]]`."""

import subprocess
from pathlib import Path

import pytest

from pep_tools.cli import main
from pep_tools.errors import RepositoryError
from pep_tools.status import DAGS, check, load, summary

TAG = 'pep-ukb-ppp@v2026.12.10'
THROUGH_TESTED = ('approved', 'tested')
THROUGH_INTEGRATED = (*THROUGH_TESTED, 'production', 'integrated')
NEW_OR_INVALID = 'is new or invalid at {base}, so it starts at verifying, or at approved by its own PR'


def toml(pep: str = 'ukb_ppp', phases: tuple[str, ...] = (), pin: str | None = None) -> str:
    """A status file at the last of `phases`, reached through each of them, as the scaffold and PRs write it."""
    lines = [f'pep = "{pep}"', f'phase = "{phases[-1] if phases else "verifying"}"']
    if pin is not None:
        lines.append(f'pin = "{pin}"')
    for i, phase in enumerate(phases):
        lines += ['', '[[history]]', f'phase = "{phase}"', f'pr = {100 + i}', f'merged = 2026-12-{10 + i:02d}']
    return '\n'.join(lines) + '\n'


def problems(repo: Path, base: str | None = None) -> list[str]:
    return list(check(repo, base).problems)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with one commit and the DAG folder of `ukb_ppp`."""
    git(tmp_path, 'init', '-q', '-b', 'main')
    git(tmp_path, 'config', 'user.email', 'pep@opentargets.org')
    git(tmp_path, 'config', 'user.name', 'pep')
    (tmp_path / DAGS / 'ukb_ppp').mkdir(parents=True)
    (tmp_path / DAGS / 'ukb_ppp' / '__init__.py').write_text('')
    commit(tmp_path, 'scaffold')
    return tmp_path


def write(repo: Path, text: str, pep: str = 'ukb_ppp') -> None:
    path = repo / 'pep' / 'docs' / pep / 'status.toml'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def commit(repo: Path, message: str) -> str:
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '--allow-empty', '-m', message)
    return git(repo, 'rev-parse', 'HEAD').strip()


def test_a_new_pep_in_verifying_is_valid(repo: Path) -> None:
    write(repo, toml())
    assert problems(repo) == []


def test_a_history_that_skips_a_phase_is_rejected(repo: Path) -> None:
    write(repo, toml(phases=('approved', 'production')))
    assert problems(repo) == ['pep/docs/ukb_ppp/status.toml: history moves from approved to production']


def test_a_history_that_moves_back_is_rejected(repo: Path) -> None:
    write(repo, toml(phases=('approved', 'tested', 'approved')))
    assert problems(repo) == ['pep/docs/ukb_ppp/status.toml: history moves from tested to approved']


def test_a_rerun_cycle_from_integrated_to_tested_is_accepted(repo: Path) -> None:
    git(repo, 'tag', TAG)
    write(repo, toml(phases=(*THROUGH_INTEGRATED, 'tested', 'production', 'integrated'), pin=TAG))
    assert problems(repo) == []


def test_a_phase_other_than_the_one_the_history_reaches_is_rejected(repo: Path) -> None:
    write(repo, toml(phases=THROUGH_TESTED).replace('phase = "tested"\n', 'phase = "approved"\n', 1))
    assert problems(repo) == [
        'pep/docs/ukb_ppp/status.toml: phase approved differs from tested, which the history reaches'
    ]


def test_production_needs_a_pin(repo: Path) -> None:
    write(repo, toml(phases=(*THROUGH_TESTED, 'production')))
    assert problems(repo) == ['pep/docs/ukb_ppp/status.toml: phase production needs a pin, the release tag prod runs']


def test_a_pin_must_be_a_release_tag_of_the_pep(repo: Path) -> None:
    git(repo, 'tag', 'pep-other@v2026.12.10')
    write(repo, toml(phases=(*THROUGH_TESTED, 'production'), pin='pep-other@v2026.12.10'))
    assert problems(repo) == [
        'pep/docs/ukb_ppp/status.toml: pin pep-other@v2026.12.10 is not a release tag pep-ukb-ppp@v<date>'
    ]


def test_a_pin_must_exist_as_a_tag(repo: Path) -> None:
    write(repo, toml(phases=(*THROUGH_TESTED, 'production'), pin=TAG))
    assert problems(repo) == [f'pep/docs/ukb_ppp/status.toml: pin {TAG} is not a tag of the repository']


def test_the_folder_must_match_the_pep_name(repo: Path) -> None:
    write(repo, toml(pep='ukb_ppp'), pep='finngen')
    assert 'pep/docs/finngen/status.toml: pep ukb_ppp does not match the folder finngen' in problems(repo)


def test_a_pep_needs_its_dag_folder(repo: Path) -> None:
    write(repo, toml(pep='finngen'), pep='finngen')
    assert problems(repo) == [f'pep/docs/finngen/status.toml: pep finngen has no DAG folder {DAGS}/finngen']


def test_an_unreadable_file_names_the_toml_error(repo: Path) -> None:
    write(repo, 'pep = "ukb_ppp"\nphase = \n')
    [problem] = problems(repo)
    assert problem.startswith('pep/docs/ukb_ppp/status.toml: not valid TOML:')


def test_an_unknown_key_or_phase_is_rejected(repo: Path) -> None:
    write(repo, toml().replace('phase = "verifying"', 'phase = "developing"\nkind = "one-time"'))
    assert problems(repo) == [
        'pep/docs/ukb_ppp/status.toml: unknown key kind',
    ]
    write(repo, toml().replace('"verifying"', '"developing"'))
    assert problems(repo) == [
        'pep/docs/ukb_ppp/status.toml: phase developing is none of verifying, approved, tested, production, integrated'
    ]


def test_against_its_base_a_file_moves_one_phase_per_pr(repo: Path) -> None:
    write(repo, toml(phases=('approved',)))
    base = commit(repo, 'verify')
    write(repo, toml(phases=THROUGH_TESTED))
    assert problems(repo, base) == []
    git(repo, 'tag', TAG)
    write(repo, toml(phases=(*THROUGH_TESTED, 'production'), pin=TAG))
    assert problems(repo, base) == [
        f'pep/docs/ukb_ppp/status.toml: phase moves from approved to production since {base}, more than one step'
    ]


def test_against_its_base_the_history_only_grows(repo: Path) -> None:
    write(repo, toml(phases=THROUGH_TESTED))
    base = commit(repo, 'develop')
    write(repo, toml(phases=THROUGH_TESTED).replace('pr = 101', 'pr = 999'))
    assert problems(repo, base) == [
        f'pep/docs/ukb_ppp/status.toml: rewrites history entries merged at {base}: the history only grows'
    ]


def test_a_new_file_starts_at_verifying_or_at_approved_by_its_own_pr(repo: Path) -> None:
    base = git(repo, 'rev-parse', 'HEAD').strip()
    write(repo, toml(phases=('approved',)))
    assert problems(repo, base) == []
    write(repo, toml(phases=THROUGH_TESTED))
    assert problems(repo, base) == ['pep/docs/ukb_ppp/status.toml: ' + NEW_OR_INVALID.format(base=base)]


def test_a_status_file_is_never_removed(repo: Path) -> None:
    write(repo, toml())
    base = commit(repo, 'scaffold pep')
    (repo / 'pep' / 'docs' / 'ukb_ppp' / 'status.toml').unlink()
    assert problems(repo, base) == [
        f'pep/docs/ukb_ppp/status.toml: exists at {base} but is gone: a status file is never removed'
    ]


def test_an_unknown_base_is_reported(repo: Path) -> None:
    assert problems(repo, 'no-such-ref') == ['base revision no-such-ref not found']


def test_the_summary_lists_each_pep_with_its_phase_and_pin(repo: Path) -> None:
    git(repo, 'tag', TAG)
    write(repo, toml(phases=THROUGH_INTEGRATED, pin=TAG))
    assert summary(load(repo)[0]).splitlines() == [
        'pep      phase       pin',
        f'ukb_ppp  integrated  {TAG}',
    ]


def test_the_command_line_exits_non_zero_on_a_problem(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(repo, toml(phases=('approved', 'production')))
    assert main(['status', '--repo', str(repo), 'check']) == 1
    assert 'history moves from approved to production' in capsys.readouterr().err
    write(repo, toml())
    assert main(['status', '--repo', str(repo), 'check']) == 0
    assert capsys.readouterr().out == '1 status file(s) valid\n'


def test_a_file_invalid_at_its_base_is_checked_as_a_new_file(repo: Path) -> None:
    write(repo, toml().replace('"verifying"', '"bogus"'))
    base = commit(repo, 'broken status')
    git(repo, 'tag', TAG)
    write(repo, toml(phases=THROUGH_INTEGRATED, pin=TAG))
    assert problems(repo, base) == ['pep/docs/ukb_ppp/status.toml: ' + NEW_OR_INVALID.format(base=base)]


def test_the_pin_changes_only_with_a_new_production_entry(repo: Path) -> None:
    newer = 'pep-ukb-ppp@v2026.12.11'
    git(repo, 'tag', TAG)
    git(repo, 'tag', newer)
    write(repo, toml(phases=THROUGH_INTEGRATED, pin=TAG))
    base = commit(repo, 'integrated')
    write(repo, toml(phases=THROUGH_INTEGRATED, pin=newer))
    assert problems(repo, base) == [
        f'pep/docs/ukb_ppp/status.toml: pin changes from {TAG} to {newer} without a new production entry'
    ]
    write(repo, toml(phases=(*THROUGH_INTEGRATED, 'tested'), pin=TAG))
    rerun = commit(repo, 'rerun tested')
    write(repo, toml(phases=(*THROUGH_INTEGRATED, 'tested', 'production'), pin=newer))
    assert problems(repo, rerun) == []


def test_a_pin_before_the_first_production_entry_is_rejected(repo: Path) -> None:
    git(repo, 'tag', TAG)
    write(repo, toml(phases=THROUGH_TESTED, pin=TAG))
    assert problems(repo) == [
        'pep/docs/ukb_ppp/status.toml: a pin comes with the first production entry of the history'
    ]


def test_a_pin_of_a_later_release_the_same_day_is_accepted(repo: Path) -> None:
    git(repo, 'tag', f'{TAG}.1')
    write(repo, toml(phases=(*THROUGH_TESTED, 'production'), pin=f'{TAG}.1'))
    assert problems(repo) == []


def test_a_pep_name_that_is_not_snake_case_is_rejected(repo: Path) -> None:
    write(repo, toml(pep='../ukb-ppp'))
    [problem] = problems(repo)
    assert problem.startswith("pep/docs/ukb_ppp/status.toml: pep '../ukb-ppp' is not a snake_case name")


def test_approvals_merged_out_of_order_are_rejected(repo: Path) -> None:
    write(repo, toml(phases=THROUGH_TESTED).replace('2026-12-11', '2026-12-01'))
    assert problems(repo) == ['pep/docs/ukb_ppp/status.toml: the approval of tested is merged before that of approved']


def test_a_merge_time_or_a_boolean_pr_is_rejected(repo: Path) -> None:
    write(repo, toml(phases=('approved',)).replace('merged = 2026-12-10', 'merged = 2026-12-10T10:00:00'))
    [problem] = problems(repo)
    assert 'history merged must be a date' in problem
    write(repo, toml(phases=('approved',)).replace('pr = 100', 'pr = true'))
    [problem] = problems(repo)
    assert 'history pr must be a positive integer, not True' in problem


def test_a_failed_listing_at_the_base_is_an_error(repo: Path) -> None:
    write(repo, toml())
    base = commit(repo, 'scaffold pep')

    def failing_ls_tree(folder: Path, *args: str) -> subprocess.CompletedProcess[str]:
        if args[0] == 'ls-tree':
            return subprocess.CompletedProcess(args, 128, '', 'fatal: not a tree object')
        return subprocess.run(['git', '-C', str(folder), *args], capture_output=True, text=True, check=False)

    with pytest.raises(RepositoryError, match=r'git ls-tree of pep/docs at \w+ failed: fatal: not a tree object'):
        check(repo, base, git=failing_ls_tree)


def test_the_repo_option_goes_after_check_and_defaults_to_the_current_repository(
    repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write(repo, toml())
    assert main(['status', 'check', '--repo', str(repo / 'pep')]) == 0
    monkeypatch.chdir(repo / DAGS)
    assert main(['status', 'check']) == 0
    assert capsys.readouterr().out == '1 status file(s) valid\n' * 2


def test_a_folder_outside_a_repository_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(['status', 'check', '--repo', str(tmp_path / 'missing')]) == 1
    assert capsys.readouterr().err == f'pep: {tmp_path / "missing"} is not in a git repository\n'


def test_the_summary_exits_non_zero_on_an_invalid_file(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(repo, toml(phases=('approved', 'production')))
    assert main(['status', '--repo', str(repo)]) == 1
    captured = capsys.readouterr()
    assert captured.out == 'pep  phase  pin\n'
    assert 'history moves from approved to production' in captured.err


def test_from_tested_on_the_dag_folder_has_no_airflowignore(repo: Path) -> None:
    (repo / DAGS / 'ukb_ppp' / '.airflowignore').write_text('*\n')
    write(repo, toml(phases=THROUGH_TESTED))
    assert problems(repo) == [
        f'pep/docs/ukb_ppp/status.toml: phase tested runs the DAG: delete {DAGS}/ukb_ppp/.airflowignore'
    ]
    write(repo, toml(phases=('approved',)))
    assert problems(repo) == []
