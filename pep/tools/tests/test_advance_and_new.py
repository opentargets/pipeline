"""Tests for writing status moves and decision records: `pep status advance` and `pep decisions new`."""

import datetime as dt
import re
import subprocess
from pathlib import Path

import pytest

from pep_tools.cli import main
from pep_tools.decisions import check as check_decisions
from pep_tools.decisions import new
from pep_tools.errors import InvalidStatusError, PepNotFoundError
from pep_tools.status import DAGS, Phase, Status, advance
from pep_tools.status import check as check_status

TAG = 'pep-ukb-ppp@v2026.12.11'
DAY = dt.date(2026, 12, 11)


def git(repo: Path, *args: str) -> None:
    subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with the pep ukb_ppp at verifying, its DAG folder and its release tag."""
    git(tmp_path, 'init', '-q', '-b', 'main')
    git(tmp_path, 'config', 'user.email', 'pep@opentargets.org')
    git(tmp_path, 'config', 'user.name', 'pep')
    (tmp_path / DAGS / 'ukb_ppp').mkdir(parents=True)
    (tmp_path / 'pep' / 'docs' / 'ukb_ppp').mkdir(parents=True)
    (tmp_path / 'pep' / 'docs' / 'ukb_ppp' / 'status.toml').write_text('pep = "ukb_ppp"\nphase = "verifying"\n')
    git(tmp_path, 'add', '-A')
    git(tmp_path, 'commit', '-q', '-m', 'scaffold')
    git(tmp_path, 'tag', TAG)
    return tmp_path


def status(repo: Path) -> Status:
    return Status.from_toml((repo / 'pep' / 'docs' / 'ukb_ppp' / 'status.toml').read_text())


def test_advance_walks_a_pep_through_every_phase_and_a_rerun(repo: Path) -> None:
    advance(repo, 'ukb_ppp', pr=1, merged=DAY)
    advance(repo, 'ukb_ppp', pr=2, merged=DAY)
    advance(repo, 'ukb_ppp', pr=3, merged=DAY, pin=TAG)
    advance(repo, 'ukb_ppp', pr=4, merged=DAY)
    advance(repo, 'ukb_ppp', pr=5, merged=DAY)
    assert [a.phase for a in status(repo).history] == [
        Phase.APPROVED,
        Phase.TESTED,
        Phase.PRODUCTION,
        Phase.INTEGRATED,
        Phase.TESTED,
    ]
    assert status(repo).pin == TAG
    assert check_status(repo).problems == ()


def test_the_move_to_production_needs_a_pin(repo: Path) -> None:
    advance(repo, 'ukb_ppp', pr=1, merged=DAY)
    advance(repo, 'ukb_ppp', pr=2, merged=DAY)
    with pytest.raises(InvalidStatusError, match='phase production needs a pin'):
        advance(repo, 'ukb_ppp', pr=3, merged=DAY)
    assert status(repo).phase == Phase.TESTED


def test_a_pin_comes_only_with_the_move_to_production(repo: Path) -> None:
    with pytest.raises(InvalidStatusError, match='a pin is set only with the move to production'):
        advance(repo, 'ukb_ppp', pr=1, merged=DAY, pin=TAG)


def test_a_pin_must_be_a_release_tag_of_the_pep(repo: Path) -> None:
    advance(repo, 'ukb_ppp', pr=1, merged=DAY)
    advance(repo, 'ukb_ppp', pr=2, merged=DAY)
    with pytest.raises(
        InvalidStatusError, match=re.escape('pin pep-other@v2026.12.11 is not a release tag pep-ukb-ppp@v<date>')
    ):
        advance(repo, 'ukb_ppp', pr=3, merged=DAY, pin='pep-other@v2026.12.11')


def test_an_approval_merged_before_the_last_one_is_refused(repo: Path) -> None:
    advance(repo, 'ukb_ppp', pr=1, merged=DAY)
    with pytest.raises(InvalidStatusError, match='merged before'):
        advance(repo, 'ukb_ppp', pr=2, merged=DAY - dt.timedelta(days=1))


def test_advance_of_an_unknown_pep_is_an_error(repo: Path) -> None:
    with pytest.raises(
        PepNotFoundError, match=re.escape('pep finngen has no status file pep/docs/finngen/status.toml')
    ):
        advance(repo, 'finngen', pr=1, merged=DAY)


def test_new_records_are_numbered_and_pass_the_check(repo: Path) -> None:
    first = new(repo, 'ukb_ppp', 'Ingest the UKB PPP release of 131650', today=DAY)
    second = new(repo, 'ukb_ppp', 'Harmonise to GRCh38', today=DAY)
    assert (
        first.relative_to(repo).as_posix() == 'pep/docs/ukb_ppp/decisions/0001-ingest-the-ukb-ppp-release-of-131650.md'
    )
    assert second.name == '0002-harmonise-to-grch38.md'
    assert check_decisions(repo).problems == ()
    assert 'title = "Ingest the UKB PPP release of 131650"' in first.read_text()


def test_new_record_of_an_unknown_pep_is_an_error(repo: Path) -> None:
    with pytest.raises(PepNotFoundError, match='pep finngen has no docs folder pep/docs/finngen'):
        new(repo, 'finngen', 'Use release 12', today=DAY)


def test_the_command_line_advances_and_writes_records(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(['status', 'advance', 'ukb_ppp', '--pr', '1', '--merged', '2026-12-11', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == 'pep/docs/ukb_ppp/status.toml: ukb_ppp moved to approved\n'
    assert main(['decisions', 'new', 'ukb_ppp', 'Use release 131650', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == 'wrote pep/docs/ukb_ppp/decisions/0001-use-release-131650.md\n'
    assert main(['status', 'advance', 'ukb_ppp', '--pr', '2', '--merged', '2026-12-01', '--repo', str(repo)]) == 1
    assert 'merged before' in capsys.readouterr().err
