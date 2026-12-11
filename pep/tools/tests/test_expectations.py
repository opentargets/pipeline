"""Tests for the core points of the pep documents: `pep expectations [--check | --write]`."""

import subprocess
from pathlib import Path

import pytest

from pep_tools.cli import main
from pep_tools.errors import InvalidExpectationsError
from pep_tools.expectations import DOCUMENTS, SNAPSHOT, Expectation, check, extract, write

GUIDE = """# pep

The guide of pep.

## Core

1. [phases] The phases are due-diligence, development, test and prod.
2. [files] Each member holds facts.md, decisions.md and status.toml: in every phase.
3. [tools] pep-tools runs on the Python standard library alone.

## Commands

Run `pep status check`.
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository holding the pep guide with its core section."""
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    [guide] = DOCUMENTS
    (tmp_path / guide).parent.mkdir(parents=True)
    (tmp_path / guide).write_text(GUIDE)
    return tmp_path


def test_the_core_points_are_listed_by_file_and_number(repo: Path) -> None:
    assert [e.line for e in extract(repo)] == [
        '1:phases:The phases are due-diligence, development, test and prod.:pep/AGENTS.md',
        '2:files:Each member holds facts.md, decisions.md and status.toml: in every phase.:pep/AGENTS.md',
        '3:tools:pep-tools runs on the Python standard library alone.:pep/AGENTS.md',
    ]


def test_a_line_keeps_colons_in_its_text() -> None:
    line = '2:files:Each member holds facts.md, decisions.md and status.toml: in every phase.:pep/AGENTS.md'
    assert Expectation.parse(line) == Expectation(
        2, 'files', 'Each member holds facts.md, decisions.md and status.toml: in every phase.', 'pep/AGENTS.md'
    )
    assert Expectation.parse(line).line == line


def test_the_snapshot_is_written_and_then_checks_clean(repo: Path) -> None:
    assert not check(repo).ok
    assert write(repo) == 3
    assert (repo / SNAPSHOT).read_text().splitlines()[0].startswith('1:phases:')
    assert check(repo).problems == ()


def test_a_changed_core_point_is_reported_against_the_snapshot(repo: Path) -> None:
    write(repo)
    guide = repo / DOCUMENTS[0]
    guide.write_text(guide.read_text().replace('test and prod.', 'test, prod and archived.'))
    gone = '1:phases:The phases are due-diligence, development, test and prod.:pep/AGENTS.md'
    new = '1:phases:The phases are due-diligence, development, test, prod and archived.:pep/AGENTS.md'
    assert check(repo).problems == (
        f'{SNAPSHOT}: core point no longer in the documents: {gone}',
        f'{SNAPSHOT}: core point missing from the snapshot: {new}',
    )


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        (('## Core', '## Essentials'), 'pep/AGENTS.md has no ## Core section'),
        (('2. [files]', '3. [files]'), 'pep/AGENTS.md: core point 3 follows 1; the points are numbered 1, 2, 3, …'),
        (('2. [files]', '2. [phases]'), 'pep/AGENTS.md: core id phases is used twice'),
        (('2. [files]', '2. files'), 'pep/AGENTS.md: core point 2 has no [id]'),
    ],
)
def test_a_malformed_core_section_is_an_error(repo: Path, change: tuple[str, str], message: str) -> None:
    guide = repo / DOCUMENTS[0]
    guide.write_text(guide.read_text().replace(*change))
    with pytest.raises(InvalidExpectationsError, match=message.replace('[', r'\[').replace('.', r'\.')):
        extract(repo)


def test_the_command_line_lists_checks_and_writes(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(['expectations', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith('1:phases:')
    assert main(['expectations', '--check', '--repo', str(repo)]) == 1
    assert 'core point missing from the snapshot' in capsys.readouterr().err
    assert main(['expectations', '--write', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == f'3 core point(s) written to {SNAPSHOT}\n'
    assert main(['expectations', '--check', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == '3 core point(s) match the snapshot\n'
