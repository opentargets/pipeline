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

1. [phases] The phases are verifying, approved, tested, production, integrated.
2. [records] Decision records hold the data calls of a pep: one per call.

## Commands

Run `pep status check`.
"""

SKILL = """---
name: pep-run
---

# Building a pep

## Core

1. [entry] A pep runs as `python -m pep_<name>`.

## Steps
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository holding the pep guide and the pep-run skill, each with a core section."""
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    guide, skill = DOCUMENTS
    (tmp_path / guide).parent.mkdir(parents=True)
    (tmp_path / guide).write_text(GUIDE)
    (tmp_path / skill).parent.mkdir(parents=True)
    (tmp_path / skill).write_text(SKILL)
    return tmp_path


def test_the_core_points_are_listed_by_file_and_number(repo: Path) -> None:
    assert [e.line for e in extract(repo)] == [
        '1:entry:A pep runs as `python -m pep_<name>`.:.agents/skills/pep-run/SKILL.md',
        '1:phases:The phases are verifying, approved, tested, production, integrated.:pep/AGENTS.md',
        '2:records:Decision records hold the data calls of a pep: one per call.:pep/AGENTS.md',
    ]


def test_a_line_keeps_colons_in_its_text() -> None:
    line = '2:records:Decision records hold the data calls of a pep: one per call.:pep/AGENTS.md'
    assert Expectation.parse(line) == Expectation(
        2, 'records', 'Decision records hold the data calls of a pep: one per call.', 'pep/AGENTS.md'
    )
    assert Expectation.parse(line).line == line


def test_the_snapshot_is_written_and_then_checks_clean(repo: Path) -> None:
    assert not check(repo).ok
    assert write(repo) == 3
    assert (repo / SNAPSHOT).read_text().splitlines()[0].startswith('1:entry:')
    assert check(repo).problems == ()


def test_a_changed_core_point_is_reported_against_the_snapshot(repo: Path) -> None:
    write(repo)
    guide = repo / DOCUMENTS[0]
    guide.write_text(guide.read_text().replace('production, integrated.', 'production, integrated, frozen.'))
    gone = '1:phases:The phases are verifying, approved, tested, production, integrated.:pep/AGENTS.md'
    new = '1:phases:The phases are verifying, approved, tested, production, integrated, frozen.:pep/AGENTS.md'
    assert check(repo).problems == (
        f'{SNAPSHOT}: core point no longer in the documents: {gone}',
        f'{SNAPSHOT}: core point missing from the snapshot: {new}',
    )


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        (('## Core', '## Essentials'), 'pep/AGENTS.md has no ## Core section'),
        (('2. [records]', '3. [records]'), 'pep/AGENTS.md: core point 3 follows 1; the points are numbered 1, 2, 3, …'),
        (('2. [records]', '2. [phases]'), 'pep/AGENTS.md: core id phases is used twice'),
        (('2. [records]', '2. records'), 'pep/AGENTS.md: core point 2 has no [id]'),
    ],
)
def test_a_malformed_core_section_is_an_error(repo: Path, change: tuple[str, str], message: str) -> None:
    guide = repo / DOCUMENTS[0]
    guide.write_text(guide.read_text().replace(*change))
    with pytest.raises(InvalidExpectationsError, match=message.replace('[', r'\[').replace('.', r'\.')):
        extract(repo)


def test_the_command_line_lists_checks_and_writes(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(['expectations', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith('1:entry:')
    assert main(['expectations', '--check', '--repo', str(repo)]) == 1
    assert 'core point missing from the snapshot' in capsys.readouterr().err
    assert main(['expectations', '--write', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == f'3 core point(s) written to {SNAPSHOT}\n'
    assert main(['expectations', '--check', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == '3 core point(s) match the snapshot\n'
