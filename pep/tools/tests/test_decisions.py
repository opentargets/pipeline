"""Tests for the decision records: `pep decisions check`."""

import subprocess
from pathlib import Path

import pytest

from pep_tools.cli import main
from pep_tools.decisions import check

RECORDS = 'pep/docs/ukb_ppp/decisions'
"""The decision records of the pep ukb_ppp."""


def record(
    number: int = 1,
    title: str = 'Each pep has its own lock',
    status: str = 'accepted',
    extra: str = '',
    body: str = 'Peps share nothing [one-lock].\n',
) -> str:
    """A decision record as an agent writes it: TOML frontmatter between +++ lines, then the sections."""
    return f"""+++
id = {number}
title = "{title}"
status = "{status}"
date = 2026-12-10
{extra}
[scope]
paths = ["pep/pipelines/**"]

[[evidence]]
id = "one-lock"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decisions 1"
claim = "Each pep is its own uv project with its own lock."
+++

## Context

{body}
## Decision

Each pep has its own `uv.lock`.

## Consequences

A pep never blocks another.
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    return tmp_path


def write(repo: Path, text: str, name: str = '0001-own-lock.md', folder: str = RECORDS) -> None:
    path = repo / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def problems(repo: Path) -> list[str]:
    return list(check(repo).problems)


def test_a_complete_record_is_valid(repo: Path) -> None:
    write(repo, record())
    assert problems(repo) == []
    assert check(repo).valid == 1


def test_records_live_in_the_docs_folder_of_a_pep(repo: Path) -> None:
    write(repo, record(), folder='pep/docs/decisions')
    assert check(repo).valid == 0
    write(repo, record())
    assert check(repo).valid == 1


def test_a_missing_section_is_reported(repo: Path) -> None:
    write(repo, record().replace('## Consequences\n', '## Outcome\n'))
    assert problems(repo) == [f'{RECORDS}/0001-own-lock.md: missing section "## Consequences"']


def test_an_undefined_citation_is_reported(repo: Path) -> None:
    write(repo, record(body='Peps share nothing [one-lock], see [missing] and [the docs](https://docs.astral.sh).\n'))
    assert problems(repo) == [f'{RECORDS}/0001-own-lock.md: undefined evidence reference [missing]']


def test_brackets_in_code_and_task_markers_are_not_citations(repo: Path) -> None:
    write(repo, record(body='Run `make [target]`.\n\n- [ ] relock\n- [x] test\n\n```toml\n[scope]\n```\n'))
    assert problems(repo) == []


def test_a_file_name_and_its_id_must_agree(repo: Path) -> None:
    write(repo, record(number=2))
    write(repo, record(), name='Own lock.md')
    assert problems(repo) == [
        f'{RECORDS}/0001-own-lock.md: id 2 does not match the file name number 0001',
        f'{RECORDS}/Own lock.md: file name must be NNNN-<kebab-slug>.md',
    ]


def test_frontmatter_needs_plus_lines_and_valid_toml(repo: Path) -> None:
    write(repo, record().replace('+++', '---'))
    write(repo, record().replace('id = 1', 'id = '), name='0002-broken.md')
    found = problems(repo)
    assert found[0] == f'{RECORDS}/0001-own-lock.md: no TOML frontmatter between +++ lines at the top'
    assert found[1].startswith(f'{RECORDS}/0002-broken.md: frontmatter is not valid TOML:')


def test_unknown_keys_and_a_bad_status_are_reported(repo: Path) -> None:
    write(repo, record(extra='members = ["pep-tools"]\n'))
    write(repo, record(number=2, status='draft'), name='0002-draft.md')
    assert problems(repo) == [
        f'{RECORDS}/0001-own-lock.md: frontmatter: unknown key members',
        f'{RECORDS}/0002-draft.md: frontmatter: status draft is none of proposed, accepted, superseded',
    ]


def test_a_scope_needs_a_path(repo: Path) -> None:
    write(repo, record().replace('paths = ["pep/pipelines/**"]', 'paths = []'))
    assert problems(repo) == [f'{RECORDS}/0001-own-lock.md: frontmatter: scope needs at least one path']


def test_supersede_links_go_both_ways(repo: Path) -> None:
    write(repo, record(status='superseded', extra='superseded_by = 2\n'))
    write(repo, record(number=2, title='Peps share one lock', extra='supersedes = [1]\n'), name='0002-one-lock.md')
    assert problems(repo) == []
    write(repo, record(number=2, title='Peps share one lock'), name='0002-one-lock.md')
    assert problems(repo) == [f'{RECORDS}/0001-own-lock.md: superseded by 2, but 2 does not list 1 in supersedes']


def test_superseded_by_comes_exactly_with_status_superseded(repo: Path) -> None:
    write(repo, record(extra='superseded_by = 2\n'))
    assert problems(repo) == [
        f'{RECORDS}/0001-own-lock.md: frontmatter: superseded_by is set for, and only for, status superseded'
    ]


def test_ids_are_unique_per_pep(repo: Path) -> None:
    write(repo, record())
    write(repo, record(), name='0001-again.md')
    write(repo, record(), folder='pep/docs/finngen/decisions')
    assert problems(repo) == [
        f'{RECORDS}/0001-again.md: id 1 is used by more than one record in {RECORDS}',
        f'{RECORDS}/0001-own-lock.md: id 1 is used by more than one record in {RECORDS}',
    ]


def test_the_command_line_reports_problems_and_counts_valid_records(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(repo, record())
    assert main(['decisions', 'check', '--repo', str(repo)]) == 0
    assert capsys.readouterr().out == '1 decision record(s) valid\n'
    write(repo, record().replace('## Context\n', ''))
    assert main(['decisions', 'check', '--repo', str(repo)]) == 1
    assert capsys.readouterr().err == f'{RECORDS}/0001-own-lock.md: missing section "## Context"\n'


def test_footnotes_reference_links_images_and_comments_are_not_citations(repo: Path) -> None:
    body = (
        'Peps share nothing [one-lock][^1], see the [uv docs][uv] and ![diagram](d.png).\n\n'
        '[uv]: https://docs.astral.sh/uv\n[^1]: A footnote.\n\n<!-- [draft] -->\n\n'
        '1. [ ] relock\n> - [x] test\n\n````md\n```\n[nested]\n```\n````\n'
    )
    write(repo, record(body=body))
    assert problems(repo) == []


def test_supersede_links_are_checked_against_every_record_sharing_an_id(repo: Path) -> None:
    write(repo, record(status='superseded', extra='superseded_by = 2\n'))
    write(repo, record(number=2, title='Plain'), name='0002-b.md')
    write(repo, record(number=2, title='Replacement', extra='supersedes = [1]\n'), name='0002-c.md')
    found = problems(repo)
    assert not any('does not list 1' in p for p in found)
    assert f'{RECORDS}/0002-b.md: id 2 is used by more than one record in {RECORDS}' in found


def test_links_to_missing_records_are_reported(repo: Path) -> None:
    write(repo, record(status='superseded', extra='superseded_by = 3\nsupersedes = [7]\n'))
    assert problems(repo) == [
        f'{RECORDS}/0001-own-lock.md: superseded by 3, which is no valid record in {RECORDS}',
        f'{RECORDS}/0001-own-lock.md: supersedes 7, which is no valid record in {RECORDS}',
    ]


def test_a_supersede_link_back_that_is_missing_is_reported(repo: Path) -> None:
    write(repo, record())
    write(repo, record(number=2, title='Peps share one lock', extra='supersedes = [1]\n'), name='0002-one-lock.md')
    assert problems(repo) == [f'{RECORDS}/0002-one-lock.md: supersedes 1, but 1 is not superseded by 2']


@pytest.mark.parametrize(
    ('extra', 'message'),
    [
        ('supersedes = [1]\n', 'record 1 supersedes itself'),
        ('supersedes = [3, 3]\n', 'supersedes lists a record more than once'),
    ],
)
def test_a_record_cannot_supersede_itself_or_a_record_twice(repo: Path, extra: str, message: str) -> None:
    write(repo, record(extra=extra))
    assert problems(repo) == [f'{RECORDS}/0001-own-lock.md: frontmatter: {message}']


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        (('date = 2026-12-10', 'date = 2026-12-10T10:00:00'), 'date must be a date'),
        (('id = 1', 'id = true'), 'id must be a positive integer, not True'),
        (('[scope]\npaths = ["pep/pipelines/**"]', 'scope = "pep"'), 'scope must be a table'),
        (('paths = ["pep/pipelines/**"]', 'paths = [""]'), "scope.paths must hold non-empty globs, not ''"),
        (('id = "one-lock"', 'id = "One Lock"'), "evidence id 'One Lock' is not lowercase letters, digits and dashes"),
        (
            ('lock."\n+++', 'lock."\n\n[[evidence]]\nid = "one-lock"\nsource = "s"\nclaim = "c"\n+++'),
            'evidence ids used more than once: one-lock',
        ),
    ],
)
def test_frontmatter_types_are_checked(repo: Path, change: tuple[str, str], message: str) -> None:
    write(repo, record().replace(*change, 1))
    [problem] = problems(repo)
    assert message in problem


def test_a_record_that_is_not_utf8_is_reported(repo: Path) -> None:
    path = repo / RECORDS / '0001-own-lock.md'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'+++\nid = 1\ntitle = "\xff"\n+++\n')
    assert problems(repo) == [f'{RECORDS}/0001-own-lock.md: is not UTF-8 text']
