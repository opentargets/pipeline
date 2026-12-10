"""Decision records: Markdown files with TOML frontmatter, `pep decisions check`.

Records live in `pep/docs/decisions/` (pep-wide) and `pep/docs/<name>/decisions/` (one
pep), named `NNNN-<kebab-slug>.md` and numbered per folder:

    +++
    id = 1
    title = "Each pep has its own lock"
    status = "accepted"
    date = 2026-12-10
    supersedes = []            # optional
    superseded_by = 2          # only with status "superseded"

    [scope]
    paths = ["pep/pipelines/**"]

    [[evidence]]
    id = "one-lock"
    source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md"
    claim = "Each pep is its own uv project with its own lock."
    +++

    ## Context
    Peps share nothing [one-lock].
    ## Decision
    ## Consequences

`[<evidence id>]` in the body cites evidence. Every other bracketed text outside code
counts as a citation too, except an inline link `[text](url)` and a task-list marker.
"""

from __future__ import annotations

import datetime as dt
import re
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from pep_tools.checks import CheckResult
from pep_tools.errors import InvalidDecisionError, InvalidTableError
from pep_tools.tables import choice, keys, string

FOLDERS = ('pep/docs/decisions', 'pep/docs/*/decisions')
"""Folders of the records, relative to the repository root."""
SECTIONS = ('Context', 'Decision', 'Consequences')
"""Sections every record has, as `## <section>` headings."""
FILE_NAME = re.compile(r'(\d{4})-[a-z0-9]+(?:-[a-z0-9]+)*\.md')
"""The name of a record file, `NNNN-<kebab-slug>.md`."""
EVIDENCE_ID = re.compile(r'[a-z0-9][a-z0-9-]*')
"""An evidence id, cited in the body as `[<id>]`."""
FRONTMATTER = re.compile(r'\+\+\+[ \t]*\r?\n(.*?)^\+\+\+[ \t]*\r?$\n?(.*)', re.MULTILINE | re.DOTALL)
"""A record: TOML frontmatter between `+++` lines, then the Markdown body."""
BRACKETED = re.compile(r'(?<![\\!\]])\[([^\[\]\n^][^\[\]\n]*)\](?![(\[:])')
"""Bracketed text that is a citation: a link, a reference link, its definition, an image and a footnote are none."""
TASK_MARKER = re.compile(r'^(\s*(?:>\s*)*(?:[-*+]|\d+[.)])\s+)\[[ xX]\]', re.MULTILINE)
"""A task-list marker, `- [ ]`, `1. [x]` or `> - [ ]`, which is no citation."""
CODE = re.compile(r'^(`{3,}|~{3,}).*?^\1[^\n]*$|`[^`\n]*`|<!--.*?-->', re.MULTILINE | re.DOTALL)
"""A fenced code block, closed by a fence at least as long, inline code, or an HTML comment: none holds a citation."""


class RecordStatus(StrEnum):
    """Record status of a decision record.

    A record is proposed while its PR is open, accepted by its merge, and superseded by a later record.

    >>> RecordStatus('accepted')
    <RecordStatus.ACCEPTED: 'accepted'>
    """

    PROPOSED = 'proposed'
    ACCEPTED = 'accepted'
    SUPERSEDED = 'superseded'


@dataclass(frozen=True)
class Evidence:
    """A claim a decision record cites, with the source it rests on.

    >>> Evidence('one-lock', 'pep/tools/pyproject.toml', 'pep-tools has no runtime dependency.').id
    'one-lock'
    """

    id: str
    """Identifier the body cites in brackets, e.g. `[one-lock]`."""
    source: str
    """The spec, repository file or verified fact the claim rests on."""
    claim: str
    """What the source states, in one sentence."""


@dataclass(frozen=True)
class Frontmatter:
    r"""The TOML frontmatter of a decision record.

    >>> Frontmatter.from_toml(
    ...     'id = 1\ntitle = "Own lock"\nstatus = "accepted"\ndate = 2026-12-10\n[scope]\npaths = ["pep/**"]\n'
    ... ).paths
    ('pep/**',)
    """

    id: int
    """Number of the record, the four digits that start its file name."""
    title: str
    """The decision, as one sentence."""
    status: RecordStatus
    """Proposed, accepted or superseded."""
    date: dt.date
    """Day the decision was made."""
    supersedes: tuple[int, ...]
    """Records this one replaces."""
    superseded_by: int | None
    """Record that replaces this one, set exactly when the status is superseded."""
    paths: tuple[str, ...]
    """Globs of the repository paths the decision covers, relative to its root."""
    evidence: tuple[Evidence, ...]
    """Claims the body cites."""

    @classmethod
    def from_toml(cls, text: str) -> Self:
        """The frontmatter in the TOML `text`.

        Raises:
            InvalidDecisionError: If `text` is not TOML or breaks the schema.
        """
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise InvalidDecisionError(f'frontmatter is not valid TOML: {e}') from e
        try:
            keys(data, {'id', 'title', 'status', 'date', 'scope'}, {'supersedes', 'superseded_by', 'evidence'})
            scope = data['scope']
            if not isinstance(scope, dict):
                raise InvalidTableError('scope must be a table')
            keys(scope, {'paths'}, set())
            frontmatter = cls(
                id=_integer(data['id'], 'id'),
                title=string(data, 'title'),
                status=choice(data['status'], RecordStatus, 'status'),
                date=_date(data['date']),
                supersedes=tuple(_integer(i, 'supersedes') for i in _array(data.get('supersedes', []), 'supersedes')),
                superseded_by=_integer(data['superseded_by'], 'superseded_by') if 'superseded_by' in data else None,
                paths=tuple(_glob(p) for p in _array(scope['paths'], 'scope.paths')),
                evidence=tuple(_evidence(e) for e in _array(data.get('evidence', []), 'evidence')),
            )
        except InvalidTableError as e:
            raise InvalidDecisionError(f'frontmatter: {e}') from e
        frontmatter._check()
        return frontmatter

    def _check(self) -> None:
        """Require a path, `superseded_by` exactly for a superseded record, and unique evidence ids.

        >>> Frontmatter(1, 'Own lock', RecordStatus.ACCEPTED, dt.date(2026, 12, 10), (), None, (), ())._check()
        Traceback (most recent call last):
        pep_tools.errors.InvalidDecisionError: frontmatter: scope needs at least one path
        """
        if not self.paths:
            raise InvalidDecisionError('frontmatter: scope needs at least one path')
        if self.id in self.supersedes or self.superseded_by == self.id:
            raise InvalidDecisionError(f'frontmatter: record {self.id} supersedes itself')
        if len(set(self.supersedes)) != len(self.supersedes):
            raise InvalidDecisionError('frontmatter: supersedes lists a record more than once')
        if (self.status == RecordStatus.SUPERSEDED) != (self.superseded_by is not None):
            raise InvalidDecisionError('frontmatter: superseded_by is set for, and only for, status superseded')
        ids = [e.id for e in self.evidence]
        if duplicates := sorted({i for i in ids if ids.count(i) > 1}):
            raise InvalidDecisionError(f'frontmatter: evidence ids used more than once: {", ".join(duplicates)}')


@dataclass(frozen=True)
class Decision:
    r"""A decision record with a valid frontmatter, read from its file.

    >>> Decision('pep/docs/decisions/0001-own-lock.md', Frontmatter.from_toml(
    ...     'id = 1\ntitle = "Own lock"\nstatus = "accepted"\ndate = 2026-12-10\n[scope]\npaths = ["pep/**"]\n'
    ... )).folder
    'pep/docs/decisions'
    """

    path: str
    """Path of the record, relative to the repository root."""
    frontmatter: Frontmatter
    """The frontmatter of the record."""

    @property
    def folder(self) -> str:
        """The folder of the record, where its id is unique."""
        return str(Path(self.path).parent)


def check(repo: Path) -> CheckResult:
    """Check every decision record of `repo`: its frontmatter, file name, sections, citations and links."""
    decisions: list[Decision] = []
    problems: dict[str, list[str]] = {}
    for path in sorted(p for folder in FOLDERS for p in repo.glob(f'{folder}/*.md')):
        relative = path.relative_to(repo).as_posix()
        try:
            text = path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            problems[relative] = ['is not UTF-8 text']
            continue
        frontmatter, problems[relative] = _parse(relative, text)
        if frontmatter is not None:
            decisions.append(Decision(relative, frontmatter))
    for folder in sorted({d.folder for d in decisions}):
        for path, found in _links(folder, [d for d in decisions if d.folder == folder]).items():
            problems[path].extend(found)
    flat = tuple(f'{path}: {p}' for path, found in problems.items() for p in found)
    return CheckResult(sum(1 for found in problems.values() if not found), flat)


def _parse(path: str, text: str) -> tuple[Frontmatter | None, list[str]]:
    """The frontmatter of the record `text` at `path`, or None, with the problems of the record."""
    match = FRONTMATTER.fullmatch(text)
    if not match:
        return None, ['no TOML frontmatter between +++ lines at the top']
    try:
        frontmatter = Frontmatter.from_toml(match[1])
    except InvalidDecisionError as e:
        return None, [str(e)]
    problems = []
    if not (name := FILE_NAME.fullmatch(Path(path).name)):
        problems.append('file name must be NNNN-<kebab-slug>.md')
    elif int(name[1]) != frontmatter.id:
        problems.append(f'id {frontmatter.id} does not match the file name number {name[1]}')
    body = CODE.sub('', match[2])
    headings = set(re.findall(r'^## (.+?)\s*$', body, re.MULTILINE))
    problems.extend(f'missing section "## {s}"' for s in SECTIONS if s not in headings)
    defined = {e.id for e in frontmatter.evidence}
    cited = dict.fromkeys(BRACKETED.findall(TASK_MARKER.sub(r'\1', body)))
    problems.extend(f'undefined evidence reference [{ref}]' for ref in cited if ref not in defined)
    return frontmatter, problems


def _links(folder: str, decisions: list[Decision]) -> dict[str, list[str]]:
    """Problems with ids and supersede links among the valid records of one folder."""
    problems: dict[str, list[str]] = {}
    by_id: dict[int, list[Frontmatter]] = {}
    for d in decisions:
        by_id.setdefault(d.frontmatter.id, []).append(d.frontmatter)
    for d in decisions:
        fm = d.frontmatter
        found = problems.setdefault(d.path, [])
        if len(by_id[fm.id]) > 1:
            found.append(f'id {fm.id} is used by more than one record in {folder}')
        if (new_id := fm.superseded_by) is not None:
            if new_id not in by_id:
                found.append(f'superseded by {new_id}, which is no valid record in {folder}')
            elif not any(fm.id in other.supersedes for other in by_id[new_id]):
                found.append(f'superseded by {new_id}, but {new_id} does not list {fm.id} in supersedes')
        for old_id in fm.supersedes:
            if old_id not in by_id:
                found.append(f'supersedes {old_id}, which is no valid record in {folder}')
            elif not any(other.superseded_by == fm.id for other in by_id[old_id]):
                found.append(f'supersedes {old_id}, but {old_id} is not superseded by {fm.id}')
    return problems


def _evidence(entry: Any) -> Evidence:
    """The evidence in a TOML table `entry`.

    >>> _evidence({'id': 'one-lock', 'source': 'pep/tools/pyproject.toml', 'claim': 'No dependency.'}).source
    'pep/tools/pyproject.toml'
    """
    if not isinstance(entry, dict):
        raise InvalidTableError('each evidence entry must be a table')
    keys(entry, {'id', 'source', 'claim'}, set())
    if not EVIDENCE_ID.fullmatch(evidence_id := string(entry, 'id')):
        raise InvalidTableError(f'evidence id {evidence_id!r} is not lowercase letters, digits and dashes')
    return Evidence(evidence_id, string(entry, 'source'), string(entry, 'claim'))


def _array(value: Any, key: str) -> list[Any]:
    """The TOML array `value` at `key`.

    >>> _array([1, 2], 'supersedes')
    [1, 2]
    """
    if not isinstance(value, list):
        raise InvalidTableError(f'{key} must be an array, not {value!r}')
    return value


def _integer(value: Any, key: str) -> int:
    """The positive integer `value` at `key`, a boolean excluded.

    >>> _integer(True, 'id')  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    pep_tools.errors.InvalidTableError: id must be a positive integer, not True
    """
    if type(value) is not int or value <= 0:
        raise InvalidTableError(f'{key} must be a positive integer, not {value!r}')
    return value


def _glob(value: Any) -> str:
    """The glob `value` of `scope.paths`, a non-empty string.

    >>> _glob('pep/**')
    'pep/**'
    """
    if not isinstance(value, str) or not value:
        raise InvalidTableError(f'scope.paths must hold non-empty globs, not {value!r}')
    return value


def _date(value: Any) -> dt.date:
    """The TOML date `value` of the record, a time of day excluded.

    >>> _date(dt.date(2026, 12, 10))
    datetime.date(2026, 12, 10)
    """
    if type(value) is not dt.date:
        raise InvalidTableError(f'date must be a date, e.g. 2026-12-10, not {value!r}')
    return value
