"""Decision records: Markdown files with schema-validated frontmatter.

Records live in `docs/decisions/` (pps-wide) and `docs/sources/<name>/decisions/`
(one datasource) of the workspace, named `NNNN-<kebab-slug>.md` and numbered per folder:

    ---
    id: 1
    title: Use a uv workspace
    status: accepted
    date: 2026-12-09
    supersedes: []
    superseded_by: null
    scope: {paths: [pps/pyproject.toml], members: [pps]}
    evidence:
      - {id: uv-workspace, source: pps/pyproject.toml, claim: pps is a uv workspace.}
    ---
    ## Context
    Members isolate dependencies [uv-workspace].
    ## Decision
    ## Consequences

Paths are relative to the repository root. `[<evidence id>]` in the body cites evidence.
Every other bracketed text outside code counts as a citation too, except an inline link
`[text](url)` and a task-list marker (`- [ ]`, `- [x]`); reference-style links are not
supported.
"""

import argparse
import datetime as dt
import json
import re
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from pps.errors import InvalidDecisionRecordsError, OutsideRepositoryError, PpsError
from pps.workspace import DOCS, ROOT, SOURCES, MemberName, canonical_name

FOLDERS = (f'{DOCS}/decisions', f'{DOCS}/{SOURCES}/*/decisions')

SECTIONS = ('Context', 'Decision', 'Consequences')

FILE_NAME = re.compile(r'(\d{4})-[a-z0-9]+(?:-[a-z0-9]+)*\.md')

EVIDENCE_ID = r'[a-z0-9][a-z0-9-]*'

BRACKETED = re.compile(r'(?<!\\)\[([^\[\]\n]*)\](?!\()')

"""Bracketed text outside an inline link `[text](url)`: a citation, defined or not."""

TASK_MARKER = re.compile(r'^(\s*[-*+]\s+)\[[ xX]\]', re.MULTILINE)

CODE = re.compile(r'^(```|~~~).*?^\1[^\n]*$|`[^`\n]*`', re.MULTILINE | re.DOTALL)

FRONTMATTER = re.compile(r'---\n(.*?)^---\n?(.*)', re.MULTILINE | re.DOTALL)


class RecordStatus(StrEnum):
    """Record status of a decision record: accepted by a merged PR, and superseded by a later record."""

    PROPOSED = 'proposed'
    ACCEPTED = 'accepted'
    SUPERSEDED = 'superseded'


MODEL_CONFIG = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

"""Config of every model here: frozen, closed, with field docstrings as descriptions."""


class Evidence(BaseModel):
    """A claim a decision record cites, with the source it rests on.

    >>> Evidence(id='lockfile', source='pps/uv.lock', claim='The workspace has one lockfile.').id
    'lockfile'
    """

    model_config = MODEL_CONFIG

    id: Annotated[str, Field(pattern=f'^{EVIDENCE_ID}$')]
    """Identifier the record's text cites in brackets, e.g. `[lockfile]`."""
    source: str
    """The spec, repository file or verified fact the claim rests on."""
    claim: str
    """What the source states, in one sentence."""


class Scope(BaseModel):
    """The paths and members a decision record covers; at least one of the two.

    >>> Scope(members=['pps-spark']).members
    ['pps-spark']
    """

    model_config = MODEL_CONFIG

    paths: list[str] = []
    """Globs relative to the repository root; `**` spans folders."""
    members: list[Annotated[str, Field(pattern=r'^pps(-[a-z0-9]+)*$')]] = []
    """Packages whose folders the decision covers, e.g. `pps` or `pps-spark`."""

    @model_validator(mode='after')
    def _not_empty(self) -> Self:
        """Require at least one path or member."""
        if not self.paths and not self.members:
            raise ValueError('scope needs at least one path or member')
        return self


class Frontmatter(BaseModel):
    """The YAML frontmatter of a decision record.

    >>> Frontmatter(
    ...     id=1,
    ...     title='pps is a uv workspace',
    ...     status='accepted',
    ...     date='2026-12-09',
    ...     scope={'members': ['pps']},
    ... ).status
    <RecordStatus.ACCEPTED: 'accepted'>
    """

    model_config = MODEL_CONFIG

    id: int
    """Number of the record, the four digits that start its file name."""
    title: str
    """The decision, as one sentence."""
    status: RecordStatus
    """Proposed, accepted or superseded."""
    date: dt.date
    """Day the decision was made."""
    supersedes: list[int] = []
    """Records this one replaces."""
    superseded_by: int | None = None
    """Record that replaces this one, set exactly when the status is superseded."""
    scope: Scope
    """Paths and members the decision covers."""
    evidence: list[Evidence] = []
    """Claims the text cites."""

    @model_validator(mode='after')
    def _consistent(self) -> Self:
        """Require `superseded_by` exactly for a superseded record, and unique evidence ids."""
        if (self.status == RecordStatus.SUPERSEDED) != (self.superseded_by is not None):
            raise ValueError('superseded_by is required for, and only for, status superseded')
        evidence_ids = [e.id for e in self.evidence]
        if duplicates := sorted({i for i in evidence_ids if evidence_ids.count(i) > 1}):
            raise ValueError(f'evidence ids used more than once: {", ".join(duplicates)}')
        return self


@dataclass(frozen=True)
class Decision:
    """A decision record read from its file."""

    path: Path
    """Relative to the repository root."""
    frontmatter: Frontmatter
    """The validated frontmatter."""
    body: str
    """The Markdown after the frontmatter."""


def load(root: Path = ROOT) -> tuple[list[Decision], list[str]]:
    """Every readable record under the workspace `root`, and all problems as `<path>: <message>`."""
    repo = root.parent
    records: list[Decision] = []
    problems: dict[Path, list[str]] = {}
    for path in sorted(p for folder in FOLDERS for p in root.glob(f'{folder}/*.md')):
        relative = path.relative_to(repo)
        decision, problems[relative] = _parse(relative, path.read_text())
        if decision:
            records.append(decision)
    for folder in sorted({d.path.parent for d in records}):
        for path, found in _links(folder, [d for d in records if d.path.parent == folder]).items():
            problems[path].extend(found)
    return records, [f'{path}: {p}' for path, found in problems.items() for p in found]


def owner(root: Path, path: str) -> str | None:
    """The package owning a repository path.

    A member owns `sources/<name>/` and `docs/sources/<name>/` of the workspace, core owns
    the rest of the workspace outside `docs/`.
    """
    parts = Path(path).parts
    if not parts or parts[0] != root.name:
        return None
    inner = parts[1:]
    for prefix in ((SOURCES,), (DOCS, SOURCES)):
        n = len(prefix)
        if len(inner) > n and inner[:n] == prefix:
            return MemberName.of(inner[n]).package
    return None if inner[:1] == (DOCS,) else canonical_name(root.name)


def decisions_for(root: Path, path: str) -> list[Decision]:
    """Accepted records whose scope covers `path`, relative to the repository root.

    Raises:
        InvalidDecisionRecordsError: If any record has a problem.
    """
    path = path.strip('/')
    package = owner(root, path)
    return [
        d
        for d in _valid(root)
        if d.frontmatter.status == RecordStatus.ACCEPTED
        and (package in d.frontmatter.scope.members or any(_glob(p).fullmatch(path) for p in d.frontmatter.scope.paths))
    ]


def export(root: Path = ROOT) -> str:
    """Every record's path and frontmatter, as a JSON list.

    Raises:
        InvalidDecisionRecordsError: If any record has a problem.
    """
    rows: list[dict[str, Any]] = [{'path': str(d.path), **d.frontmatter.model_dump(mode='json')} for d in _valid(root)]
    return json.dumps(rows, indent=2)


def main(argv: list[str]) -> int:
    """Run `pps adr {check|for <path>|export}`."""
    parser = argparse.ArgumentParser(prog='pps adr', description='Check and query decision records.')
    parser.add_argument('--root', type=Path, default=ROOT, help='pps workspace folder (default: %(default)s)')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check', help='validate every decision record')
    commands.add_parser('for', help='list the accepted decisions covering a path').add_argument('path')
    commands.add_parser('export', help='print every frontmatter as JSON')
    args = parser.parse_args(argv)
    root = args.root.resolve()

    try:
        match args.command:
            case 'check':
                print(f'{len(_valid(root))} decision record(s) valid')  # noqa: T201
            case 'for':
                for d in decisions_for(root, _repository_path(root.parent, args.path)):
                    print(f'{d.path}: {d.frontmatter.title}')  # noqa: T201
            case _:
                print(export(root))  # noqa: T201
    except PpsError as e:
        print(e, file=sys.stderr)  # noqa: T201
        return 1
    return 0


def _parse(path: Path, text: str) -> tuple[Decision | None, list[str]]:
    """The record in `text`, read from `path`, or None, with the problems found."""
    match = FRONTMATTER.fullmatch(text)
    if not match:
        return None, ['no frontmatter between --- lines at the top']
    try:
        data = yaml.safe_load(match[1])
    except yaml.YAMLError as e:
        return None, [f'frontmatter is not valid YAML: {e}'.replace('\n', ' ')]
    if not isinstance(data, dict):
        return None, ['frontmatter must be a mapping']
    try:
        fm = Frontmatter.model_validate(data)
    except ValidationError as e:
        return None, [f'frontmatter {".".join(map(str, err["loc"])) or "root"}: {err["msg"]}' for err in e.errors()]

    problems = []
    if not (name := FILE_NAME.fullmatch(path.name)):
        problems.append('file name must be NNNN-<kebab-slug>.md')
    elif int(name[1]) != fm.id:
        problems.append(f'id {fm.id} does not match the file name number {name[1]}')
    body = CODE.sub('', match[2])
    headings = set(re.findall(r'^## (.+?)\s*$', body, re.MULTILINE))
    problems.extend(f'missing section "## {s}"' for s in SECTIONS if s not in headings)
    defined = {e.id for e in fm.evidence}
    cited = dict.fromkeys(BRACKETED.findall(TASK_MARKER.sub(r'\1', body)))
    problems.extend(f'undefined evidence reference [{ref}]' for ref in cited if ref not in defined)
    return Decision(path, fm, match[2]), problems


def _links(folder: Path, records: list[Decision]) -> dict[Path, list[str]]:
    """Problems with ids and supersede links among the records of one folder."""
    problems: dict[Path, list[str]] = {}
    by_id: dict[int, list[Decision]] = {}
    for d in records:
        by_id.setdefault(d.frontmatter.id, []).append(d)
    for d in records:
        fm = d.frontmatter
        found = problems.setdefault(d.path, [])
        if len(by_id[fm.id]) > 1:
            found.append(f'id {fm.id} is used by more than one record in {folder}')
        if (new_id := fm.superseded_by) is not None:
            if new_id not in by_id:
                found.append(f'superseded by {new_id}, which does not exist in {folder}')
            elif fm.id not in by_id[new_id][0].frontmatter.supersedes:
                found.append(f'superseded by {new_id}, but {new_id} does not list {fm.id} in supersedes')
        for old_id in fm.supersedes:
            if old_id not in by_id:
                found.append(f'supersedes {old_id}, which does not exist in {folder}')
            elif by_id[old_id][0].frontmatter.superseded_by != fm.id:
                found.append(f'supersedes {old_id}, but {old_id} is not superseded by {fm.id}')
    return problems


def _valid(root: Path) -> list[Decision]:
    """Every record under the workspace `root`, failing if any has a problem."""
    records, problems = load(root)
    if problems:
        raise InvalidDecisionRecordsError('\n'.join(problems))
    return records


def _glob(pattern: str) -> re.Pattern[str]:
    """A regular expression matching the paths of a scope glob, where `**` spans folders.

    >>> bool(_glob('pps/sources/**').fullmatch('pps/sources/spark/src/pps_spark/session.py'))
    True
    >>> bool(_glob('pps/*.py').fullmatch('pps/src/pps/core.py'))
    False
    """
    tokens = {'/**': '(?:/.*)?', '**/': '(?:.*/)?', '**': '.*', '*': '[^/]*', '?': '[^/]'}
    parts = re.split(r'(/\*\*$|\*\*/|\*\*|\*|\?)', pattern)
    return re.compile(''.join(tokens.get(p, re.escape(p)) for p in parts))


def _repository_path(repo: Path, path: str) -> str:
    """A command-line path made relative to the repository root.

    The path is absolute or relative to the working directory, and need not exist.

    Raises:
        OutsideRepositoryError: If the path lies outside the repository.
    """
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(repo):
        raise OutsideRepositoryError(f'{path} is outside the repository {repo}')
    return resolved.relative_to(repo).as_posix()
