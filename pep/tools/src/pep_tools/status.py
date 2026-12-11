"""The structure of the members and their phases: `pep status [check [--base <rev>] | advance]`.

Every member, a folder under `pep/pipelines/`, holds three files in every phase:
`facts.md`, `decisions.md` and `status.toml`. The status names the member and its phase,
with an optional history of the moves:

    member = "ukb_ppp"
    phase = "development"

    [[history]]
    phase = "development"
    pr = 312
    merged = 2026-12-11

The phases run due-diligence, development, test, prod. A member starts at due-diligence
and moves one phase forward per approved PR; from test it may return to development, and
from prod to any earlier phase. From test on, its staging DAG exists.
From development on, it registers a `Makefile`, whose `dev`, `test` and `lint` targets CI
runs. `pep status check --base <rev>` also checks each move against the status at `<rev>`.
Nothing checks what the files hold.
"""

from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from pep_tools import repository
from pep_tools.checks import CheckResult
from pep_tools.errors import InvalidMemberNameError, InvalidStatusError, InvalidTableError, MemberNotFoundError
from pep_tools.names import MemberName
from pep_tools.repository import DAGS, FILES, MAKEFILE, PIPELINES, STATUS_FILE, Git
from pep_tools.tables import array, choice, date, keys, positive_integer, string


class Phase(StrEnum):
    """The phase of a member.

    >>> [p.value for p in Phase]
    ['due-diligence', 'development', 'test', 'prod']
    """

    DUE_DILIGENCE = 'due-diligence'
    DEVELOPMENT = 'development'
    TEST = 'test'
    PROD = 'prod'

    def reaches(self, other: Phase) -> bool:
        """Whether a member moves from this phase to `other` in one PR.

        A member moves one phase forward; from test it may return to development, and from
        prod to any earlier phase.

        >>> Phase.DEVELOPMENT.reaches(Phase.TEST), Phase.DEVELOPMENT.reaches(Phase.PROD)
        (True, False)
        >>> Phase.PROD.reaches(Phase.DUE_DILIGENCE), Phase.TEST.reaches(Phase.DEVELOPMENT)
        (True, True)
        """
        order = list(Phase)
        match self:
            case Phase.PROD:
                return other is not Phase.PROD
            case Phase.TEST if other is Phase.DEVELOPMENT:
                return True
            case _:
                return order.index(other) == order.index(self) + 1

    @property
    def built(self) -> bool:
        """Whether a member in this phase has code, and so a `Makefile`: from development on.

        >>> Phase.DUE_DILIGENCE.built, Phase.TEST.built
        (False, True)
        """
        return self is not Phase.DUE_DILIGENCE

    @property
    def runs(self) -> bool:
        """Whether a member in this phase runs its staging DAG, and so has one: in test and prod.

        >>> Phase.DEVELOPMENT.runs, Phase.TEST.runs
        (False, True)
        """
        return self in {Phase.TEST, Phase.PROD}


@dataclass(frozen=True)
class Move:
    """A move of a member to a phase, by an approved PR.

    >>> Move(Phase.DEVELOPMENT, pr=312, merged=dt.date(2026, 12, 11)).pr
    312
    """

    phase: Phase
    """The phase the PR moved the member to."""
    pr: int | None
    """Number of the PR, when known."""
    merged: dt.date
    """Day the PR was merged."""


@dataclass(frozen=True)
class Status:
    r"""The status of a member: its phase and the moves that led there.

    >>> Status.from_toml('member = "ukb_ppp"\nphase = "due-diligence"\n').phase
    <Phase.DUE_DILIGENCE: 'due-diligence'>
    """

    member: str
    """Name of the member, its folder under `pep/pipelines/`."""
    phase: Phase
    """The phase of the member."""
    history: tuple[Move, ...] = ()
    """The moves, oldest first."""

    @classmethod
    def from_toml(cls, text: str) -> Self:
        r"""The status in the TOML `text`.

        >>> Status.from_toml('member = "ukb_ppp"\nphase = "approved"\n')  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        pep_tools.errors.InvalidStatusError: phase approved is none of due-diligence, development, test, prod

        Raises:
            InvalidStatusError: If `text` is not TOML or not a status; the message names the first problem.
        """
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise InvalidStatusError(f'not valid TOML: {e}') from e
        try:
            keys(data, required={'member', 'phase'}, optional={'history'})
            return cls(
                member=MemberName.of(string(data, 'member')).folder,
                phase=choice(data['phase'], Phase, 'phase'),
                history=tuple(_move(entry) for entry in array(data.get('history', []), 'history')),
            )
        except InvalidMemberNameError as e:
            raise InvalidStatusError(f'member {e}') from e
        except InvalidTableError as e:
            raise InvalidStatusError(str(e)) from e

    def to_toml(self) -> str:
        r"""The status as TOML.

        >>> move = Move(Phase.DEVELOPMENT, 12, dt.date(2026, 12, 11))
        >>> print(Status('ukb_ppp', Phase.DEVELOPMENT, (move,)).to_toml())
        member = "ukb_ppp"
        phase = "development"
        <BLANKLINE>
        [[history]]
        phase = "development"
        pr = 12
        merged = 2026-12-11
        <BLANKLINE>
        """
        lines = [f'member = "{self.member}"', f'phase = "{self.phase}"']
        for move in self.history:
            lines += ['', '[[history]]', f'phase = "{move.phase}"']
            lines += [f'pr = {move.pr}'] if move.pr is not None else []
            lines += [f'merged = {move.merged}']
        return '\n'.join(lines) + '\n'


@dataclass(frozen=True)
class Member:
    """A member with its status, read from its folder.

    >>> Member('pep/pipelines/ukb_ppp', Status('ukb_ppp', Phase.TEST)).status.phase
    <Phase.TEST: 'test'>
    """

    path: str
    """The folder of the member, relative to the repository root."""
    status: Status
    """The status in its status file."""


def member_folders(repo: Path) -> list[Path]:
    """The member folders of `repo`: every folder under `pep/pipelines/` but hidden ones, by name."""
    folder = repo / PIPELINES
    return sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith('.')) if folder.is_dir() else []


def load(repo: Path) -> tuple[list[Member], list[str]]:
    """Every member of `repo` with a valid status, and the other status files' problems as `<path>: <message>`."""
    found: list[Member] = []
    problems: list[str] = []
    for folder in member_folders(repo):
        relative = folder.relative_to(repo).as_posix()
        if not (folder / STATUS_FILE).exists():
            continue
        try:
            found.append(Member(relative, Status.from_toml((folder / STATUS_FILE).read_text())))
        except InvalidStatusError as e:
            problems.append(f'{relative}/{STATUS_FILE}: {e}')
    return found, problems


def check(repo: Path, base: str | None = None, git: Git = repository.git) -> CheckResult:
    """Check every member of `repo`: its three files, its status and, from development on, its `Makefile`.

    With `base`, a git revision, each phase is also checked as a move from the phase at
    `base`: a new member starts at due-diligence. `git` runs git; the default runs it for
    real.
    """
    if base is not None and git(repo, 'rev-parse', '--verify', '--quiet', f'{base}^{{commit}}').returncode != 0:
        return CheckResult(0, (f'base revision {base} not found',))
    problems: list[str] = []
    valid = 0
    for folder in member_folders(repo):
        path = folder.relative_to(repo).as_posix()
        found = [f'{path}: {name} is missing' for name in FILES if not (folder / name).exists()]
        if (folder / STATUS_FILE).exists():
            try:
                member = Member(path, Status.from_toml((folder / STATUS_FILE).read_text()))
            except InvalidStatusError as e:
                found.append(f'{path}/{STATUS_FILE}: {e}')
            else:
                moved = _move_from(git, repo, member, base) if base is not None else []
                found += [f'{path}: {p}' for p in [*_structure(repo, folder, member.status), *moved]]
        valid += not found
        problems += found
    return CheckResult(valid, tuple(sorted(problems)))


def advance(repo: Path, name: str, phase: Phase, pr: int | None = None, merged: dt.date | None = None) -> Path:
    """Move the member `name` to `phase`, recording the move by PR `pr` merged on `merged` (default today, UTC).

    Return the path of the status file.

    Raises:
        MemberNotFoundError: If the member has no status file.
        InvalidStatusError: If the member cannot move from its phase to `phase` in one PR.
    """
    path = repo / PIPELINES / MemberName.of(name).folder / STATUS_FILE
    if not path.exists():
        raise MemberNotFoundError(f'member {name} has no status file {path.relative_to(repo).as_posix()}')
    current = Status.from_toml(path.read_text())
    if not current.phase.reaches(phase):
        raise InvalidStatusError(f'{name} cannot move from {current.phase} to {phase}: {_rule(current.phase)}')
    moved = Status(current.member, phase, (*current.history, Move(phase, pr, merged or dt.datetime.now(dt.UTC).date())))
    path.write_text(moved.to_toml())
    return path


def summary(found: list[Member]) -> str:
    """A table of the members, one row of name and phase each under a header, sorted by name.

    >>> print(summary([Member('pep/pipelines/ukb_ppp', Status('ukb_ppp', Phase.TEST))]))
    member   phase
    ukb_ppp  test
    """
    rows = [['member', 'phase'], *sorted([m.status.member, str(m.status.phase)] for m in found)]
    width = max(len(row[0]) for row in rows)
    return '\n'.join(f'{row[0].ljust(width)}  {row[1]}' for row in rows)


def _structure(repo: Path, folder: Path, status: Status) -> list[str]:
    """Problems with a member's status against its folder and its DAG folder."""
    problems = []
    if status.member != folder.name:
        problems.append(f'{STATUS_FILE} names the member {status.member}, not {folder.name}, its folder')
    if status.phase.built and not (folder / MAKEFILE).exists():
        problems.append(f'phase {status.phase} needs a {MAKEFILE} with the targets dev, test and lint')
    if status.phase.runs and not (repo / DAGS / folder.name).is_dir():
        problems.append(f'phase {status.phase} needs the staging DAG {DAGS}/{folder.name}')
    return problems


def _move_from(git: Git, repo: Path, member: Member, base: str) -> list[str]:
    """Problems with a member's phase as a move from its phase at `base`."""
    shown = git(repo, 'show', f'{base}:{member.path}/{STATUS_FILE}')
    new = member.status.phase
    if shown.returncode != 0:
        return [] if new is Phase.DUE_DILIGENCE else [f'is new at {base}, so it starts at {Phase.DUE_DILIGENCE}']
    try:
        old = Status.from_toml(shown.stdout).phase
    except InvalidStatusError:
        return []
    if old == new or old.reaches(new):
        return []
    return [f'moves from {old} to {new} since {base}: {_rule(old)}']


def _rule(phase: Phase) -> str:
    """The moves allowed from `phase`, in words.

    >>> _rule(Phase.DEVELOPMENT)
    'a member moves one phase forward per PR, to test'
    """
    if phase is Phase.PROD:
        return 'from prod a member returns to an earlier phase'
    forward = f'a member moves one phase forward per PR, to {list(Phase)[list(Phase).index(phase) + 1]}'
    return f'{forward}, or back to development' if phase is Phase.TEST else forward


def _move(entry: Any) -> Move:
    """The move in a history `entry`.

    >>> _move({'phase': 'test', 'merged': dt.date(2026, 12, 11)}).pr is None
    True
    """
    if not isinstance(entry, dict):
        raise InvalidTableError('each history entry must be a table')
    keys(entry, required={'phase', 'merged'}, optional={'pr'})
    return Move(
        choice(entry['phase'], Phase, 'phase'),
        positive_integer(entry['pr'], 'history pr') if 'pr' in entry else None,
        date(entry['merged'], 'history merged'),
    )
