"""Status files of the peps: `pep status [check [--base <rev>]]`.

Each pep has one status file, `pep/docs/<name>/status.toml`:

    pep = "ukb_ppp"
    phase = "production"
    pin = "pep-ukb-ppp@v2026.12.10"   # the release tag prod runs, from production on

    [[history]]
    phase = "approved"
    pr = 312
    merged = 2026-12-10

A pep starts in `verifying` with no history. Each merged approval PR appends one entry
moving the phase one step forward: verifying, approved, tested, production, integrated.
A rerun starts a new cycle by moving from `integrated` back to `tested`.

`pep status check --base <rev>` also compares each file with its version at `<rev>`: the
history only grows, by one entry at most, and a file is never removed. A new file starts
at `verifying` with no history, or with the one entry `approved` of its own verify PR.
"""

from __future__ import annotations

import datetime as dt
import subprocess
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Any, Self

from pep_tools.errors import InvalidStatusError
from pep_tools.names import PepName

DOCS = 'pep/docs'
"""Folder of the docs folders of the peps, relative to the repository root."""
STATUS_FILE = 'status.toml'
"""Name of the status file in the docs folder of a pep."""
DAGS = 'orchestration/src/orchestration/dags'
"""Folder of the DAG folders, relative to the repository root."""
COLUMNS = ('pep', 'phase', 'pin')
"""Columns of the summary table."""

Git = Callable[..., subprocess.CompletedProcess[str]]
"""Runs git in a repository: `git(repo, *args)`."""


class Phase(StrEnum):
    """Phase of a pep in the ingestion process."""

    VERIFYING = 'verifying'
    APPROVED = 'approved'
    TESTED = 'tested'
    PRODUCTION = 'production'
    INTEGRATED = 'integrated'

    @property
    def successors(self) -> frozenset[Phase]:
        """The phases an approval PR can move a pep to from this phase.

        >>> sorted(Phase.INTEGRATED.successors)
        [<Phase.TESTED: 'tested'>]
        """
        match self:
            case Phase.VERIFYING:
                return frozenset({Phase.APPROVED})
            case Phase.APPROVED:
                return frozenset({Phase.TESTED})
            case Phase.TESTED:
                return frozenset({Phase.PRODUCTION})
            case Phase.PRODUCTION:
                return frozenset({Phase.INTEGRATED})
            case Phase.INTEGRATED:
                return frozenset({Phase.TESTED})

    @property
    def pinned(self) -> bool:
        """Whether prod runs the pep in this phase, at its pin.

        >>> Phase.PRODUCTION.pinned, Phase.TESTED.pinned
        (True, False)
        """
        return self in {Phase.PRODUCTION, Phase.INTEGRATED}


@dataclass(frozen=True)
class Approval:
    """An approval PR in the history of a pep.

    >>> Approval(Phase.APPROVED, pr=312, merged=dt.date(2026, 12, 10)).pr
    312
    """

    phase: Phase
    """The phase the approval PR moved the pep to."""
    pr: int
    """Number of the approval PR."""
    merged: dt.date
    """Day the approval PR was merged."""


@dataclass(frozen=True)
class Status:
    r"""The status of a pep: its phase, its production pin and the approval PRs that moved it.

    >>> Status.from_toml('pep = "ukb_ppp"\nphase = "verifying"\n').phase
    <Phase.VERIFYING: 'verifying'>
    """

    pep: str
    """Name of the pep, its folder under `pep/docs/`."""
    phase: Phase
    """Phase the last approval PR reached; `verifying` before the first one."""
    pin: str | None
    """Release tag that prod runs, e.g. `pep-ukb-ppp@v2026.12.10`."""
    history: tuple[Approval, ...]
    """Approval PRs, in the order they were merged."""

    @classmethod
    def from_toml(cls, text: str) -> Self:
        """The status in the TOML `text`, checked against the rules of the ingestion process.

        Raises:
            InvalidStatusError: If `text` is not TOML or breaks a rule; the message names the first problem.
        """
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            raise InvalidStatusError(f'not valid TOML: {e}') from e
        _keys(data, required={'pep', 'phase'}, optional={'pin', 'history'})
        history = data.get('history', [])
        if not isinstance(history, list):
            raise InvalidStatusError('history must be an array of tables')
        status = cls(
            pep=_string(data, 'pep'),
            phase=_phase(data['phase']),
            pin=_string(data, 'pin') if 'pin' in data else None,
            history=tuple(_approval(entry) for entry in history),
        )
        status._check_history()
        return status

    def _check_history(self) -> None:
        """Require a history that moves one phase at a time, in merge order, and ends at `phase`."""
        phases = [Phase.VERIFYING, *(a.phase for a in self.history)]
        for previous, current in pairwise(phases):
            if current not in previous.successors:
                raise InvalidStatusError(f'history moves from {previous} to {current}')
        for previous, current in pairwise(self.history):
            if current.merged < previous.merged:
                raise InvalidStatusError(f'the approval of {current.phase} is merged before that of {previous.phase}')
        if phases[-1] != self.phase:
            raise InvalidStatusError(f'phase {self.phase} differs from {phases[-1]}, which the history reaches')
        if self.phase.pinned and self.pin is None:
            raise InvalidStatusError(f'phase {self.phase} needs a pin, the release tag prod runs')


@dataclass(frozen=True)
class PepStatus:
    """The status of a pep, with the path of its status file."""

    path: str
    """Path of the status file, relative to the repository root."""
    status: Status
    """The status in the file."""


def load(repo: Path) -> tuple[list[PepStatus], list[str]]:
    """Every valid status file of `repo`, and the problems as `<path>: <message>`."""
    found: list[PepStatus] = []
    problems: list[str] = []
    for path in sorted(repo.glob(f'{DOCS}/*/{STATUS_FILE}')):
        relative = path.relative_to(repo).as_posix()
        try:
            found.append(PepStatus(relative, Status.from_toml(path.read_text())))
        except InvalidStatusError as e:
            problems.append(f'{relative}: {e}')
    return found, problems


def check(repo: Path, base: str | None = None, git: Git | None = None) -> list[str]:
    """Problems with the status files of `repo`, as `<path>: <message>`.

    Each status must name its folder and an existing DAG folder, and a pin must be an
    existing release tag of the pep. With `base`, a git revision, each file is also
    compared with its version there. `git` runs git; the default runs it for real.
    """
    git = git or _git
    if base is not None and git(repo, 'rev-parse', '--verify', '--quiet', f'{base}^{{commit}}').returncode != 0:
        return [f'base revision {base} not found']
    peps, problems = load(repo)
    base_paths = _base_paths(git, repo, base) if base is not None else set()
    for pep in peps:
        found = _references(git, repo, pep)
        if base is not None:
            found += _against_base(git, repo, pep, base, base_paths)
        problems.extend(f'{pep.path}: {p}' for p in found)
    problems.extend(
        f'{path}: exists at {base} but is gone: a status file is never removed'
        for path in sorted(base_paths)
        if not (repo / path).exists()
    )
    return problems


def summary(repo: Path) -> str:
    """A table of every valid status file of `repo`: pep, phase and pin."""
    peps = sorted(load(repo)[0], key=lambda p: p.status.pep)
    rows = [list(COLUMNS), *([str(getattr(p.status, c) or '-') for c in COLUMNS] for p in peps)]
    widths = [max(len(row[i]) for row in rows) for i in range(len(COLUMNS))]
    return '\n'.join('  '.join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip() for row in rows)


def _keys(table: dict[str, Any], required: set[str], optional: set[str]) -> None:
    """Require the `required` keys in `table`, and no key outside `required` and `optional`.

    >>> _keys({'pep': 'ukb_ppp'}, required={'pep', 'phase'}, optional=set())  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    pep_tools.errors.InvalidStatusError: missing key phase
    """
    if missing := sorted(required - table.keys()):
        raise InvalidStatusError(f'missing key {", ".join(missing)}')
    if unknown := sorted(table.keys() - required - optional):
        raise InvalidStatusError(f'unknown key {", ".join(unknown)}')


def _string(table: dict[str, Any], key: str) -> str:
    """The string at `key` of `table`.

    >>> _string({'pep': 'ukb_ppp'}, 'pep')
    'ukb_ppp'
    """
    if not isinstance(value := table[key], str):
        raise InvalidStatusError(f'{key} must be a string, not {value!r}')
    return value


def _phase(value: Any) -> Phase:
    """The phase named `value`.

    >>> _phase('tested')
    <Phase.TESTED: 'tested'>
    """
    try:
        return Phase(value)
    except ValueError as e:
        raise InvalidStatusError(f'phase {value} is none of {", ".join(Phase)}') from e


def _approval(entry: Any) -> Approval:
    """The approval PR in a history `entry`.

    >>> _approval({'phase': 'approved', 'pr': 312, 'merged': dt.date(2026, 12, 10)}).phase
    <Phase.APPROVED: 'approved'>
    """
    if not isinstance(entry, dict):
        raise InvalidStatusError('each history entry must be a table')
    _keys(entry, required={'phase', 'pr', 'merged'}, optional=set())
    pr, merged = entry['pr'], entry['merged']
    if type(pr) is not int or pr <= 0:
        raise InvalidStatusError(f'history pr must be a positive integer, not {pr!r}')
    if type(merged) is not dt.date:
        raise InvalidStatusError(f'history merged must be a date, e.g. 2026-12-10, not {merged!r}')
    return Approval(_phase(entry['phase']), pr, merged)


def _references(git: Git, repo: Path, pep: PepStatus) -> list[str]:
    """Problems with the folder, the DAG folder and the pin a status names."""
    status, problems = pep.status, []
    if status.pep != (folder := Path(pep.path).parent.name):
        problems.append(f'pep {status.pep} does not match the folder {folder}')
    if not (repo / DAGS / status.pep).is_dir():
        problems.append(f'pep {status.pep} has no DAG folder {DAGS}/{status.pep}')
    if status.pin is None:
        return problems
    name = PepName(status.pep)
    if not name.is_release_tag(status.pin):
        problems.append(f'pin {status.pin} is not a release tag {name.distribution}@v<date>')
    elif git(repo, 'rev-parse', '--verify', '--quiet', f'refs/tags/{status.pin}').returncode != 0:
        problems.append(f'pin {status.pin} is not a tag of the repository')
    return problems


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run `git` in `repo`, returning its result without raising on a failure."""
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=False)


def _base_paths(git: Git, repo: Path, base: str) -> set[str]:
    """The status files at `base`, relative to the repository root."""
    listed = git(repo, 'ls-tree', '-r', '--name-only', base, '--', f'{DOCS}/').stdout.splitlines()
    return {p for p in listed if Path(p).parent.parent.as_posix() == DOCS and Path(p).name == STATUS_FILE}


def _against_base(git: Git, repo: Path, pep: PepStatus, base: str, base_paths: set[str]) -> list[str]:
    """Problems with a status compared with its version at `base`; none for a file invalid there."""
    new = pep.status
    if pep.path not in base_paths:
        if [a.phase for a in new.history] not in ([], [Phase.APPROVED]):
            return [f'is new since {base}, so it starts at verifying, or at approved by its own PR']
        return []
    try:
        old = Status.from_toml(git(repo, 'show', f'{base}:{pep.path}').stdout)
    except InvalidStatusError:
        return []
    if new.history[: len(old.history)] != old.history:
        return [f'rewrites history entries merged at {base}: the history only grows']
    if len(new.history) - len(old.history) > 1:
        return [f'phase moves from {old.phase} to {new.phase} since {base}, more than one step']
    return []
