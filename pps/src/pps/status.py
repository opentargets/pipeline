"""Datasource status files: `pps status [check [--base <rev>]]`.

Each datasource has one file, `docs/sources/<name>/status.yaml` of the workspace:

    source: gwas_catalog
    kind: incremental            # or one-time
    phase: developing
    member: pps-gwas-catalog     # or null
    dag: gwas_catalog            # DAG folder name, or null
    pin: null                    # member version run in production, or null
    history:
      - {phase: approved, pr: 312, merged: 2026-12-10}
      - {phase: developing, pr: 318, merged: 2026-12-14}

A datasource starts in `verifying` with no history. Each merged approval PR appends one
entry moving the phase one step forward, in the order of `PHASES`; a one-time source can
then move from `integrated` to `frozen`. From `production` on, `pin` is the `pps_version`
of the `prod` environment of the DAG's `config.yaml`.

`pps status check --base <rev>` also compares each file with its version at `<rev>`: the
history only grows, by one entry at most; a file is never removed or renamed. A new file
starts at `verifying` with no history (a scaffold-only PR), or with the one entry
`approved` (the verify PR, approved by its own merge).
"""

import argparse
import datetime as dt
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from pps.workspace import DOCS, ROOT, SOURCES, canonical_name, members

STATUS_FILE = 'status.yaml'

DAGS = 'orchestration/src/orchestration/dags'

"""Folder of the DAG folders, relative to the repository root."""

PIN_ENVIRONMENT = 'prod'

PIN_KEY = 'pps_version'

COLUMNS = ('source', 'kind', 'phase', 'member', 'dag', 'pin')

Git = Callable[..., subprocess.CompletedProcess[str]]
"""Runs git in a folder: `git(repo, *args)`."""


class Kind(StrEnum):
    """Kind of a datasource: ingested once, or ingested again as the source grows."""

    ONE_TIME = 'one-time'
    INCREMENTAL = 'incremental'


class Phase(StrEnum):
    """Phase of a datasource in the ingestion process, in order."""

    VERIFYING = 'verifying'
    APPROVED = 'approved'
    DEVELOPING = 'developing'
    TESTED = 'tested'
    PRODUCTION = 'production'
    INTEGRATED = 'integrated'
    FROZEN = 'frozen'


PHASES = tuple(Phase)

"""Phases in order; `frozen` only for a one-time source."""

PINNED = frozenset({Phase.PRODUCTION, Phase.INTEGRATED, Phase.FROZEN})

"""Phases in which the member runs in production at `pin`."""

MODEL_CONFIG = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

"""Config of every model here: frozen, closed, with field docstrings as descriptions."""


class Approval(BaseModel):
    """An approval PR in the history of a datasource.

    >>> Approval(phase='approved', pr=512, merged='2026-12-10').pr
    512
    """

    model_config = MODEL_CONFIG

    phase: Phase
    """The phase the approval PR moved the datasource to."""
    pr: Annotated[int, Field(gt=0)]
    """Number of the approval PR."""
    merged: dt.date
    """Day the approval PR was merged."""


class Status(BaseModel):
    """The status file of a datasource: its kind, phase, member, DAG and pin.

    >>> Status(source='psychad', kind='one-time', phase='verifying').phase
    <Phase.VERIFYING: 'verifying'>
    """

    model_config = MODEL_CONFIG

    source: str
    """Name of the datasource, its folder under `pps/docs/sources/`."""
    kind: Kind
    """One-time or incremental."""
    phase: Phase
    """Phase the last approval PR reached; `verifying` before the first one."""
    member: Annotated[str, Field(pattern=r'^pps(-[a-z0-9]+)+$')] | None = None
    """Distribution name of the member, e.g. `pps-gwas-catalog`."""
    dag: str | None = None
    """Name of the datasource's DAG folder."""
    pin: str | None = None
    """Member version that production runs."""
    history: list[Approval] = []
    """Approval PRs, in the order they were merged."""

    @model_validator(mode='after')
    def _consistent(self) -> Self:
        """Require a history that moves one phase at a time, ends at `phase`, and is merged in order."""
        if self.kind != Kind.ONE_TIME and Phase.FROZEN in {self.phase, *(a.phase for a in self.history)}:
            raise ValueError('only a one-time source can be frozen')
        for previous, current in pairwise([Phase.VERIFYING, *(a.phase for a in self.history)]):
            step = PHASES.index(current) - PHASES.index(previous)
            if step != 1:
                raise ValueError(f'history {"skips" if step > 1 else "moves back"} from {previous} to {current}')
        if (reached := self.history[-1].phase if self.history else Phase.VERIFYING) != self.phase:
            raise ValueError(f'phase {self.phase} differs from {reached}, the phase the history reaches')
        for previous, current in pairwise(self.history):
            if current.merged < previous.merged:
                raise ValueError(f'the approval of {current.phase} is merged before that of {previous.phase}')
        if self.phase in PINNED and (missing := [f for f in ('member', 'dag', 'pin') if getattr(self, f) is None]):
            raise ValueError(f'phase {self.phase} needs {", ".join(missing)}')
        return self


@dataclass(frozen=True)
class Datasource:
    """A datasource's status, read from its status file."""

    path: Path
    """Of the status file, relative to the repository root."""
    status: Status


def load(root: Path = ROOT) -> tuple[list[Datasource], list[str]]:
    """Every valid status file under the workspace `root`, and the problems as `<path>: <message>`."""
    repo = root.parent
    found: list[Datasource] = []
    problems: list[str] = []
    for path in sorted(root.glob(f'{DOCS}/{SOURCES}/*/{STATUS_FILE}')):
        relative = path.relative_to(repo)
        try:
            status, errors = _validate(yaml.safe_load(path.read_text()))
        except yaml.YAMLError as e:
            status, errors = None, [f'not valid YAML: {e}'.replace('\n', ' ')]
        problems.extend(f'{relative}: {error}' for error in errors)
        if status:
            found.append(Datasource(relative, status))
    return found, problems


def check(root: Path = ROOT, base: str | None = None, git: Git | None = None) -> list[str]:
    """Problems with the status files under the workspace `root`, as `<path>: <message>`.

    With `base`, a git revision, each file is also compared with its version there: a file
    there is never removed or renamed, and a file new since then starts at `verifying`, or
    at `approved` by its own PR. `git` runs git in a folder; the default runs it for real.
    """
    git = git or _git
    repo = root.parent
    if base is not None and git(repo, 'rev-parse', '--verify', '--quiet', f'{base}^{{commit}}').returncode != 0:
        return [f'base revision {base} not found']
    datasources, problems = load(root)
    packages = {m.package for m in members(root) if m.name} if datasources else set()
    base_paths = _base_paths(git, repo, root, base) if base is not None else set()
    for datasource in datasources:
        found = _references(root, datasource, packages)
        if base is not None:
            found += _against_base(git, repo, datasource, base, base_paths)
        problems.extend(f'{datasource.path}: {p}' for p in found)
    problems.extend(
        f'{path}: exists at {base} but is gone: a status file is never removed'
        for path in sorted(base_paths)
        if not (repo / path).exists()
    )
    return problems


def summary(root: Path = ROOT) -> str:
    """A table of every valid status file: source, kind, phase, member, DAG and pin."""
    datasources = sorted(load(root)[0], key=lambda d: d.status.source)
    rows = [list(COLUMNS), *([str(getattr(d.status, c) or '-') for c in COLUMNS] for d in datasources)]
    widths = [max(len(row[i]) for row in rows) for i in range(len(COLUMNS))]
    return '\n'.join('  '.join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip() for row in rows)


def main(argv: list[str]) -> int:
    """Run `pps status`, the summary, or `pps status check [--base <rev>]`."""
    parser = argparse.ArgumentParser(prog='pps status', description='Summarise or check the datasource status files.')
    parser.add_argument('--root', type=Path, default=ROOT, help='pps workspace folder (default: %(default)s)')
    commands = parser.add_subparsers(dest='command')
    check_parser = commands.add_parser('check', help='validate every status file')
    check_parser.add_argument('--base', help='git revision to compare with, e.g. the PR base')
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.command == 'check':
        problems = check(root, args.base)
        if not problems:
            print(f'{len(load(root)[0])} status file(s) valid')  # noqa: T201
    else:
        print(summary(root))  # noqa: T201
        problems = load(root)[1]
    for problem in problems:
        print(problem, file=sys.stderr)  # noqa: T201
    return 1 if problems else 0


def _validate(data: Any) -> tuple[Status | None, list[str]]:
    """The status in `data`, or None, with the problems found."""
    if not isinstance(data, dict):
        return None, ['the status must be a mapping']
    try:
        return Status.model_validate(data), []
    except ValidationError as e:
        return None, [f'{".".join(map(str, err["loc"])) or "status"}: {err["msg"]}' for err in e.errors()]


def _prod_pin(config: Path) -> str | None:
    """The `pps_version` of the prod environment of a DAG `config.yaml`."""
    raw = yaml.safe_load(config.read_text()) or {}
    environment = (raw.get('environments') or {}).get(PIN_ENVIRONMENT) or {}
    pin = (environment.get('scratchpad') or {}).get(PIN_KEY)
    return None if pin is None else str(pin)


def _references(root: Path, datasource: Datasource, packages: set[str]) -> list[str]:
    """Problems with the folder, member, DAG and pin a status names."""
    status, problems = datasource.status, []
    folder = datasource.path.parent.name
    if status.source != folder:
        problems.append(f'source {status.source} does not match the folder {folder}')
    if status.member is not None and canonical_name(status.member) not in packages:
        problems.append(f'member {status.member} is not a workspace member')
    if status.dag is None:
        return problems
    dag_dir = root.parent / DAGS / status.dag
    if not dag_dir.is_dir():
        problems.append(f'dag {status.dag} has no folder {DAGS}/{status.dag}')
    elif status.phase in PINNED:
        config = dag_dir / 'config.yaml'
        try:
            prod_pin = _prod_pin(config) if config.exists() else None
        except (yaml.YAMLError, AttributeError) as e:
            prod_pin = f'unreadable ({type(e).__name__})'
        if prod_pin != status.pin:
            config_path = f'{DAGS}/{status.dag}/config.yaml'
            where = f'the {PIN_ENVIRONMENT} {PIN_KEY} of {config_path}'
            problems.append(f'pin {status.pin} differs from {prod_pin}, {where}')
    return problems


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run `git` in `repo`, returning its result without raising on a failure."""
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=False)


def _base_paths(git: Git, repo: Path, root: Path, base: str) -> set[str]:
    """The status files at `base`, relative to the repository root."""
    folder = f'{root.name}/{DOCS}/{SOURCES}/'
    listed = git(repo, 'ls-tree', '-r', '--name-only', base, '--', folder).stdout.splitlines()
    return {p for p in listed if Path(p).parent.parent.as_posix() == folder.rstrip('/') and Path(p).name == STATUS_FILE}


def _against_base(git: Git, repo: Path, datasource: Datasource, base: str, base_paths: set[str]) -> list[str]:
    """Problems with a status compared with its version at `base`; none for a file unreadable there."""
    new = datasource.status
    if datasource.path.as_posix() not in base_paths:
        if [a.phase for a in new.history] not in ([], [Phase.APPROVED]):
            return [f'is new since {base}, so it starts at verifying with no history, or at approved by its own PR']
        return []
    shown = git(repo, 'show', f'{base}:{datasource.path.as_posix()}')
    if shown.returncode != 0:
        return []
    try:
        old, _ = _validate(yaml.safe_load(shown.stdout))
    except yaml.YAMLError:
        old = None
    if old is None:
        return []
    if new.history[: len(old.history)] != old.history:
        return [f'rewrites history entries merged at {base}: the history only grows']
    if len(new.history) - len(old.history) > 1:
        return [f'phase moves from {old.phase} to {new.phase} since {base}, more than one step']
    return []
