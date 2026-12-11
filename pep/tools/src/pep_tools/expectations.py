"""The core points of the pep documents: `pep expectations [--check | --write]`.

The pep guide and the `pep-run` skill each open with a `## Core` section: a numbered list
of short sentences, each tagged with a stable id. The core points are the expectations
the pep process must meet, and each is one line `step_num:step_id:expectation_text:file`:

    4:phases:The phases are due-diligence, development, test and prod.:pep/AGENTS.md

The committed snapshot `pep/EXPECTATIONS` holds every line; a change to a core point
updates it in the same PR, so the change shows in the diff.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from pep_tools.checks import CheckResult
from pep_tools.errors import InvalidExpectationsError

DOCUMENTS = ('pep/AGENTS.md', '.agents/skills/pep-run/SKILL.md')
"""The documents whose core points are pinned, relative to the repository root."""
SNAPSHOT = 'pep/EXPECTATIONS'
"""The committed snapshot of every core point, relative to the repository root."""
CORE_HEADING = '## Core'
"""The heading of the section that holds a document's core points."""
POINT = re.compile(r'(?P<num>\d+)\.\s+(?:\[(?P<id>[a-z][a-z0-9-]*)\]\s+)?(?P<text>.+)')
"""A core point: `<num>. [<id>] <text>`."""


@dataclass(frozen=True)
class Expectation:
    """A core point of a pep document.

    >>> Expectation(4, 'phases', 'The phases are due-diligence, development.', 'pep/AGENTS.md').line
    '4:phases:The phases are due-diligence, development.:pep/AGENTS.md'
    """

    step_num: int
    """The number of the point in its document's core list."""
    step_id: str
    """The stable id of the point, e.g. `phases`."""
    text: str
    """The sentence of the point."""
    file: str
    """The document of the point, relative to the repository root."""

    @property
    def line(self) -> str:
        """The point as one line, `step_num:step_id:expectation_text:file`."""
        return f'{self.step_num}:{self.step_id}:{self.text}:{self.file}'

    @classmethod
    def parse(cls, line: str) -> Self:
        """The point of a `step_num:step_id:expectation_text:file` line, whose text may hold colons.

        >>> Expectation.parse('2:records:Records: one per call.:pep/AGENTS.md').text
        'Records: one per call.'
        """
        num, step_id, rest = line.split(':', 2)
        text, file = rest.rsplit(':', 1)
        return cls(int(num), step_id, text, file)


def extract(repo: Path) -> list[Expectation]:
    """The core points of every pep document of `repo`, by file and number.

    Raises:
        InvalidExpectationsError: If a document is missing, or its core section is missing or malformed.
    """
    points = [p for document in DOCUMENTS for p in _core_points(repo, document)]
    return sorted(points, key=lambda p: (p.file, p.step_num))


def check(repo: Path) -> CheckResult:
    """Check the core points of `repo` against its snapshot, line by line."""
    current = {p.line for p in extract(repo)}
    path = repo / SNAPSHOT
    pinned = set(path.read_text().splitlines()) if path.exists() else set()
    problems = [
        *(f'{SNAPSHOT}: core point no longer in the documents: {line}' for line in sorted(pinned - current)),
        *(f'{SNAPSHOT}: core point missing from the snapshot: {line}' for line in sorted(current - pinned)),
    ]
    return CheckResult(len(current & pinned), tuple(problems))


def write(repo: Path) -> int:
    """Write the core points of `repo` to its snapshot; return how many."""
    points = extract(repo)
    (repo / SNAPSHOT).write_text(''.join(f'{p.line}\n' for p in points))
    return len(points)


def _core_points(repo: Path, document: str) -> list[Expectation]:
    """The core points of one document, checked to be numbered from 1 with unique ids."""
    path = repo / document
    if not path.exists():
        raise InvalidExpectationsError(f'{document} is missing')
    lines = path.read_text().splitlines()
    if CORE_HEADING not in lines:
        raise InvalidExpectationsError(f'{document} has no {CORE_HEADING} section')
    section = lines[lines.index(CORE_HEADING) + 1 :]
    section = section[: next((i for i, line in enumerate(section) if line.startswith('## ')), len(section))]
    points: list[Expectation] = []
    for line in (line for line in section if line.strip()):
        if not (found := POINT.fullmatch(line.strip())):
            raise InvalidExpectationsError(f'{document}: core line {line.strip()!r} is no numbered point')
        num = int(found['num'])
        if num != len(points) + 1:
            raise InvalidExpectationsError(
                f'{document}: core point {num} follows {len(points)}; the points are numbered 1, 2, 3, …'
            )
        if not found['id']:
            raise InvalidExpectationsError(f'{document}: core point {num} has no [id]')
        if found['id'] in {p.step_id for p in points}:
            raise InvalidExpectationsError(f'{document}: core id {found["id"]} is used twice')
        points.append(Expectation(num, found['id'], found['text'].strip(), document))
    return points
