"""How runs and releases are named: the run a model comes from, and the versions a release takes."""

from __future__ import annotations

import re
from collections.abc import Iterable


def run_name(source: str) -> str:
    """The run's last two path segments, which name it in a card and a commit message.

    >>> run_name('gs://open-targets-pipeline-runs/do/platform-2612-3/')
    'do/platform-2612-3'
    """
    return '/'.join(source.rstrip('/').rsplit('/', 2)[-2:])


def release_pattern(release: str) -> re.Pattern[str]:
    """The tags and branches of a release: `26.12`, `26.12.1`, ...; never `26.1` or `26.120` for `26.12`.

    >>> [ref for ref in ('26.12', '26.12.3', '26.1', '26.120', '26.12-rc') if release_pattern('26.12').fullmatch(ref)]
    ['26.12', '26.12.3']
    """
    return re.compile(rf'^{re.escape(release)}(?:\.(?P<patch>\d+))?$')


def next_version(release: str, refs: Iterable[str]) -> str:
    """`release` when no ref of the release exists, else `release.<highest patch + 1>`.

    >>> next_version('26.12', ['26.09', '26.1'])
    '26.12'
    >>> next_version('26.12', ['26.12', '26.12.3', '26.120'])
    '26.12.4'
    """
    pattern = release_pattern(release)
    patches = [int(m['patch'] or 0) for ref in refs if (m := pattern.fullmatch(ref))]
    return f'{release}.{max(patches) + 1}' if patches else release
