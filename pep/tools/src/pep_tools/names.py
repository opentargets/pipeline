"""The name of a pep, in each spelling the repository uses.

A pep has one snake_case name, its folder under `pep/pipelines/`, its docs folder and its
DAG folder. Its distribution and release tags use the kebab-case spelling.

>>> PepName.of('ukb_ppp').distribution
'pep-ukb-ppp'
"""

import datetime as dt
import re
from dataclasses import dataclass
from typing import Self

from pep_tools.errors import InvalidPepNameError

SNAKE_CASE = re.compile(r'[a-z][a-z0-9]*(_[a-z0-9]+)*')
"""A snake_case name: lowercase words of letters and digits joined by single underscores."""
RESERVED = frozenset({'tools'})
"""Names whose distribution, `pep-<kebab-name>`, is another package: `pep-tools`."""
MAX_LENGTH = 40
"""The longest pep name: it is also a DAG id, kept short enough for resource names and labels."""
DATE_VERSION = re.compile(r'(?P<year>\d{4})\.(?P<month>[1-9]\d?)\.(?P<day>[1-9]\d?)(\.[1-9]\d*)?')
"""A date version as CI writes it, `2026.12.9`, with `.1`, `.2` for later releases the same day."""


@dataclass(frozen=True)
class PepName:
    """The name of a pep, e.g. `ukb_ppp`.

    >>> PepName.of('ukb_ppp').is_release_tag('pep-ukb-ppp@v2026.12.10.1')
    True
    """

    folder: str
    """The snake_case name: folder, docs folder and DAG folder, e.g. `ukb_ppp`."""

    @classmethod
    def of(cls, name: str) -> Self:
        """The name `name`, if it is snake_case.

        >>> PepName.of('UkbPpp')  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        pep_tools.errors.InvalidPepNameError: 'UkbPpp' is not a snake_case name, e.g. ukb_ppp
        """
        if not SNAKE_CASE.fullmatch(name):
            raise InvalidPepNameError(f'{name!r} is not a snake_case name, e.g. ukb_ppp')
        if name in RESERVED:
            raise InvalidPepNameError(f'{name!r} is reserved: pep-{name} is the name of another package')
        if len(name) > MAX_LENGTH:
            raise InvalidPepNameError(f'{name!r} is longer than {MAX_LENGTH} characters')
        return cls(name)

    @property
    def distribution(self) -> str:
        """The distribution name, which also prefixes the release tags.

        >>> PepName.of('ukb_ppp').distribution
        'pep-ukb-ppp'
        """
        return 'pep-' + self.folder.replace('_', '-')

    @property
    def module(self) -> str:
        """The import package.

        >>> PepName.of('ukb_ppp').module
        'pep_ukb_ppp'
        """
        return f'pep_{self.folder}'

    def is_release_tag(self, tag: str) -> bool:
        """Whether `tag` is a release tag of this pep, `<distribution>@v<date version>`.

        >>> name = PepName.of('ukb_ppp')
        >>> name.is_release_tag('pep-ukb-ppp@v2026.12.9'), name.is_release_tag('pep-ukb-ppp@v2026.12.09')
        (True, False)
        >>> name.is_release_tag('pep-ukb-ppp@v2026.13.1'), name.is_release_tag('pep-ukb-ppp@v0.0.0.dev1')
        (False, False)
        """
        prefix, _, version = tag.partition('@v')
        if prefix != self.distribution or not (found := DATE_VERSION.fullmatch(version)):
            return False
        try:
            dt.date(int(found['year']), int(found['month']), int(found['day']))
        except ValueError:
            return False
        return True
