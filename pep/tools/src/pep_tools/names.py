"""The name of a pep, in each spelling the repository uses.

A pep has one snake_case name, its folder under `pep/pipelines/`, its docs folder and its
DAG folder. Its distribution and release tags use the kebab-case spelling.

>>> PepName('ukb_ppp').distribution
'pep-ukb-ppp'
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PepName:
    """The name of a pep, e.g. `ukb_ppp`.

    >>> PepName('ukb_ppp').is_release_tag('pep-ukb-ppp@v2026.12.10.1')
    True
    """

    folder: str
    """The snake_case name: folder, docs folder and DAG folder, e.g. `ukb_ppp`."""

    @property
    def distribution(self) -> str:
        """The distribution name, e.g. `pep-ukb-ppp`, which also prefixes its release tags."""
        return 'pep-' + self.folder.replace('_', '-')

    def is_release_tag(self, tag: str) -> bool:
        """Whether `tag` is a release tag of this pep, `<distribution>@v<date>[.<n>]`.

        >>> PepName('ukb_ppp').is_release_tag('pep-ukb-ppp@v0.0.0.dev1.feat.abc1234')
        False
        """
        return re.fullmatch(rf'{re.escape(self.distribution)}@v\d{{4}}\.\d{{1,2}}\.\d{{1,2}}(\.\d+)?', tag) is not None
