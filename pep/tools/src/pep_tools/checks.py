"""The outcome of a check over the files of the repository.

>>> CheckResult(valid=2, problems=()).ok
True
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckResult:
    """How many files a check found valid, and the problems found.

    >>> CheckResult(valid=0, problems=('pep/docs/ukb_ppp/status.toml: missing key phase',)).ok
    False
    """

    valid: int
    """Number of files that are valid on their own."""
    problems: tuple[str, ...]
    """Problems as `<path>: <message>`."""

    @property
    def ok(self) -> bool:
        """Whether no problem was found."""
        return not self.problems
