"""Errors of pep-tools: one class per failure, all under `PepToolsError`.

The command line catches `PepToolsError` and reports its message; every other exception
is a bug.

>>> issubclass(InvalidStatusError, PepToolsError)
True
"""


class PepToolsError(Exception):
    """A failure of pep-tools that its command line reports as a message.

    >>> str(PepToolsError('pep-tools failed'))
    'pep-tools failed'
    """


class InvalidTableError(PepToolsError):
    """A TOML table with a missing or unknown key, or a value of the wrong type.

    >>> raise InvalidTableError('unknown key kind')
    Traceback (most recent call last):
    pep_tools.errors.InvalidTableError: unknown key kind
    """


class InvalidStatusError(PepToolsError):
    """A status file that breaks the rules of the ingestion process.

    >>> raise InvalidStatusError('history moves from approved to production')
    Traceback (most recent call last):
    pep_tools.errors.InvalidStatusError: history moves from approved to production
    """


class InvalidPepNameError(PepToolsError):
    """A pep name that is not snake_case.

    >>> raise InvalidPepNameError("'UkbPpp' is not a snake_case name, e.g. ukb_ppp")
    Traceback (most recent call last):
    pep_tools.errors.InvalidPepNameError: 'UkbPpp' is not a snake_case name, e.g. ukb_ppp
    """


class RepositoryError(PepToolsError):
    """A repository that pep-tools cannot read: a missing folder, or a failed git command.

    >>> raise RepositoryError('/tmp/x is not a git repository')
    Traceback (most recent call last):
    pep_tools.errors.RepositoryError: /tmp/x is not a git repository
    """


class PepExistsError(PepToolsError):
    """A pep whose folder already exists.

    >>> raise PepExistsError('pep/pipelines/ukb_ppp exists')
    Traceback (most recent call last):
    pep_tools.errors.PepExistsError: pep/pipelines/ukb_ppp exists
    """


class LockError(PepToolsError):
    """A lock of a new pep that failed.

    >>> raise LockError('uv lock failed in pep/pipelines/ukb_ppp: No solution found')
    Traceback (most recent call last):
    pep_tools.errors.LockError: uv lock failed in pep/pipelines/ukb_ppp: No solution found
    """


class NoReleaseError(PepToolsError):
    """A package with no release tag in the repository.

    >>> raise NoReleaseError('no pts release tag pts@v<version> in the repository: fetch the tags')
    Traceback (most recent call last):
    pep_tools.errors.NoReleaseError: no pts release tag pts@v<version> in the repository: fetch the tags
    """


class InvalidExpectationsError(PepToolsError):
    """A pep document whose core section is missing or malformed.

    >>> raise InvalidExpectationsError('pep/AGENTS.md has no ## Core section')
    Traceback (most recent call last):
    pep_tools.errors.InvalidExpectationsError: pep/AGENTS.md has no ## Core section
    """


class PepNotFoundError(PepToolsError):
    """A pep with no status file or docs folder in the repository.

    >>> raise PepNotFoundError('member finngen has no status file pep/pipelines/finngen/status.toml')
    Traceback (most recent call last):
    pep_tools.errors.PepNotFoundError: member finngen has no status file pep/pipelines/finngen/status.toml
    """


class ReleaseError(PepToolsError):
    """A member release that cannot be cut, or a tag that cannot be pushed.

    >>> raise ReleaseError('pep-ukb-ppp@v2026.12.11 tags 1a2b3c4, where ukb_ppp is at test')
    Traceback (most recent call last):
    pep_tools.errors.ReleaseError: pep-ukb-ppp@v2026.12.11 tags 1a2b3c4, where ukb_ppp is at test
    """
