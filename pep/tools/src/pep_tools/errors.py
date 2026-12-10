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


class InvalidStatusError(PepToolsError):
    """A status file that breaks the rules of the ingestion process.

    >>> raise InvalidStatusError('history moves from approved to production')
    Traceback (most recent call last):
    pep_tools.errors.InvalidStatusError: history moves from approved to production
    """
