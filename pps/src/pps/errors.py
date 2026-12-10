"""Errors of pps: one class per failure, all under `PpsError`.

A command line entry point catches `PpsError` and reports its message; every other
exception is a bug.

>>> issubclass(UnknownStepError, PpsError)
True
"""


class PpsError(Exception):
    """A failure of pps that its command line reports as a message.

    >>> str(PpsError('pps failed'))
    'pps failed'
    """


class InvalidStepError(PpsError):
    """A step reference that resolves to no step function.

    >>> raise InvalidStepError("invalid step reference 'smoke': expected <member>.<function>")
    Traceback (most recent call last):
    pps.errors.InvalidStepError: invalid step reference 'smoke': expected <member>.<function>
    """


class UnknownEnvironmentError(PpsError):
    """An environment that a DAG folder's `config.yaml` does not define.

    >>> raise UnknownEnvironmentError("environment staging is not in config.yaml: ['prod', 'test']")
    Traceback (most recent call last):
    pps.errors.UnknownEnvironmentError: environment staging is not in config.yaml: ['prod', 'test']
    """


class UnknownStepError(PpsError):
    """A step that a DAG folder's `pps.yaml` does not define.

    >>> raise UnknownStepError("step smoke_again is not in pps.yaml: ['smoke']")
    Traceback (most recent call last):
    pps.errors.UnknownStepError: step smoke_again is not in pps.yaml: ['smoke']
    """


class NotAMemberError(PpsError):
    """A package that is not a member of the pps workspace.

    >>> raise NotAMemberError('pps-gwas-catalog is not a workspace member in pps/sources')
    Traceback (most recent call last):
    pps.errors.NotAMemberError: pps-gwas-catalog is not a workspace member in pps/sources
    """


class InvalidDecisionRecordsError(PpsError):
    """Decision records that fail their checks; the message lists every problem.

    >>> raise InvalidDecisionRecordsError('pps/docs/decisions/0001-x.md: missing section "## Context"')
    Traceback (most recent call last):
    pps.errors.InvalidDecisionRecordsError: pps/docs/decisions/0001-x.md: missing section "## Context"
    """


class OutsideRepositoryError(PpsError):
    """A path given to a tool that lies outside the repository.

    >>> raise OutsideRepositoryError('/tmp/x is outside the repository /work/pipeline')
    Traceback (most recent call last):
    pps.errors.OutsideRepositoryError: /tmp/x is outside the repository /work/pipeline
    """


class InvalidMemberNameError(PpsError):
    """A member name that is not snake_case.

    >>> raise InvalidMemberNameError("'GwasCatalog' is not a snake_case name, e.g. gwas_catalog")
    Traceback (most recent call last):
    pps.errors.InvalidMemberNameError: 'GwasCatalog' is not a snake_case name, e.g. gwas_catalog
    """


class MemberExistsError(PpsError):
    """A member, or the docs of a datasource, that already exists.

    >>> raise MemberExistsError('pps/sources/decode exists')
    Traceback (most recent call last):
    pps.errors.MemberExistsError: pps/sources/decode exists
    """


class NoUvPinError(PpsError):
    """A workspace Dockerfile that pins no uv image.

    >>> raise NoUvPinError('pps/Dockerfile names no ghcr.io/astral-sh/uv image to pin uv')
    Traceback (most recent call last):
    pps.errors.NoUvPinError: pps/Dockerfile names no ghcr.io/astral-sh/uv image to pin uv
    """


class RelockError(PpsError):
    """A relock of the workspace that failed.

    >>> raise RelockError('`uv lock` failed in pps: No solution found')
    Traceback (most recent call last):
    pps.errors.RelockError: `uv lock` failed in pps: No solution found
    """
