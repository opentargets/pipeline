"""Errors of pps-spark, under the pps base error.

>>> from pps.errors import PpsError
>>> issubclass(MissingEnvironmentVariableError, PpsError)
True
"""

from pps.errors import PpsError


class PpsSparkError(PpsError):
    """A failure of pps-spark.

    >>> str(PpsSparkError('pps-spark failed'))
    'pps-spark failed'
    """


class InvalidSessionSettingsError(PpsSparkError):
    """Session settings of a pyspark task that `Session` does not accept.

    >>> raise InvalidSessionSettingsError("invalid session settings {'write_mod': 'overwrite'}")
    Traceback (most recent call last):
    pps_spark.errors.InvalidSessionSettingsError: invalid session settings {'write_mod': 'overwrite'}
    """


class MissingEnvironmentVariableError(PpsSparkError):
    """An environment variable a connector needs that is not set.

    >>> raise MissingEnvironmentVariableError('AWS_ACCESS_KEY_ID environment variable is not set.')
    Traceback (most recent call last):
    pps_spark.errors.MissingEnvironmentVariableError: AWS_ACCESS_KEY_ID environment variable is not set.
    """


class InvalidEndpointError(PpsSparkError):
    """An S3 endpoint that is not `host[:port]` or `https://host[:port]`.

    >>> raise InvalidEndpointError("AWS_ENDPOINT_URL 'ftp://x' must be 'host[:port]' or 'https://host[:port]'.")
    Traceback (most recent call last):
    pps_spark.errors.InvalidEndpointError: AWS_ENDPOINT_URL 'ftp://x' must be 'host[:port]' or 'https://host[:port]'.
    """
