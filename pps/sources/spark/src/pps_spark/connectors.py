"""Settings of the storage connectors a Spark session adds: Google Cloud Storage and S3.

Each settings model loads from a JSON file (`from_json`) or from the environment
(`from_env`), and names the connector artifact the session adds to Spark.

>>> GCSConfig().auth_type
<GCSAuthType.COMPUTE_ENGINE: 'COMPUTE_ENGINE'>
"""

import os
from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, SecretStr, model_validator

from pps_spark.errors import InvalidEndpointError, MissingEnvironmentVariableError

DEFAULT_ENDPOINT_URL = 'https://s3.amazonaws.com'
"""AWS S3 endpoint used when `AWS_ENDPOINT_URL` is not set."""
HTTPS_PORT = 443
"""Port of an endpoint that sets none: the S3 connector always connects over https."""


class GCSAuthType(StrEnum):
    """Authentication mechanism of the GCS connector (`fs.gs.auth.type`)."""

    APPLICATION_DEFAULT = 'APPLICATION_DEFAULT'
    COMPUTE_ENGINE = 'COMPUTE_ENGINE'
    SERVICE_ACCOUNT_JSON_KEYFILE = 'SERVICE_ACCOUNT_JSON_KEYFILE'
    UNAUTHENTICATED = 'UNAUTHENTICATED'


class GCSRequesterPaysMode(StrEnum):
    """Requester-pays billing mode of the GCS connector (`fs.gs.requester.pays.mode`)."""

    DISABLED = 'DISABLED'
    AUTO = 'AUTO'
    CUSTOM = 'CUSTOM'
    ENABLED = 'ENABLED'


class GCSConfig(BaseModel):
    """Settings of the Google Cloud Storage connector.

    The defaults use the attached service account of a Dataproc VM, with no requester pays.

    >>> GCSConfig(
    ...     impersonation_sa='target-sa@open-targets-genetics-dev.iam.gserviceaccount.com',
    ...     requester_pays=GCSRequesterPaysMode.ENABLED,
    ...     requester_pays_project_id='open-targets-genetics-dev',
    ... ).requester_pays
    <GCSRequesterPaysMode.ENABLED: 'ENABLED'>
    """

    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

    _HADOOP_CONNECTOR_JAR: ClassVar[str] = (
        'https://github.com/GoogleCloudDataproc/hadoop-connectors/releases/download/v3.1.17/gcs-connector-3.1.17-shaded.jar'
    )
    """Shaded GCS connector jar, for clusters other than Dataproc."""

    project_id: str | None = None
    """Google Cloud project: used to list and create buckets, and to bill requester pays."""

    auth_type: GCSAuthType = GCSAuthType.COMPUTE_ENGINE
    """Authentication mechanism; the default is the attached service account of a VM."""

    keyfile_path: str | None = None
    """Path of a service account JSON key, on every node; required by `SERVICE_ACCOUNT_JSON_KEYFILE`."""

    impersonation_sa: str | None = None
    """Service account impersonated for every request."""

    requester_pays: GCSRequesterPaysMode = GCSRequesterPaysMode.DISABLED
    """Requester-pays billing mode."""

    requester_pays_project_id: str | None = None
    """Project billed for requester-pays requests; `project_id` when unset."""

    requester_pays_buckets: list[str] | None = None
    """Buckets billed to the requester; required by `CUSTOM`."""

    @model_validator(mode='after')
    def _validate_conditional_fields(self) -> Self:
        """Require the key file of a key-file login and the buckets of a custom requester-pays mode."""
        if self.auth_type == GCSAuthType.SERVICE_ACCOUNT_JSON_KEYFILE and not self.keyfile_path:
            raise ValueError('keyfile_path is required when auth_type is SERVICE_ACCOUNT_JSON_KEYFILE')
        if self.requester_pays == GCSRequesterPaysMode.CUSTOM and not self.requester_pays_buckets:
            raise ValueError('requester_pays_buckets is required when requester_pays mode is CUSTOM')
        return self

    @classmethod
    def from_json(cls, path: str) -> Self:
        """Settings read from a JSON file."""
        return cls.model_validate_json(Path(path).read_text())

    @classmethod
    def from_env(cls) -> Self:
        """Settings read from the environment.

        The variables are `GCS_PROJECT_ID`, `GCS_AUTH_TYPE`, `GCS_KEYFILE_PATH`,
        `GCS_IMPERSONATION_SA`, `GCS_REQUESTER_PAYS`, `GCS_REQUESTER_PAYS_PROJECT_ID` and
        `GCS_REQUESTER_PAYS_BUCKETS` (comma-separated).

        >>> from unittest import mock
        >>> with mock.patch.dict(os.environ, {'GCS_PROJECT_ID': 'open-targets-genetics-dev'}, clear=True):
        ...     GCSConfig.from_env().project_id
        'open-targets-genetics-dev'
        """
        buckets = os.getenv('GCS_REQUESTER_PAYS_BUCKETS')
        return cls(
            project_id=os.getenv('GCS_PROJECT_ID'),
            auth_type=GCSAuthType(os.getenv('GCS_AUTH_TYPE', GCSAuthType.COMPUTE_ENGINE)),
            keyfile_path=os.getenv('GCS_KEYFILE_PATH'),
            impersonation_sa=os.getenv('GCS_IMPERSONATION_SA'),
            requester_pays=GCSRequesterPaysMode(os.getenv('GCS_REQUESTER_PAYS', GCSRequesterPaysMode.DISABLED)),
            requester_pays_project_id=os.getenv('GCS_REQUESTER_PAYS_PROJECT_ID'),
            requester_pays_buckets=buckets.split(',') if buckets else None,
        )


class S3Config(BaseModel):
    """Settings of the S3 connector, for any S3-compatible storage.

    >>> S3Config(
    ...     s3_host_url='s3.eu-west-2.amazonaws.com',
    ...     s3_host_port=443,
    ...     access_key_id='AKIAEXAMPLE',
    ...     secret_access_key='example-secret',
    ... ).s3_host_url
    's3.eu-west-2.amazonaws.com'
    """

    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

    _HADOOP_CONNECTOR_PKG: ClassVar[str] = (
        'org.apache.hadoop:hadoop-aws:3.3.6,com.amazonaws:aws-java-sdk-bundle:1.12.367'
    )
    """Maven coordinates of the S3 connector and its AWS SDK."""

    s3_host_port: int
    """Port of the S3 host."""

    s3_host_url: str
    """Host name of the S3 service."""

    access_key_id: SecretStr
    """Access key id of the S3 credentials."""

    secret_access_key: SecretStr
    """Secret access key of the S3 credentials."""

    @classmethod
    def from_json(cls, path: str) -> Self:
        """Settings read from a JSON file."""
        return cls.model_validate_json(Path(path).read_text())

    @classmethod
    def from_env(cls) -> Self:
        """Settings read from the environment.

        The variables are `AWS_ENDPOINT_URL` (`host[:port]` or `https://host[:port]`,
        default `https://s3.amazonaws.com`), `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.

        >>> from unittest import mock
        >>> env = {
        ...     'AWS_ENDPOINT_URL': 's3.example.org:9000',
        ...     'AWS_ACCESS_KEY_ID': 'key',
        ...     'AWS_SECRET_ACCESS_KEY': 'secret',
        ... }
        >>> with mock.patch.dict(os.environ, env, clear=True):
        ...     S3Config.from_env().s3_host_port
        9000
        """
        endpoint_url = os.getenv('AWS_ENDPOINT_URL', DEFAULT_ENDPOINT_URL)
        if not endpoint_url:
            raise MissingEnvironmentVariableError('AWS_ENDPOINT_URL environment variable is not set.')
        host, port = parse_endpoint_url(endpoint_url)
        access_key_id = os.getenv('AWS_ACCESS_KEY_ID')
        if access_key_id is None:
            raise MissingEnvironmentVariableError('AWS_ACCESS_KEY_ID environment variable is not set.')
        secret_access_key = os.getenv('AWS_SECRET_ACCESS_KEY')
        if secret_access_key is None:
            raise MissingEnvironmentVariableError('AWS_SECRET_ACCESS_KEY environment variable is not set.')
        return cls(
            s3_host_port=port,
            s3_host_url=host,
            access_key_id=SecretStr(access_key_id),
            secret_access_key=SecretStr(secret_access_key),
        )


def parse_endpoint_url(endpoint_url: str) -> tuple[str, int]:
    """Host and port of an S3 endpoint, `host[:port]` or `https://host[:port]`, without a path.

    The port defaults to 443, because the S3 connector always connects over https.

    >>> parse_endpoint_url('https://s3.amazonaws.com')
    ('s3.amazonaws.com', 443)
    >>> parse_endpoint_url('s3.example.org:9000')
    ('s3.example.org', 9000)
    """
    invalid = f"AWS_ENDPOINT_URL '{endpoint_url}' must be 'host[:port]' or 'https://host[:port]'"
    url = urlsplit(endpoint_url if '://' in endpoint_url else f'https://{endpoint_url}')
    if url.scheme != 'https':
        raise InvalidEndpointError(f'{invalid}: the S3 connector only connects over https.')
    if url.path not in ('', '/') or url.query or url.fragment or url.username or not url.hostname:
        raise InvalidEndpointError(f'{invalid}.')
    try:
        port = url.port
    except ValueError as e:
        raise InvalidEndpointError(f'{invalid}: the port must be an integer.') from e
    return url.hostname, port or HTTPS_PORT
