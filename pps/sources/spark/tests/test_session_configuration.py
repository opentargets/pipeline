"""Tests that verify SparkSession configuration for S3 and GCS connectors.

These tests mock SparkSession.Builder.getOrCreate so the JVM session is never
started and no JARs are downloaded from the internet.  They exercise
_build_config / _setup_s3_connector / _setup_gcs_connector in isolation.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest import mock
from unittest.mock import MagicMock

import pytest
from pyspark.conf import SparkConf
from pyspark.sql import SparkSession

from pps_spark.connectors import GCSAuthType, GCSConfig, S3Config
from pps_spark.session import Session

pytestmark = pytest.mark.spark

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

_S3_DICT_CONFIG: dict[str, str | int] = {
    'access_key_id': 'test-access-key',
    'secret_access_key': 'test-secret-key',
    's3_host_url': 's3.test-host.com',
    's3_host_port': 9000,
}

_S3_CONFIG_FILE = str(Path(__file__).parent / 'data_samples' / 'example_s3_config.json')

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _stop_active_spark() -> None:
    """Stop any active Spark session and clear cached references."""
    spark = SparkSession.getActiveSession()
    if spark is not None:
        spark.stop()


@pytest.fixture
def _no_spark_session() -> Generator[None, None, None]:
    """Ensure no active Spark session exists around the test."""
    _stop_active_spark()
    yield
    _stop_active_spark()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_session_no_spark(**session_kwargs: Any) -> Session:
    """Return a Session whose SparkSession was never actually started.

    SparkSession.Builder.getOrCreate is replaced with a MagicMock so the JVM
    session (and JAR downloads) are bypassed entirely.
    """
    mock_spark = MagicMock(spec=SparkSession)
    with mock.patch.object(SparkSession.Builder, 'getOrCreate', return_value=mock_spark):
        return Session(**session_kwargs)


def _conf_dict(
    session: Session,
    *,
    add_s3: bool = False,
    add_gcs: bool = False,
) -> dict[str, str]:
    """Re-invoke _build_config and return the resulting SparkConf as a plain dict.

    Calling _build_config a second time is safe: the connector setup methods
    write their parsed credentials into self._s3_configuration /
    self._gcs_configuration during __init__, so subsequent calls use those
    cached dicts rather than re-reading files or env vars.
    """
    conf = session._build_config(
        dynamic_allocation=False,
        start_hail=False,
        use_enhanced_bgzip_codec=False,
        add_s3_connector=add_s3,
        add_gcs_connector=add_gcs,
    )
    return dict(conf.getAll())


# ---------------------------------------------------------------------------
# S3 connector tests
# ---------------------------------------------------------------------------


@pytest.mark.no_shared_spark
class TestS3ConnectorConfiguration:
    """_build_config sets the correct S3A Hadoop keys when add_s3_connector=True."""

    @pytest.mark.usefixtures('_no_spark_session')
    def test_s3_connector_from_dict(self) -> None:
        """All mandatory S3A config keys are present when credentials are passed as a dict."""
        session = _create_session_no_spark(
            add_s3_connector=True,
            s3_configuration=_S3_DICT_CONFIG,
            dynamic_allocation=False,
        )
        conf = _conf_dict(session, add_s3=True)

        assert conf.get('spark.hadoop.fs.s3a.impl') == 'org.apache.hadoop.fs.s3a.S3AFileSystem'
        assert conf.get('spark.hadoop.fs.s3a.path.style.access') == 'true'
        assert conf.get('spark.hadoop.fs.s3a.connection.ssl.enabled') == 'true'
        assert conf.get('spark.hadoop.fs.s3a.endpoint') == 'https://s3.test-host.com:9000'
        assert conf.get('spark.hadoop.fs.s3a.access.key') == 'test-access-key'
        assert conf.get('spark.hadoop.fs.s3a.secret.key') == 'test-secret-key'
        assert S3Config._HADOOP_CONNECTOR_PKG in conf.get('spark.jars.packages', '')

    @pytest.mark.usefixtures('_no_spark_session')
    def test_s3_connector_from_file(self) -> None:
        """All mandatory S3A config keys are present when credentials are loaded from a JSON file."""
        session = _create_session_no_spark(
            add_s3_connector=True,
            s3_configuration_path=_S3_CONFIG_FILE,
            dynamic_allocation=False,
        )
        conf = _conf_dict(session, add_s3=True)

        # Values driven by tests/data_samples/example_s3_config.json
        assert conf.get('spark.hadoop.fs.s3a.impl') == 'org.apache.hadoop.fs.s3a.S3AFileSystem'
        assert conf.get('spark.hadoop.fs.s3a.access.key') == 'my_access_key'
        assert conf.get('spark.hadoop.fs.s3a.secret.key') == 'my_secret_access'
        assert S3Config._HADOOP_CONNECTOR_PKG in conf.get('spark.jars.packages', '')

    @pytest.mark.usefixtures('_no_spark_session')
    def test_s3_connector_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """All mandatory S3A config keys are present when credentials come from environment variables."""
        monkeypatch.setenv('AWS_ENDPOINT_URL', 'env-s3-host.com:4430')
        monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'env-access-key')
        monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'env-secret-key')

        session = _create_session_no_spark(
            add_s3_connector=True,
            dynamic_allocation=False,
        )
        conf = _conf_dict(session, add_s3=True)

        assert conf.get('spark.hadoop.fs.s3a.impl') == 'org.apache.hadoop.fs.s3a.S3AFileSystem'
        assert conf.get('spark.hadoop.fs.s3a.endpoint') == 'https://env-s3-host.com:4430'
        assert conf.get('spark.hadoop.fs.s3a.access.key') == 'env-access-key'
        assert conf.get('spark.hadoop.fs.s3a.secret.key') == 'env-secret-key'
        assert S3Config._HADOOP_CONNECTOR_PKG in conf.get('spark.jars.packages', '')


# ---------------------------------------------------------------------------
# GCS connector tests
# ---------------------------------------------------------------------------


@pytest.mark.no_shared_spark
class TestGCSConnectorConfiguration:
    """_build_config sets the correct GCS Hadoop connector keys when add_gcs_connector=True."""

    @pytest.mark.usefixtures('_no_spark_session')
    def test_gcs_compute_engine_connector(self) -> None:
        """Core GCS config keys are present with COMPUTE_ENGINE auth (the Dataproc default)."""
        session = _create_session_no_spark(
            add_gcs_connector=True,
            gcs_configuration={'project_id': 'my-gcp-project'},
            dynamic_allocation=False,
        )
        conf = _conf_dict(session, add_gcs=True)

        assert conf.get('spark.hadoop.fs.gs.impl') == 'com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem'
        assert conf.get('spark.hadoop.fs.AbstractFileSystem.gs.impl') == 'com.google.cloud.hadoop.fs.gcs.GoogleHadoopFS'
        assert conf.get('spark.hadoop.fs.gs.auth.type') == GCSAuthType.COMPUTE_ENGINE
        assert conf.get('spark.hadoop.fs.gs.project.id') == 'my-gcp-project'
        assert conf.get('spark.hadoop.fs.gs.status.parallel.enable') == 'true'
        assert conf.get('spark.hadoop.fs.gs.copy.with.rewrite.enable') == 'true'
        assert conf.get('spark.hadoop.fs.gs.glob.algorithm') == 'CONCURRENT'
        assert GCSConfig._HADOOP_CONNECTOR_JAR in conf.get('spark.jars', '')

    @pytest.mark.usefixtures('_no_spark_session')
    def test_gcs_service_account_keyfile_connector(self) -> None:
        """Optional GCS config keys are set when SERVICE_ACCOUNT_JSON_KEYFILE auth is used.

        This exercises the conditional branches in _setup_gcs_connector that only
        fire when keyfile_path, impersonation_sa, and requester-pays fields are set.
        """
        session = _create_session_no_spark(
            add_gcs_connector=True,
            gcs_configuration={
                'auth_type': GCSAuthType.SERVICE_ACCOUNT_JSON_KEYFILE,
                'keyfile_path': '/path/to/service-account.json',
                'impersonation_sa': 'target-sa@other-project.iam.gserviceaccount.com',
                'requester_pays': 'ENABLED',
                'requester_pays_project_id': 'billing-project',
            },
            dynamic_allocation=False,
        )
        conf = _conf_dict(session, add_gcs=True)

        assert conf.get('spark.hadoop.fs.gs.auth.type') == GCSAuthType.SERVICE_ACCOUNT_JSON_KEYFILE
        assert conf.get('spark.hadoop.fs.gs.auth.service.account.json.keyfile') == '/path/to/service-account.json'
        assert (
            conf.get('spark.hadoop.fs.gs.auth.impersonation.service.account')
            == 'target-sa@other-project.iam.gserviceaccount.com'
        )
        assert conf.get('spark.hadoop.fs.gs.requester.pays.mode') == 'ENABLED'
        assert conf.get('spark.hadoop.fs.gs.requester.pays.project.id') == 'billing-project'
        assert GCSConfig._HADOOP_CONNECTOR_JAR in conf.get('spark.jars', '')


def _requested_conf(**session_kwargs: Any) -> dict[str, str]:
    """Return the conf a new Session starts its SparkSession with, without starting it."""
    requested: dict[str, str] = {}
    original = SparkSession.Builder.config

    def config(builder: SparkSession.Builder, *args: Any, **kwargs: Any) -> Any:
        if isinstance(conf := kwargs.get('conf'), SparkConf):
            requested.update(conf.getAll())
        return original(builder, *args, **kwargs)

    with (
        mock.patch.object(SparkSession.Builder, 'config', config),
        mock.patch.object(SparkSession.Builder, 'getOrCreate', return_value=MagicMock(spec=SparkSession)),
    ):
        Session(dynamic_allocation=False, **session_kwargs)
    return requested


@pytest.mark.no_shared_spark
@pytest.mark.usefixtures('_no_spark_session')
class TestGCSConnectorByDefault:
    """A Session that starts its own JVM reads and writes gs:// paths; one under spark-submit uses the cluster's."""

    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in ('PYSPARK_GATEWAY_PORT', 'GCS_AUTH_TYPE', 'GCS_PROJECT_ID'):
            monkeypatch.delenv(var, raising=False)

    def test_local_session_adds_the_connector_with_application_default_credentials(self) -> None:
        conf = _requested_conf()

        assert conf.get('spark.hadoop.fs.gs.impl') == 'com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem'
        assert conf.get('spark.hadoop.fs.gs.auth.type') == GCSAuthType.APPLICATION_DEFAULT
        assert GCSConfig._HADOOP_CONNECTOR_JAR in conf.get('spark.jars', '')

    def test_local_session_keeps_the_auth_type_of_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv('GCS_AUTH_TYPE', 'COMPUTE_ENGINE')

        assert _requested_conf().get('spark.hadoop.fs.gs.auth.type') == GCSAuthType.COMPUTE_ENGINE

    def test_local_session_without_the_connector_on_request(self) -> None:
        assert 'spark.hadoop.fs.gs.impl' not in _requested_conf(add_gcs_connector=False)

    def test_spark_submit_session_uses_the_cluster_connector(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv('PYSPARK_GATEWAY_PORT', '12345')

        conf = _requested_conf()

        assert 'spark.hadoop.fs.gs.impl' not in conf
        assert GCSConfig._HADOOP_CONNECTOR_JAR not in conf.get('spark.jars', '')


def test_compare_conf_redacts_credentials() -> None:
    """Differences in credential settings are reported without their values."""
    session = Session.__new__(Session)
    session.logger = MagicMock()
    current = SparkConf(loadDefaults=False).set('spark.sql.shuffle.partitions', '1')
    requested = (
        SparkConf(loadDefaults=False)
        .set('spark.sql.shuffle.partitions', '2')
        .set('spark.hadoop.fs.s3a.access.key', 'my-access-key')
        .set('spark.hadoop.fs.s3a.secret.key', 'my-secret-key')
    )

    session._compare_conf(current=current, requested=requested)

    logged = ' '.join(str(call.args[0]) for call in session.logger.warning.call_args_list)
    assert session.logger.warning.call_count == 3
    assert "'1' but '2' was requested" in logged
    assert 'my-access-key' not in logged
    assert 'my-secret-key' not in logged
