import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator

import pytest

from pos.services import opensearch
from pos.services.clickhouse import connect

# read at import: the autouse fixture below clears POS_* before each test
CLICKHOUSE_SERVER = os.environ.get('POS_TEST_CLICKHOUSE', 'localhost:8123')
REQUIRE_CLICKHOUSE = os.environ.get('POS_REQUIRE_CLICKHOUSE') == '1'
OPENSEARCH_SERVER = os.environ.get('POS_TEST_OPENSEARCH', 'localhost:9200')
REQUIRE_OPENSEARCH = os.environ.get('POS_REQUIRE_OPENSEARCH') == '1'
#: Seconds per request: a test load takes well under one; pos's own 7200 s would hold a hung CI job for hours.
OPENSEARCH_TIMEOUT_S = 60


@pytest.fixture(autouse=True)
def no_pos_environment(monkeypatch):
    """Each test starts without POS_* variables, and none it sets survive it."""
    for var in [v for v in os.environ if v.startswith('POS_')]:
        monkeypatch.delenv(var)
    yield
    # core.setup() sets POS_CONFIG_PATH outside monkeypatch; monkeypatch restores the originals after this
    for var in [v for v in os.environ if v.startswith('POS_')]:
        del os.environ[var]


@pytest.fixture
def clickhouse_server() -> tuple[str, int]:
    """(host, port) of the live test ClickHouse, as `test_serving_sql.py` finds it: skip without one, or fail
    under `POS_REQUIRE_CLICKHOUSE=1`."""
    host, port = CLICKHOUSE_SERVER.rsplit(':', 1)
    try:
        with urllib.request.urlopen(f'http://{host}:{port}/ping', timeout=2) as r:
            reachable = r.read().decode().strip() == 'Ok.'
    except OSError:
        reachable = False
    if not reachable:
        if REQUIRE_CLICKHOUSE:
            pytest.fail(f'no ClickHouse at {CLICKHOUSE_SERVER} and POS_REQUIRE_CLICKHOUSE=1')
        pytest.skip(f'no ClickHouse at {CLICKHOUSE_SERVER} (set POS_TEST_CLICKHOUSE; POS_REQUIRE_CLICKHOUSE=1 fails)')
    return host, int(port)


@pytest.fixture
def clickhouse_database(clickhouse_server):
    """A client on a fresh database of the live test ClickHouse, dropped afterwards."""
    host, port = clickhouse_server
    database = f'pos_test_{uuid.uuid4().hex}'
    admin = connect(host=host, port=port)
    admin.command(f'CREATE DATABASE {database}')
    try:
        yield connect(host=host, port=port, database=database)
    finally:
        admin.command(f'DROP DATABASE IF EXISTS {database} SYNC')


@pytest.fixture
def opensearch_server() -> tuple[str, int]:
    """(host, port) of the live test OpenSearch: skip without one, or fail under `POS_REQUIRE_OPENSEARCH=1`."""
    host, port = OPENSEARCH_SERVER.rsplit(':', 1)
    health = f'http://{host}:{port}/_cluster/health?wait_for_status=yellow&timeout=2s'
    try:
        with urllib.request.urlopen(health, timeout=5):
            reachable = True
    except urllib.error.HTTPError as e:
        # it answers, but the cluster is not yet yellow: a server to wait for or fix, not a missing one
        pytest.fail(f'OpenSearch at {OPENSEARCH_SERVER} is not healthy: HTTP {e.code} from {health}')
    except OSError:
        reachable = False
    if not reachable:
        if REQUIRE_OPENSEARCH:
            pytest.fail(f'no OpenSearch at {OPENSEARCH_SERVER} and POS_REQUIRE_OPENSEARCH=1')
        pytest.skip(f'no OpenSearch at {OPENSEARCH_SERVER} (set POS_TEST_OPENSEARCH; POS_REQUIRE_OPENSEARCH=1 fails)')
    return host, int(port)


@pytest.fixture
def opensearch_client(opensearch_server):
    """A client on the live test OpenSearch, as pos builds it, with a request timeout that fails a hung server."""
    host, port = opensearch_server
    client = opensearch.connect(host=host, port=port, timeout=OPENSEARCH_TIMEOUT_S)
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def opensearch_prefix(opensearch_client) -> Iterator[str]:
    """A release prefix unique to the test; every index under it is deleted afterwards."""
    prefix = f'pos_test_{uuid.uuid4().hex}'
    try:
        yield prefix
    finally:
        created = opensearch_client.indices.get(index=f'{prefix}_*', expand_wildcards='all', ignore_unavailable=True)
        if created:
            opensearch_client.indices.delete(index=','.join(created))
