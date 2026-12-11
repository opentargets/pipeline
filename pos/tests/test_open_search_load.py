"""load_index creates an index with refresh off, loads its files, then restores refresh; the task finds the files."""

import json
import time
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from loguru import logger
from opensearchpy import ConnectionError as TransportConnectionError
from opensearchpy import RequestError
from opensearchpy.serializer import JSONSerializer

from pos import opensearch_load
from pos.opensearch_indices import CROISSANT, METADATA, indices
from pos.opensearch_load import THREAD_COUNT, OpenSearchLoadError, create_body, load_index, refresh_interval
from pos.tasks.open_search_load import OpenSearchLoad, OpenSearchLoadSpec

ROOT = Path(__file__).parents[1]
SEARCH_DISEASE = indices()['search_disease']


class FakeIndices:
    def __init__(self, requests: list, create_error: Exception | None) -> None:
        self.requests = requests
        self.create_error = create_error

    def create(self, index, body):
        if self.create_error:
            raise self.create_error
        self.requests.append(('create', index, body))

    def put_settings(self, index, body):
        self.requests.append(('put_settings', index, body))

    def refresh(self, index):
        self.requests.append(('refresh', index))


class FakeClient:
    """Records the requests of a load; `bulk` fails every document when `bulk_status` is not 201."""

    def __init__(self, create_error: Exception | None = None, bulk_status: int = 201) -> None:
        self.requests: list = []
        self.indices = FakeIndices(self.requests, create_error)
        self.transport = SimpleNamespace(serializer=JSONSerializer())
        self.bulk_status = bulk_status

    def bulk(self, body, index):
        # a document keeps its file's newline, so the body has blank lines
        lines = [line for line in body.split('\n') if line]
        actions, sources = [json.loads(a) for a in lines[::2]], [json.loads(s) for s in lines[1::2]]
        self.requests.append(('bulk', index, actions, sources))
        error = {} if self.bulk_status == 201 else {'error': 'x'}
        items = [{'index': {'status': self.bulk_status, **error}} for _ in actions]
        return {'errors': self.bulk_status != 201, 'items': items}


@pytest.fixture
def files(tmp_path):
    (tmp_path / 'part-0.json').write_text('{"id": "a"}\n{"id": "b"}\n')
    (tmp_path / 'part-1.json').write_text('{"id": "c"}\n')
    return [tmp_path / 'part-0.json', tmp_path / 'part-1.json']


@pytest.fixture(autouse=True)
def _in_pos(monkeypatch):
    monkeypatch.chdir(ROOT)


def test_load_creates_with_refresh_off_loads_then_restores_and_refreshes(files):
    client = FakeClient()
    load_index(client, SEARCH_DISEASE, 'platform2612', files)
    name = 'platform2612_search_disease'
    create, bulk, put, refresh = client.requests
    mappings = json.loads((ROOT / 'config' / 'opensearch' / 'search.json').read_text())
    assert create[:2] == ('create', name)
    assert create[2]['settings']['index']['refresh_interval'] == -1
    assert create[2]['mappings'] == mappings['mappings']
    assert bulk == ('bulk', name, [{'index': {}}] * 3, [{'id': 'a'}, {'id': 'b'}, {'id': 'c'}])
    # search.json sets no refresh_interval: null resets it to the server default
    assert put == ('put_settings', name, {'index': {'refresh_interval': None}})
    assert refresh == ('refresh', name)


def test_croissant_has_one_fixed_document_id(files):
    client = FakeClient()
    load_index(client, CROISSANT, 'ppp2612', files)
    (bulk,) = [r for r in client.requests if r[0] == 'bulk']
    assert bulk[1] == 'ppp2612_downloads'
    assert bulk[2] == [{'index': {'_id': 'croissant'}}] * 3


def test_metadata_has_one_fixed_document_id(files):
    client = FakeClient()
    load_index(client, METADATA, 'ppp2612', files)
    (bulk,) = [r for r in client.requests if r[0] == 'bulk']
    assert bulk[1] == 'ppp2612_metadata'
    assert bulk[2] == [{'index': {'_id': 'metadata'}}] * 3


def test_an_existing_index_fails_before_any_document(files):
    # a rerun into used disks would double every auto-id document
    client = FakeClient(create_error=RequestError(400, 'resource_already_exists_exception'))
    with pytest.raises(OpenSearchLoadError, match=r'platform2612_search_disease already exists.*wipe'):
        load_index(client, SEARCH_DISEASE, 'platform2612', files)
    assert client.requests == []


def test_another_create_error_raises(files):
    client = FakeClient(create_error=RequestError(400, 'mapper_parsing_exception'))
    with pytest.raises(RequestError, match='mapper_parsing_exception'):
        load_index(client, SEARCH_DISEASE, 'platform2612', files)


def test_failed_documents_fail_the_load_with_refresh_off(files):
    client = FakeClient(bulk_status=400)
    failed = (
        r'^3 documents of a bulk request failed to index into platform2612_search_disease; '
        r'the first: .*x \(HTTP 400\)$'
    )
    with pytest.raises(OpenSearchLoadError, match=failed) as raised:
        load_index(client, SEARCH_DISEASE, 'platform2612', files)
    assert [r[0] for r in client.requests] == ['create', 'bulk']
    # no BulkIndexError chained: its message holds every failed document
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_the_first_failed_bulk_request_stops_the_load(files, monkeypatch):
    # one document per request: only the failed request's document is counted, not all three
    monkeypatch.setattr(opensearch_load, 'CHUNK_SIZE', 1)
    with pytest.raises(OpenSearchLoadError, match=r'^1 documents of a bulk request failed'):
        load_index(FakeClient(bulk_status=400), SEARCH_DISEASE, 'platform2612', files)


class FailingRequestClient(FakeClient):
    """Fails every document of bulk request `failing` (1-based); the others succeed after `latency` seconds.

    `after` counts the bulk requests that started once the failed one had returned.
    """

    def __init__(self, failing: int, latency: float = 0.002) -> None:
        super().__init__()
        self.failing = failing
        self.latency = latency
        self.returned: int | None = None
        self.numbers = count(1)  # next() is atomic: one number per request across threads

    def bulk(self, body, index):
        self.bulk_status = 201
        if next(self.numbers) != self.failing:
            time.sleep(self.latency)
            return super().bulk(body, index)
        self.bulk_status = 400
        response = super().bulk(body, index)
        self.returned = len(self.bulks())
        return response

    def bulks(self) -> list:
        return [r for r in self.requests if r[0] == 'bulk']

    @property
    def after(self) -> int:
        assert self.returned is not None
        return len(self.bulks()) - self.returned


#: Requests the fake starts between a failed request's return and the load's stop flag (the helper's response
#: parsing); with no slack the bound is THREAD_COUNT - 1, the chunks other threads had already taken.
SLACK = 1


@pytest.mark.parametrize('failing', [1, 50])
def test_no_bulk_request_starts_after_a_failed_one_but_those_in_flight(tmp_path, monkeypatch, failing):
    monkeypatch.setattr(opensearch_load, 'CHUNK_SIZE', 1)
    many = tmp_path / 'part-0.json'
    many.write_text(''.join(f'{{"id": "{i}"}}\n' for i in range(400)))
    client = FailingRequestClient(failing)
    failed = (
        r'^1 documents of a bulk request failed to index into platform2612_search_disease; '
        r'the first: .*x \(HTTP 400\)$'
    )
    with pytest.raises(OpenSearchLoadError, match=failed):
        load_index(client, SEARCH_DISEASE, 'platform2612', [many])
    assert client.after <= THREAD_COUNT - 1 + SLACK
    assert len(client.bulks()) <= failing + THREAD_COUNT - 1 + SLACK
    assert [r[0] for r in client.requests if r[0] != 'bulk'] == ['create']


def test_only_the_first_failures_are_logged(files, monkeypatch):
    monkeypatch.setattr(opensearch_load, 'LOGGED_FAILURES', 2)
    logged: list[str] = []
    sink = logger.add(lambda m: logged.append(m.record['message']), level='ERROR')
    try:
        with pytest.raises(OpenSearchLoadError, match=r'^3 documents'):
            load_index(FakeClient(bulk_status=400), SEARCH_DISEASE, 'platform2612', files)
    finally:
        logger.remove(sink)
    assert len(logged) == 2
    assert all(m.startswith('failed to index a document into platform2612_search_disease: ') for m in logged)


def test_a_failed_bulk_request_names_the_index(files):
    client = FakeClient()
    client.bulk = MagicMock(side_effect=TransportConnectionError('N/A', 'refused', Exception('refused')))
    with pytest.raises(OpenSearchLoadError, match=r'bulk load into platform2612_search_disease failed: .*refused'):
        load_index(client, SEARCH_DISEASE, 'platform2612', files)


def test_no_files_creates_nothing():
    client = FakeClient()
    with pytest.raises(OpenSearchLoadError, match=r'no \.json files for index platform2612_search_disease'):
        load_index(client, SEARCH_DISEASE, 'platform2612', [])
    assert client.requests == []


def _task(dataset: str, work_path: Path | None = None) -> OpenSearchLoad:
    spec = OpenSearchLoadSpec(
        name=f'open_search_load dataset {dataset}', dataset=dataset, json_parent='release_data', prefix='platform2612'
    )
    return OpenSearchLoad(spec, MagicMock(config=MagicMock(work_path=work_path)))


@pytest.mark.parametrize(
    ('dataset', 'folder'),
    [('search_disease', 'search/search_disease'), ('croissant', 'croissant'), ('metadata', 'metadata')],
)
def test_json_files_come_from_input_dir(tmp_path, dataset, folder):
    assert _task(dataset, tmp_path)._json_dir() == tmp_path / 'release_data' / folder


def test_an_unknown_dataset_is_refused():
    with pytest.raises(OpenSearchLoadError, match='nope is not an OpenSearch index'):
        _task('nope')


def test_the_task_fails_on_no_json_before_connecting(tmp_path):
    data = tmp_path / 'release_data' / 'search' / 'search_disease'
    data.mkdir(parents=True)
    (data / 'part-0.json.crc').write_text('')
    with pytest.raises(OpenSearchLoadError, match=r'no \.json files for dataset search_disease'):
        OpenSearchLoad.run.__wrapped__(_task('search_disease', tmp_path))  # ty: ignore[missing-attribute]


@pytest.mark.parametrize(
    ('settings', 'expected'),
    [
        ({}, None),
        ({'index': {'number_of_shards': 1}}, None),
        ({'index': {'refresh_interval': '30s'}}, '30s'),
        ({'index.refresh_interval': '5s'}, '5s'),
        ({'refresh_interval': '1s'}, '1s'),
    ],
)
def test_refresh_interval_from_mappings(settings, expected):
    mappings = {'settings': settings, 'mappings': {}}
    assert refresh_interval(mappings) == expected
    body = create_body(mappings)
    assert body['settings']['index']['refresh_interval'] == -1
    assert 'index.refresh_interval' not in body['settings']
    assert 'refresh_interval' not in body['settings']
    assert refresh_interval(mappings) == expected


@pytest.mark.parametrize('mappings', sorted((ROOT / 'config' / 'opensearch').glob('*.json')), ids=lambda p: p.name)
def test_mapping_files_leave_refresh_to_the_server(mappings):
    # create_body turns refresh off for the load; the loaded index gets the default back
    assert refresh_interval(json.loads(mappings.read_text())) is None
