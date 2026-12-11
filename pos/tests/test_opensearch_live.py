"""Every index a product loads loads on a live OpenSearch, through the step's own load (`opensearch_load.load_index`).

`POS_TEST_OPENSEARCH=<host>:<port>` (default `localhost:9200`) names the server; with no server the test skips,
unless `POS_REQUIRE_OPENSEARCH=1`. Search documents are each model's `example`, one per id; croissant's is the
release descriptor pos builds for every output dataset; the metadata's is the document pos builds for a dataset
holding its model's example row.
"""

import json
from datetime import date, datetime
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import polars as pl
import pytest
from ot_datamodels.discovery import discover_datasets
from ot_datamodels.polars import to_polars_schema
from ot_datamodels.spec import dataset_spec

from pos import opensearch_load
from pos.croissant.descriptor import Release, descriptor, write
from pos.metadata import document as metadata_document
from pos.opensearch_indices import Index, indexed_search_datasets, indices
from pos.opensearch_load import THREAD_COUNT, OpenSearchLoadError, load_index, refresh_interval

ROOT = Path(__file__).parents[1]
PRODUCTS = ('platform', 'ppp')
CASES = [(product, dataset) for product in PRODUCTS for dataset in indices(product)]
#: Documents per search index, over two files.
DOCUMENTS = 5


@pytest.fixture(autouse=True)
def _in_pos(monkeypatch):
    # mappings paths are relative to the pos directory
    monkeypatch.chdir(ROOT)


@cache
def _croissant(product: str) -> str:
    """The product's release descriptor over a folder per output dataset, as `ot_croissant` writes it for loading."""
    with TemporaryDirectory() as tmp:
        folders = [Path(tmp) / name for name in sorted(discover_datasets())]
        for folder in folders:
            folder.mkdir()
        release = Release(
            product=product,
            version='26.12',
            date_published=datetime(2026, 12, 10),
            gcp_address='gs://bucket/output/',
            ftp_address='https://ftp.example.org/output/',
            aws_address='s3://bucket/output/',
        )
        ndjson = Path(tmp) / 'croissant.json'
        write(descriptor(release, folders), ndjson, ndjson=True)
        return ndjson.read_text()


@cache
def _metadata(product: str) -> str:
    """The product's metadata document over `so`, holding its example row, as `ot_metadata` writes it for loading."""
    with TemporaryDirectory() as tmp:
        model = discover_datasets()['so']
        folder = Path(tmp) / 'output' / 'so'
        folder.mkdir(parents=True)
        pl.DataFrame([dataset_spec(model).example], schema=to_polars_schema(model)).write_parquet(folder / 'p.parquet')
        release = metadata_document.Release(
            product=product, version='26.12', date_published=date(2026, 12, 10), gcp_address='gs://bucket/output/'
        )
        ndjson = Path(tmp) / 'metadata.json'
        metadata_document.write(metadata_document.build(release, folder.parent), ndjson, ndjson=True)
        return ndjson.read_text()


KEYS = ('id', 'label', 'name')


def _key(doc: dict[str, Any]) -> str:
    """The field that tells a test document from the others of its index: the first string of `KEYS`."""
    keys = [k for k in KEYS if isinstance(doc.get(k), str)]
    assert keys, f'no string {"/".join(KEYS)} in {sorted(doc)}: add the document key to KEYS'
    return keys[0]


def _exact_field(properties: dict[str, Any], key: str) -> str:
    """The field matching `key` exactly: itself if a keyword, else its keyword subfield."""
    mapping = properties[key]
    if mapping.get('type') == 'keyword':
        return key
    keywords = [name for name, sub in mapping.get('fields', {}).items() if sub.get('type') == 'keyword']
    assert keywords, f'{key} is neither a keyword nor has a keyword subfield: {mapping}'
    return f'{key}.{keywords[0]}'


def _documents(product: str, dataset: str) -> list[dict[str, Any]]:
    """The documents of one index: the search model's example under distinct ids, or the croissant descriptor."""
    if dataset == 'croissant':
        return [json.loads(_croissant(product))]
    if dataset == 'metadata':
        return [json.loads(_metadata(product))]
    model = indexed_search_datasets(product)[dataset]
    key = _key(model.example)
    docs = [model.example | {key: f'{model.example[key]} {i}'} for i in range(DOCUMENTS)]
    for doc in docs:
        model.model_validate(doc)
    return docs


def _write(docs: list[dict[str, Any]], folder: Path) -> list[Path]:
    """The documents as JSON lines over two files, as pts writes a partitioned dataset."""
    files = [folder / 'part-00000.json', folder / 'part-00001.json']
    half = (len(docs) + 1) // 2
    for file, part in zip(files, (docs[:half], docs[half:]), strict=True):
        file.write_text(''.join(f'{json.dumps(d)}\n' for d in part))
    return [f for f in files if f.stat().st_size]


def _contains(actual: Any, expected: Any, path: str = '') -> None:
    """Fail unless `actual` holds everything in `expected`: a load adds dynamic fields."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f'{path}: {actual!r} is not an object'
        for k, v in expected.items():
            assert k in actual, f'{path}.{k} missing from the server mapping'
            _contains(actual[k], v, f'{path}.{k}')
    else:
        assert actual == expected, f'{path}: server has {actual!r}, pos generated {expected!r}'


@pytest.mark.parametrize(('product', 'dataset'), CASES, ids=[f'{p}-{d}' for p, d in CASES])
def test_every_index_loads(opensearch_client, opensearch_prefix, tmp_path, product, dataset):
    client = opensearch_client
    index: Index = indices(product)[dataset]
    name = index.prefixed(opensearch_prefix)
    docs = _documents(product, dataset)
    load_index(client, index, opensearch_prefix, _write(docs, tmp_path))

    # the server drops defaults (`"index": true`): compare with an empty index made from the file as it stands
    mappings = json.loads(index.mappings.read_text())
    reference = f'{opensearch_prefix}_reference'
    client.indices.create(index=reference, body=mappings)
    generated = client.indices.get_mapping(index=reference)[reference]['mappings']
    assert generated
    _contains(client.indices.get_mapping(index=name)[name]['mappings'], generated, 'mappings')

    # croissant's one document is indexed under a fixed _id
    expected = 1 if index.document_id else len(docs)
    assert client.count(index=name)['count'] == expected

    settings = client.indices.get_settings(index=name)[name]['settings']['index']
    assert settings.get('refresh_interval') == refresh_interval(mappings)

    # no refresh here: load_index's own makes the documents searchable; each found by its key exactly
    # (the metadata's mapping indexes nothing: its document is only fetched, below)
    properties = client.indices.get_mapping(index=name)[name]['mappings'].get('properties', {})
    for doc in docs if properties else []:
        key = _key(doc)
        query = {'query': {'term': {_exact_field(properties, key): doc[key]}}}
        hits = client.search(index=name, body=query)['hits']['hits']
        assert [h['_source'][key] for h in hits] == [doc[key]], f'{doc[key]!r} not found in {name}'
    if index.document_id:
        assert client.get(index=name, id=index.document_id)['_source'] == docs[0]


def test_a_document_the_mapping_rejects_fails_naming_the_index(opensearch_client, opensearch_prefix, tmp_path):
    index = indices()['search_disease']
    model = indexed_search_datasets()['search_disease']
    good, bad = dict(model.example), model.example | {'id': 'bad', 'multiplier': 'not a number'}
    files = _write([good, bad], tmp_path)
    name = index.prefixed(opensearch_prefix)
    with pytest.raises(
        OpenSearchLoadError,
        match=rf'^1 documents of a bulk request failed to index into {name}; '
        r'the first: .*mapper_parsing_exception',
    ):
        load_index(opensearch_client, index, opensearch_prefix, files)
    # the failed load leaves the index with refresh off, and the good document in it
    settings = opensearch_client.indices.get_settings(index=name)[name]['settings']['index']
    assert settings['refresh_interval'] == '-1'
    opensearch_client.indices.refresh(index=name)
    assert opensearch_client.count(index=name)['count'] == 1


class _CountingClient:
    """The live client, counting bulk requests; `after` counts those started once a failed one had returned."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.bulks = 0
        self.returned: int | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)

    def bulk(self, *args: Any, **kwargs: Any) -> Any:
        self.bulks += 1
        response = self.client.bulk(*args, **kwargs)
        if response['errors'] and self.returned is None:
            self.returned = self.bulks
        return response

    @property
    def after(self) -> int:
        assert self.returned is not None
        return self.bulks - self.returned


def test_a_rejected_document_stops_the_bulk_requests(opensearch_client, opensearch_prefix, tmp_path, monkeypatch):
    # one document per request, the rejected one first: only the requests other threads had taken follow it
    monkeypatch.setattr(opensearch_load, 'CHUNK_SIZE', 1)
    index = indices()['search_disease']
    model = indexed_search_datasets()['search_disease']
    bad = model.example | {'id': 'bad', 'multiplier': 'not a number'}
    good = [model.example | {'id': f'good {i}'} for i in range(400)]
    (file,) = files = [tmp_path / 'part-00000.json']
    file.write_text(''.join(f'{json.dumps(d)}\n' for d in [bad, *good]))
    client = _CountingClient(opensearch_client)
    with pytest.raises(OpenSearchLoadError, match=r'^1 documents of a bulk request failed'):
        load_index(client, index, opensearch_prefix, files)
    # one request of slack: a thread may take a chunk between the failed response and the stop
    assert client.after <= THREAD_COUNT
    name = index.prefixed(opensearch_prefix)
    opensearch_client.indices.refresh(index=name)
    assert opensearch_client.count(index=name)['count'] == client.bulks - 1
