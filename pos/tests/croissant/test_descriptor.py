"""The release-level Croissant descriptor, its writer, and the release of a run."""

import json
from datetime import datetime
from pathlib import Path

import mlcroissant as mlc
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pos.croissant.descriptor import Release, descriptor, write
from pos.run import parse_release_uri

LOCATIONS = {
    'ftp_address': 'https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/',
    'gcp_address': 'gs://open-targets-data-releases/26.12/output/',
    'aws_address': 's3://open-targets-public-data-releases/platform/26.12/output/',
}


@pytest.fixture
def dataset(tmp_path: Path) -> str:
    path = tmp_path / 'so'
    path.mkdir()
    pq.write_table(pa.table({'id': ['ENSG1']}), path / 'part-00000.parquet')
    return str(path)


def _metadata(dataset: str, **kwargs) -> dict:
    release = Release(
        version='26.12', date_published=datetime(2026, 12, 10), **(LOCATIONS | {'product': 'platform'} | kwargs)
    )
    return descriptor(release, [Path(dataset)])


def _locations(jsonld: dict) -> list[dict]:
    return [node for node in jsonld['distribution'] if node['@type'] == 'cr:FileObject']


def test_without_hash_is_live_and_carries_no_sha256(dataset: str) -> None:
    jsonld = _metadata(dataset)

    assert jsonld['isLiveDataset'] is True
    assert [node['@id'] for node in _locations(jsonld)] == ['ftp-location', 'gcp-location', 'aws-location']
    assert all('sha256' not in node for node in _locations(jsonld))


def test_without_hash_round_trips_through_mlcroissant(dataset: str, tmp_path: Path) -> None:
    path = tmp_path / 'croissant.json'
    path.write_text(json.dumps(_metadata(dataset), default=str))

    reloaded = mlc.Dataset(str(path)).metadata

    assert not reloaded.ctx.issues.errors
    assert reloaded.ctx.is_live_dataset


def test_with_hash_is_not_live(dataset: str) -> None:
    jsonld = _metadata(dataset, data_integrity_hash='ab' * 32)

    assert 'isLiveDataset' not in jsonld
    assert {node['sha256'] for node in _locations(jsonld)} == {'ab' * 32}


@pytest.mark.parametrize(
    ('product', 'name', 'license'),
    [
        ('platform', 'Open Targets Platform Datasets', 'https://creativecommons.org/publicdomain/zero/1.0/'),
        (
            'ppp',
            'Open Targets pre-publication datasets',
            'confidential data governed by Open Targets consortium agreement',
        ),
    ],
)
def test_the_product_names_and_licenses_the_release(dataset: str, product: str, name: str, license: str) -> None:
    jsonld = _metadata(dataset, product=product)

    assert jsonld['name'] == name
    assert jsonld['license'] == license


def test_an_unknown_product_fails(dataset: str) -> None:
    with pytest.raises(ValueError, match="no curation for product 'public'"):
        _metadata(dataset, product='public')


def test_a_folder_describes_each_dataset_folder_in_it(dataset: str) -> None:
    root = Path(dataset).parent
    (root / 'a_file.parquet').write_text('')
    release = Release(version='26.12', date_published=datetime(2026, 12, 10), product='platform', **LOCATIONS)

    assert descriptor(release, root) == descriptor(release, [Path(dataset)])


def test_a_missing_folder_fails(tmp_path: Path) -> None:
    release = Release(version='26.12', date_published=datetime(2026, 12, 10), product='platform', **LOCATIONS)
    with pytest.raises(ValueError, match='is not a valid directory'):
        descriptor(release, tmp_path / 'missing')


def test_the_writer_writes_indented_json_or_one_ndjson_line(tmp_path: Path) -> None:
    jsonld = {'name': 'x', 'datePublished': '2026-12-10'}
    write(jsonld, tmp_path / 'a' / 'croissant.json')
    write(jsonld, tmp_path / 'b' / 'croissant.json', ndjson=True)

    assert (tmp_path / 'a' / 'croissant.json').read_text() == json.dumps(jsonld, indent=2) + '\n'
    assert (tmp_path / 'b' / 'croissant.json').read_text() == json.dumps(jsonld) + '\n'


@pytest.mark.parametrize(
    ('uri', 'scratch', 'addresses'),
    [
        (
            'gs://b/do/platform-2612-3',
            False,
            (LOCATIONS['gcp_address'], LOCATIONS['ftp_address'], LOCATIONS['aws_address']),
        ),
        (
            'gs://b/do/platform-2612-3',
            True,
            (
                'gs://open-targets-pos-scratch/platform/26.12/output/',
                LOCATIONS['ftp_address'],
                LOCATIONS['aws_address'],
            ),
        ),
        ('gs://b/vh/ppp-2609-1', False, ('gs://open-targets-ppp-data-releases/26.09/output/', None, None)),
        ('gs://b/vh/ppp-2609-1', True, ('gs://open-targets-pos-scratch/ppp/26.09/output/', None, None)),
    ],
)
def test_a_runs_release_is_published_at_its_addresses(uri: str, scratch: bool, addresses: tuple) -> None:
    run = parse_release_uri(uri)
    release = Release.of_run(run, scratch, datetime(2026, 12, 10))

    assert (release.product, release.version) == (run.product, run.release)
    assert (release.gcp_address, release.ftp_address, release.aws_address) == addresses
    assert release.data_integrity_hash is None
