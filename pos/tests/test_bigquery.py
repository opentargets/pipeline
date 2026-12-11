"""BigQuery staging and swap, against a fake client that records calls."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from google.api_core.exceptions import NotFound
from ot_datamodels.discovery import discover_datasets
from otter.task.model import Spec
from otter.util.errors import OtterError

from pos.gcp.bigquery import BigQueryError, BigQueryRelease, published_tables
from pos.run import for_product
from pos.tasks.bigquery_drop_datasets import BigqueryDropDatasets, BigqueryDropDatasetsSpec
from pos.tasks.bigquery_load import BigqueryLoad, BigqueryLoadSpec

CONFIG = yaml.safe_load((Path(__file__).parents[1] / 'config' / 'config.yaml').read_text())
PROJECT, PROD, STAGING = 'p', 'platform', 'platform_staging'


@dataclass
class _Table:
    table_id: str
    num_rows: int
    table_type: str = 'TABLE'


class _Job:
    def __init__(self, error: str | None, done):
        self._error, self._done = error, done

    def result(self):
        if self._error:
            raise RuntimeError(self._error)
        self._done()
        return self


class FakeClient:
    """Tables by full id; jobs apply on `result()`, failing for the scripted table names."""

    def __init__(self, prod=(), rows=None, fail_load=(), fail_copy=(), datasets=(PROD, STAGING), get_error=None):
        self.datasets, self.get_error = set(datasets), get_error
        self.tables = {f'{PROJECT}.{PROD}.{t}': _Table(t, 1) for t in prod}
        self.rows = rows or {}
        self.fail_load, self.fail_copy = set(fail_load), set(fail_copy)
        self.calls: list[tuple] = []

    def get_dataset(self, ref):
        self.calls.append(('get_dataset', ref))
        if self.get_error:
            raise self.get_error
        if ref.rsplit('.', 1)[-1] not in self.datasets:
            raise NotFound('missing')

    def create_dataset(self, dataset, exists_ok=False):
        self.calls.append(('create_dataset', dataset.dataset_id, dataset.location))
        self.datasets.add(dataset.dataset_id)

    def load_table_from_uri(self, uri, destination, job_config, location=None):
        self.calls.append(('load', uri, destination, job_config.write_disposition, job_config.source_format))
        name = destination.rsplit('.', 1)[-1]
        rows = self.rows.get(name, 1)
        return self._job(name in self.fail_load, destination, lambda: self._put(destination, rows))

    def load_table_from_json(self, rows, destination, job_config, location=None):
        rows = list(rows)
        schema = [(f.name, f.field_type) for f in job_config.schema]
        self.calls.append(('load_json', rows, destination, job_config.write_disposition, schema))
        name = destination.rsplit('.', 1)[-1]
        return self._job(name in self.fail_load, destination, lambda: self._put(destination, len(rows)))

    def copy_table(self, source, destination, job_config, location=None):
        self.calls.append(('copy', source, destination, job_config.write_disposition))
        name = destination.rsplit('.', 1)[-1]
        return self._job(name in self.fail_copy, destination, lambda: self._copy(source, destination))

    def get_table(self, table):
        return self.tables[table]

    def list_tables(self, dataset):
        return [t for k, t in sorted(self.tables.items()) if k.startswith(f'{dataset}.')]

    def delete_table(self, table, not_found_ok=False):
        self.calls.append(('delete', table))
        self.tables.pop(table, None)

    def _copy(self, source, destination):
        self._put(destination, self.tables[source].num_rows)

    def _put(self, table, rows):
        self.tables[table] = _Table(table.rsplit('.', 1)[-1], rows)

    def _job(self, fails, destination, done):
        return _Job(f'job into {destination} failed' if fails else None, done)

    def prod(self) -> set[str]:
        return {k.rsplit('.', 1)[-1] for k in self.tables if k.startswith(f'{PROJECT}.{PROD}.')}

    def made(self, kind) -> list[tuple]:
        return [c for c in self.calls if c[0] == kind]


def _release(client) -> BigQueryRelease:
    return BigQueryRelease(client, project=PROJECT, dataset=PROD, staging=STAGING, location='eu')


def _output(root: Path, *names: str) -> str:
    for name in names:
        (root / 'output' / name).mkdir(parents=True)
        (root / 'output' / name / 'part-0.parquet').write_bytes(b'')
    return str(root)


DATASETS = discover_datasets()
PPP_ONLY = {'biosample_enrichment', 'evidence_encore', 'evidence_ot_crispr', 'evidence_ot_crispr_validation', 'otar'}


def _datasets(product: str) -> list[str]:
    return sorted(n for n, m in DATASETS.items() if product in m.products)


def test_the_products_datasets():
    assert set(_datasets('ppp')) == set(DATASETS)
    assert set(_datasets('platform')) == set(DATASETS) - PPP_ONLY


@pytest.mark.parametrize('product', ['platform', 'ppp'])
def test_published_tables_are_the_products_datasets(tmp_path, product):
    uri = _output(tmp_path, *_datasets(product), 'not_a_model')
    assert published_tables(uri, product) == _datasets(product)


@pytest.mark.parametrize('layout', ['absent', 'empty', 'partitioned'])
def test_a_missing_dataset_fails(tmp_path, layout):
    uri = _output(tmp_path, *(d for d in _datasets('platform') if d != 'colocalisation'))
    folder = tmp_path / 'output' / 'colocalisation'
    if layout == 'empty':
        folder.mkdir()
    if layout == 'partitioned':  # only */*.parquet is loaded
        (folder / 'chromosome=1').mkdir(parents=True)
        (folder / 'chromosome=1' / 'part-0.parquet').write_bytes(b'')
    with pytest.raises(BigQueryError, match=r'for platform datasets: colocalisation$'):
        published_tables(uri, 'platform')


@pytest.mark.parametrize('foreign', sorted(PPP_ONLY))
def test_another_products_dataset_fails(tmp_path, foreign):
    uri = _output(tmp_path, *_datasets('platform'), foreign)
    with pytest.raises(BigQueryError, match=f'holds datasets platform does not publish: {foreign}$'):
        published_tables(uri, 'platform')


def test_a_missing_dataset_fails_the_task_before_bigquery(tmp_path, mocker):
    client = mocker.patch('pos.tasks.bigquery_load.bigquery.Client')
    uri = _output(tmp_path, 'disease')
    spec = BigqueryLoadSpec(
        name='bigquery_load x', release_uri=uri, product='platform', release='26.12', project_id=PROJECT,
        dataset_id=PROD, staging_dataset_id=STAGING, location='eu',
    )  # fmt: skip
    task = BigqueryLoad(spec, SimpleNamespace())  # ty: ignore[invalid-argument-type]
    with pytest.raises(BigQueryError, match='colocalisation'):
        task.run.__wrapped__(task)  # ty: ignore[missing-attribute]
    client.assert_not_called()


def test_mouse_phenotype_name(tmp_path):
    uri = _output(tmp_path, 'mouse_phenotype')
    client = FakeClient()
    _release(client).publish(['mouse_phenotype'], uri, '26.12')
    (load,) = client.made('load')
    assert load[1:3] == (f'{uri}/output/mouse_phenotype/*.parquet', f'{PROJECT}.{STAGING}.mouse_phenotype')
    assert load[3:] == ('WRITE_TRUNCATE', 'PARQUET')
    assert client.prod() == {'mouse_phenotype', 'ot_release'}


def test_failed_load_never_touches_prod():
    client = FakeClient(prod=['disease', 'known_drug'], fail_load=['go'])
    with pytest.raises(BigQueryError, match=r'\bgo\b') as e:
        _release(client).publish(['disease', 'go', 'so'], 'gs://b/r', '26.12')
    assert 'disease' not in str(e.value)
    assert len(client.made('load')) == 3  # every job awaited before raising
    assert client.made('copy') == client.made('delete') == []
    assert client.prod() == {'disease', 'known_drug'}


def test_empty_table_blocks_swap():
    client = FakeClient(prod=['disease'], rows={'so': 0})
    with pytest.raises(BigQueryError, match=r'\bso\b'):
        _release(client).publish(['disease', 'so'], 'gs://b/r', '26.12')
    assert client.made('copy') == client.made('delete') == []


def test_swap_copies_and_prunes():
    client = FakeClient(prod=['disease', 'known_drug', 'ot_release'])
    _release(client).publish(['disease', 'go'], 'gs://b/r', '26.12')
    copies = [c[1:] for c in client.made('copy')]
    assert copies == [
        (f'{PROJECT}.{STAGING}.{t}', f'{PROJECT}.{PROD}.{t}', 'WRITE_TRUNCATE') for t in ['disease', 'go', 'ot_release']
    ]
    assert client.made('delete') == [('delete', f'{PROJECT}.{PROD}.known_drug')]
    # prune follows every copy
    kinds = [c[0] for c in client.calls]
    assert kinds.index('delete') > max(i for i, k in enumerate(kinds) if k == 'copy')
    assert client.prod() == {'disease', 'go', 'ot_release'}


def test_ot_release_written_and_swapped():
    client = FakeClient(prod=['ot_release'])
    _release(client).publish(['disease'], 'gs://b/r', '26.12')
    (load,) = client.made('load_json')
    assert load[1:] == (
        [{'release': '26.12'}],
        f'{PROJECT}.{STAGING}.ot_release',
        'WRITE_TRUNCATE',
        [('release', 'STRING')],
    )
    assert (f'{PROJECT}.{STAGING}.ot_release', f'{PROJECT}.{PROD}.ot_release') in [c[1:3] for c in client.made('copy')]
    assert client.made('delete') == []


def test_swap_keeps_views():
    client = FakeClient(prod=['disease'])
    client.tables[f'{PROJECT}.{PROD}.a_view'] = _Table('a_view', 0, 'VIEW')
    _release(client).publish(['disease'], 'gs://b/r', '26.12')
    assert client.made('delete') == []


def test_swap_rerun_idempotent():
    tables = ['disease', 'go', 'so']
    client = FakeClient(prod=['disease', 'known_drug', 'ot_release'], fail_copy=['go'])
    old_release = client.tables[f'{PROJECT}.{PROD}.ot_release']
    with pytest.raises(BigQueryError, match=r'\bgo\b'):
        _release(client).publish(tables, 'gs://b/r', '26.12')
    first = [c for c in client.calls if c[0] in ('load', 'copy')]
    # the other data copies still ran; ot_release, copied last, did not
    assert [c[2] for c in client.made('copy')] == [f'{PROJECT}.{PROD}.{t}' for t in tables]
    assert client.tables[f'{PROJECT}.{PROD}.ot_release'] is old_release
    assert client.made('delete') == []
    assert 'known_drug' in client.prod()

    client.fail_copy.clear()
    client.calls.clear()
    _release(client).publish(tables, 'gs://b/r', '26.12')
    copy_ot_release = ('copy', f'{PROJECT}.{STAGING}.ot_release', f'{PROJECT}.{PROD}.ot_release', 'WRITE_TRUNCATE')
    assert [c for c in client.calls if c[0] in ('load', 'copy')] == [*first, copy_ot_release]
    assert client.made('delete') == [('delete', f'{PROJECT}.{PROD}.known_drug')]
    assert client.prod() == {*tables, 'ot_release'}
    assert client.tables[f'{PROJECT}.{PROD}.ot_release'] is not old_release


def test_ot_release_copy_starts_after_every_data_copy_finished():
    client = FakeClient(prod=['ot_release'])
    finished: list[str] = []
    copy = client.copy_table

    def recording(source, destination, job_config, location=None):
        if destination.endswith('.ot_release'):
            assert finished == [f'{PROJECT}.{PROD}.{t}' for t in ('disease', 'go')]
        job = copy(source, destination, job_config, location)
        result = job.result
        job.result = lambda: (finished.append(destination), result())[1]
        return job

    client.copy_table = recording
    _release(client).publish(['disease', 'go'], 'gs://b/r', '26.12')
    assert finished[-1] == f'{PROJECT}.{PROD}.ot_release'


def test_existing_datasets_are_not_created():
    client = FakeClient(prod=['disease'])
    _release(client).publish(['disease'], 'gs://b/r', '26.12')
    assert {c[1] for c in client.made('get_dataset')} == {f'{PROJECT}.{PROD}', f'{PROJECT}.{STAGING}'}
    assert client.made('create_dataset') == []


def test_missing_datasets_created_in_location():
    client = FakeClient(datasets=())
    _release(client).publish(['disease'], 'gs://b/r', '26.12')
    assert client.made('create_dataset') == [('create_dataset', STAGING, 'eu'), ('create_dataset', PROD, 'eu')]
    assert client.prod() == {'disease', 'ot_release'}


def test_scratch_run_ensures_both_datasets_before_swap():
    project, target, staging = 'open-targets-eu-dev', 'platform_scratch', 'platform_scratch_staging'
    client = FakeClient(datasets=())
    client.tables = {}
    BigQueryRelease(client, project=project, dataset=target, staging=staging, location='eu').publish(
        ['disease'], 'gs://b/r', '26.12'
    )
    assert [c[1:] for c in client.made('create_dataset')] == [(staging, 'eu'), (target, 'eu')]
    kinds = [c[0] for c in client.calls]
    assert kinds.index('create_dataset') < kinds.index('load')
    assert max(i for i, k in enumerate(kinds) if k == 'create_dataset') < kinds.index('copy')
    assert f'{project}.{target}.disease' in client.tables


def test_dataset_lookup_errors_propagate():
    client = FakeClient(get_error=PermissionError('403'))
    with pytest.raises(PermissionError):
        _release(client).publish(['disease'], 'gs://b/r', '26.12')
    assert client.made('create_dataset') == []


def test_no_tables_refused():
    client = FakeClient(prod=['disease'])
    with pytest.raises(BigQueryError, match='no tables'):
        _release(client).publish([], 'gs://b/r', '26.12')
    assert client.calls == []


def test_bigquery_refuses_ppp():
    specs = [Spec(**s) for s in CONFIG['steps']['bigquery']]
    with pytest.raises(ValueError, match='step bigquery does not run for ppp'):
        for_product(specs, 'ppp', 'bigquery')
    assert [s.name for s in for_product(specs, 'platform', 'bigquery')] == ['bigquery_load release tables']


def test_bigquery_step_fields():
    (spec,) = CONFIG['steps']['bigquery']
    assert spec == {
        'name': 'bigquery_load release tables',
        'products': ['platform'],
        'release_uri': '${data_source}',
        'product': '${product}',
        'release': '${release}',
        'project_id': '${bigquery_project}',
        'dataset_id': '${bigquery_dataset}',
        'staging_dataset_id': '${bigquery_staging_dataset}',
        'location': '${bigquery_location}',
    }


def _drop(mocker, project_id, dataset_ids):
    client = mocker.patch('pos.tasks.bigquery_drop_datasets.bigquery.Client')
    spec = BigqueryDropDatasetsSpec(name='bigquery_drop_datasets x', project_id=project_id, dataset_ids=dataset_ids)
    task = BigqueryDropDatasets(spec, SimpleNamespace())  # ty: ignore[invalid-argument-type]
    task.run.__wrapped__(task)  # ty: ignore[missing-attribute]
    return client


def test_drop_refuses_prod(mocker):
    client = mocker.patch('pos.tasks.bigquery_drop_datasets.bigquery.Client')
    with pytest.raises(OtterError, match='open-targets-prod'):
        _drop(mocker, 'open-targets-prod', ['platform_scratch'])
    client.assert_not_called()


def test_drop_refuses_non_scratch_names(mocker):
    client = mocker.patch('pos.tasks.bigquery_drop_datasets.bigquery.Client')
    with pytest.raises(OtterError, match='platform'):
        _drop(mocker, 'open-targets-eu-dev', ['platform_scratch', 'platform'])
    client.assert_not_called()


def test_drop_deletes_both(mocker):
    client = _drop(mocker, 'open-targets-eu-dev', ['platform_scratch', 'platform_scratch_staging'])
    client.assert_called_once_with(project='open-targets-eu-dev')
    delete = client.return_value.delete_dataset
    assert delete.call_args_list == [
        mocker.call('open-targets-eu-dev.platform_scratch', delete_contents=True, not_found_ok=True),
        mocker.call('open-targets-eu-dev.platform_scratch_staging', delete_contents=True, not_found_ok=True),
    ]
