"""Contract with pts: every dataset POS loads from a pts output is written by pts."""

from fnmatch import fnmatch
from pathlib import Path

import pytest
import yaml

from pos.clickhouse_ddl import input_dir, served_views
from pos.opensearch_indices import indices

ROOT = Path(__file__).parents[1]
#: the OpenSearch loads: the search datasets, derived from their models, croissant and the metadata
OPENSEARCH = {name: {'input_dir': index.input_dir} for name, index in indices().items()}
#: the ClickHouse loads: the served views, derived from their models
CLICKHOUSE = {name: {'input_dir': input_dir(model)} for name, model in served_views().items()}
PTS_PREFIXES = ('output', 'view', 'search')
# written by pos itself: the croissant doc by ot_croissant, the metadata doc by ot_metadata
POS_WRITTEN = ('croissant', 'metadata')


def _repo_root() -> Path:
    return next(p for p in Path(__file__).resolve().parents if (p / 'pis/config.yaml').is_file())


def _destinations(value, found: set[str]) -> set[str]:
    if isinstance(value, dict):
        for key, v in value.items():
            if key == 'destination':
                found.update(s.rstrip('/') for s in _leaves(v))
            else:
                _destinations(v, found)
    elif isinstance(value, list):
        for v in value:
            _destinations(v, found)
    return found


def _leaves(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _leaves(v)]
    if isinstance(value, list):
        return [s for v in value for s in _leaves(v)]
    return []


PTS_DESTINATIONS = _destinations(yaml.safe_load((_repo_root() / 'pts/config.yaml').read_text())['steps'], set())


def _inputs(*prefixes: str) -> list[tuple[str, str]]:
    """The (section/dataset, input path) pairs read under the prefixes."""
    pairs = []
    for section, entries in (('opensearch', OPENSEARCH), ('clickhouse', CLICKHOUSE)):
        for name, entry in entries.items():
            path = entry['input_dir']
            if path.split('/')[0] in prefixes:
                pairs.append((f'{section}/{name}', path))
    return pairs


def _written(path: str) -> bool:
    return any(fnmatch(d, path) for d in PTS_DESTINATIONS)


def test_destinations_found():
    assert len(PTS_DESTINATIONS) > 100
    assert 'output/disease' in PTS_DESTINATIONS


def test_no_datasets_yaml():
    assert not (ROOT / 'config' / 'datasets.yaml').exists()


@pytest.mark.parametrize(('dataset', 'path'), _inputs('output', 'view'), ids=lambda v: v)
def test_contract_output_and_view(dataset, path):
    assert _written(path), f'{dataset} reads {path}, which pts/config.yaml does not write'


@pytest.mark.parametrize(('dataset', 'path'), _inputs('search'), ids=lambda v: v)
def test_contract_search(dataset, path):
    assert _written(path), f'{dataset} reads {path}, which pts/config.yaml does not write'


def test_search_indices_read_search():
    search = {n: e['input_dir'] for n, e in OPENSEARCH.items() if n not in POS_WRITTEN}
    assert len(search) == 7
    assert search == {n: f'search/{n}' for n in search}


def test_every_input_is_accounted_for():
    for section, entries in (('opensearch', OPENSEARCH), ('clickhouse', CLICKHOUSE)):
        for name, entry in entries.items():
            path = entry['input_dir']
            assert path.split('/')[0] in PTS_PREFIXES or path.startswith(POS_WRITTEN), f'{section}/{name}: {path}'


def test_every_pts_evidence_output_is_served_through_its_view():
    """Every `evidence_*` output pts writes has a whole-copy view, so a new source with no view fails, not skipped."""
    written = {d.split('/', 1)[1] for d in PTS_DESTINATIONS if fnmatch(d, 'output/evidence_*') and '*' not in d}
    assert len(written) == 23
    assert {f'{name}_view' for name in written} <= set(CLICKHOUSE)
