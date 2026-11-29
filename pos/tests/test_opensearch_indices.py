"""The OpenSearch indices come from the export models, and croissant's from pos."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from ot_datamodels.exports.search import SearchDisease

from pos import opensearch_indices
from pos.opensearch_indices import CROISSANT, Index, export_index, indexed_exports, indices
from pos.tasks.open_search_create_index import OpenSearchCreateIndexSpec
from pos.tasks.open_search_load import OpenSearchLoadSpec
from pos.tasks.open_search_load_indices import OpenSearchLoadIndices, OpenSearchLoadIndicesSpec

ROOT = Path(__file__).parents[1]

#: dataset: (index, input_dir, mappings, document id) -- what datasets.yaml held, the facet folders renamed
EXPECTED = {
    'croissant': ('downloads', 'croissant', 'config/opensearch/default.json', 'croissant'),
    'facet_search_disease': (
        'facet_search_disease',
        'export/facet_search_disease',
        'config/opensearch/facet_search.json',
        None,
    ),
    'facet_search_target': (
        'facet_search_target',
        'export/facet_search_target',
        'config/opensearch/facet_search.json',
        None,
    ),
    'search_disease': ('search_disease', 'export/search_disease', 'config/opensearch/search.json', None),
    'search_drug': ('search_drug', 'export/search_drug', 'config/opensearch/search.json', None),
    'search_study': ('search_study', 'export/search_study', 'config/opensearch/search.json', None),
    'search_target': ('search_target', 'export/search_target', 'config/opensearch/search.json', None),
    'search_variant': ('search_variant', 'export/search_variant', 'config/opensearch/search.json', None),
}


@pytest.mark.parametrize('product', ['platform', 'ppp', None])
def test_the_indices_are_today_s(product):
    found = {n: (i.name, i.input_dir, str(i.mappings), i.document_id) for n, i in indices(product).items()}
    assert found == EXPECTED


def test_every_mappings_file_exists_and_every_file_is_used():
    used = {i.mappings for i in indices().values()}
    assert all((ROOT / m).is_file() for m in used)
    assert {p.relative_to(ROOT) for p in (ROOT / 'config' / 'opensearch').glob('*.json')} == used


def test_an_export_loads_only_for_its_products(monkeypatch):
    monkeypatch.setattr(SearchDisease, 'products', ('platform',))
    assert 'search_disease' in indexed_exports('platform')
    assert 'search_disease' not in indexed_exports('ppp')


def test_an_indexed_model_outside_the_exports_is_refused(monkeypatch):
    found = opensearch_indices.discover_models()
    view = found['target_view']
    monkeypatch.setattr(view, 'opensearch', SearchDisease.opensearch)
    with pytest.raises(ValueError, match=r"\['target_view'\] declare opensearch"):
        indexed_exports()


def test_export_index_refuses_a_model_not_indexed():
    with pytest.raises(ValueError, match='not indexed'):
        export_index(opensearch_indices.discover_models()['target_view'])


def test_index_prefix():
    assert CROISSANT.prefixed('platform2612') == 'platform2612_downloads'
    assert Index('x', 'export/x', Path('m.json')).prefixed('ppp2612') == 'ppp2612_x'


def test_the_load_task_generates_a_create_then_a_load_per_index():
    spec = OpenSearchLoadIndicesSpec(
        name='open_search_load_indices load indices', json_parent='data', prefix='platform2612', product='platform'
    )
    context = MagicMock()
    OpenSearchLoadIndices.run.__wrapped__(OpenSearchLoadIndices(spec, context))  # ty: ignore[unresolved-attribute]
    (added,) = context.add_specs.call_args.args
    creates = [s for s in added if isinstance(s, OpenSearchCreateIndexSpec)]
    loads = [s for s in added if isinstance(s, OpenSearchLoadSpec)]
    assert [s.dataset for s in creates] == [s.dataset for s in loads] == list(EXPECTED)
    assert all(load.requires == [create.name] for create, load in zip(creates, loads, strict=True))
    assert {(s.prefix, s.json_parent) for s in loads} == {('platform2612', 'data')}
