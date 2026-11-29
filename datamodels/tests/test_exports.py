"""The export models: one OpenSearch index each, named after the model."""

from typing import get_args

import pytest

from ot_datamodels.discovery import EXPORTS_PACKAGE, VIEWS_PACKAGE, discover_datasets, discover_models
from ot_datamodels.indexing import Indexed

EXPORTS = discover_datasets(EXPORTS_PACKAGE)


def test_the_exports_are_the_search_indices() -> None:
    assert sorted(EXPORTS) == [
        'facet_search_disease',
        'facet_search_target',
        'search_disease',
        'search_drug',
        'search_study',
        'search_target',
        'search_variant',
    ]


def test_discover_models_includes_the_exports_and_discover_datasets_does_not() -> None:
    assert set(EXPORTS) <= set(discover_models())
    assert not set(EXPORTS) & set(discover_datasets())


@pytest.mark.parametrize('model', EXPORTS.values(), ids=lambda m: m.dataset_name)
def test_every_export_is_indexed(model) -> None:
    assert isinstance(model.opensearch, Indexed)


def test_only_an_export_is_indexed() -> None:
    others = {**discover_datasets(), **discover_datasets(VIEWS_PACKAGE)}
    assert [name for name, model in others.items() if model.opensearch is not None] == []


def test_search_entity_is_the_index_s() -> None:
    entities = {
        name: model.model_fields['entity'].annotation
        for name, model in EXPORTS.items()
        if 'entity' in model.model_fields
    }
    assert {name: get_args(entity) for name, entity in entities.items()} == {
        'search_disease': ('disease',),
        'search_drug': ('drug',),
        'search_study': ('study',),
        'search_target': ('target',),
        'search_variant': ('variant',),
    }


@pytest.mark.parametrize('mappings', ['', 'search.json', 'opensearch/search'])
def test_indexed_takes_a_mappings_stem(mappings: str) -> None:
    with pytest.raises(ValueError, match='stem'):
        Indexed(mappings=mappings)
