"""The search dataset models: one OpenSearch index each, named after the model."""

from typing import get_args

import polars as pl
import pytest

from ot_datamodels.discovery import SEARCH_PACKAGE, VIEWS_PACKAGE, discover_datasets, discover_models
from ot_datamodels.indexing import Indexed
from ot_datamodels.spec import dataset_spec, walk

SEARCH = discover_datasets(SEARCH_PACKAGE)


def test_the_search_datasets_are_the_indices() -> None:
    assert sorted(SEARCH) == [
        'facet_search_disease',
        'facet_search_target',
        'search_disease',
        'search_drug',
        'search_study',
        'search_target',
        'search_variant',
    ]


def test_discover_models_includes_the_search_datasets_and_discover_datasets_does_not() -> None:
    assert set(SEARCH) <= set(discover_models())
    assert not set(SEARCH) & set(discover_datasets())


@pytest.mark.parametrize('model', SEARCH.values(), ids=lambda m: m.dataset_name)
def test_every_search_dataset_is_indexed(model) -> None:
    assert isinstance(model.opensearch, Indexed)


def test_only_a_search_dataset_is_indexed() -> None:
    others = {**discover_datasets(), **discover_datasets(VIEWS_PACKAGE)}
    assert [name for name, model in others.items() if model.opensearch is not None] == []


def test_search_entity_is_the_index_s() -> None:
    entities = {
        name: model.model_fields['entity'].annotation
        for name, model in SEARCH.items()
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


@pytest.mark.parametrize('model', SEARCH.values(), ids=lambda m: m.dataset_name)
def test_no_search_string_may_be_empty(model) -> None:
    """Scalars and list elements alike: a missing value is null, or left out of its list."""
    strings = {
        path: node.constraints
        for path, node in walk(dataset_spec(model))
        if node.kind == 'primitive' and node.dtype == pl.String
    }
    assert strings
    assert {path for path, c in strings.items() if c.min_length != 1 and c.allowed is None} == set()
