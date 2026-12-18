"""Every view declares how it is served in ClickHouse, on its model, and the declaration names its columns."""

from pathlib import Path

import polars as pl
import pytest

from ot_datamodels import Serving, base, spec
from ot_datamodels.discovery import VIEWS_PACKAGE, discover_datasets
from ot_datamodels.spec import dataset_spec, walk

VIEWS = discover_datasets(VIEWS_PACKAGE)


def _columns(name: str) -> list[str]:
    return [f.name for f in dataset_spec(VIEWS[name]).fields]


def test_there_are_views():
    assert len(VIEWS) == 91 - 26


@pytest.mark.parametrize('name', sorted(VIEWS))
def test_every_view_declares_its_serving(name):
    assert isinstance(VIEWS[name].__dict__.get('clickhouse'), Serving)


@pytest.mark.parametrize('name', sorted(VIEWS))
def test_the_engine_has_its_keys(name):
    serving = VIEWS[name].clickhouse
    assert serving is not None
    if serving.engine == 'mergetree':
        assert serving.order_by
        assert set(serving.order_by) <= set(_columns(name))
        for _, order_by in serving.projections:
            assert set(order_by) <= set(_columns(name))
    else:
        assert serving.order_by == ()
        assert len(dataset_spec(VIEWS[name]).primary_key) == 1


@pytest.mark.parametrize('name', sorted(VIEWS))
def test_dictionaries_name_existing_columns(name):
    serving = VIEWS[name].clickhouse
    assert serving is not None
    for d in serving.dictionaries:
        assert set(d.source_columns) <= {d.key, *d.attributes}
        assert {d.source_columns.get(c, c) for c in (d.key, *d.attributes)} <= set(_columns(name))


def test_the_served_dictionaries():
    found = {name: [d.name for d in m.clickhouse.dictionaries] for name, m in VIEWS.items() if m.clickhouse}
    assert {name: d for name, d in found.items() if d} == {
        'biosample_view': ['biosample_names'],
        'disease_view': ['disease_names'],
        'so_view': ['sequence_ontology'],
        'target_view': ['target_symbols'],
    }


@pytest.mark.parametrize('name', sorted(VIEWS))
def test_low_cardinality_names_string_primitives(name):
    serving = VIEWS[name].clickhouse
    assert serving is not None
    nodes = walk(dataset_spec(VIEWS[name]))
    assert serving.low_cardinality <= {
        path for path, node in nodes if node.kind == 'primitive' and node.dtype == pl.String
    }


def test_no_output_is_served_from_its_model():
    assert [name for name, m in discover_datasets().items() if m.clickhouse is not None] == []


@pytest.mark.parametrize(
    ('fields', 'problem'),
    [
        ({'engine': 'mergetree'}, 'needs an order_by'),
        ({'engine': 'rocksdb', 'order_by': ('id',)}, 'takes no order_by'),
        ({'engine': 'rocksdb', 'projections': (('p', ('id',)),)}, 'takes no projections'),
        ({'engine': 'mergetree', 'order_by': ('id',), 'projections': (('p', ()),)}, 'a sort order each'),
        ({'engine': 'mergetree', 'order_by': ('id',), 'projections': (('p', ('a',)), ('p', ('b',)))}, 'unique names'),
        ({'engine': 'log'}, 'unknown engine'),
    ],
)
def test_serving_refuses_a_wrong_key(fields, problem):
    with pytest.raises(ValueError, match=problem):
        Serving(**fields)


def test_nothing_imports_or_defines_clickhouse_type():
    """No ClickHouse type is declared: pos derives every type from the model and `Serving.low_cardinality`."""
    import ot_datamodels

    assert not hasattr(ot_datamodels, 'ClickHouseType')
    assert not any(hasattr(module, 'ClickHouseType') for module in (base, spec))
    root = Path(__file__).parents[1]
    for path in sorted([*(root / 'src').rglob('*.py'), *(root / 'tests').rglob('*.py')]):
        if path != Path(__file__):
            assert 'ClickHouseType' not in path.read_text(), path.relative_to(root)
