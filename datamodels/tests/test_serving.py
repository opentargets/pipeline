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
    assert len(VIEWS) == 93 - 26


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
def test_low_cardinality_names_string_primitives(name):
    serving = VIEWS[name].clickhouse
    assert serving is not None
    nodes = walk(dataset_spec(VIEWS[name]))
    assert serving.low_cardinality <= {
        path for path, node in nodes if node.kind == 'primitive' and node.dtype == pl.String
    }


@pytest.mark.parametrize('name', sorted(VIEWS))
def test_zstd_names_top_level_columns(name):
    serving = VIEWS[name].clickhouse
    assert serving is not None
    assert serving.zstd <= {f.name for f in dataset_spec(VIEWS[name]).fields}


def test_no_output_is_served_from_its_model():
    assert [name for name, m in discover_datasets().items() if m.clickhouse is not None] == []


@pytest.mark.parametrize(
    ('fields', 'problem'),
    [
        ({'engine': 'mergetree'}, 'needs an order_by'),
        ({'engine': 'rocksdb', 'order_by': ('id',)}, 'takes no order_by'),
        ({'engine': 'rocksdb', 'projections': (('p', ('id',)),)}, 'takes no projections'),
        ({'engine': 'rocksdb', 'zstd': frozenset({'id'})}, 'takes no zstd'),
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
