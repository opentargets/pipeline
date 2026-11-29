"""clickhouse_load_views adds one clickhouse_load per served view of the product."""

from unittest.mock import MagicMock

import pytest
from otter.scratchpad.model import Scratchpad
from otter.task.model import TaskContext

from pos.clickhouse_ddl import served_views
from pos.tasks.clickhouse_load import ClickhouseLoadSpec
from pos.tasks.clickhouse_load_views import (
    ClickhouseLoadViews,
    ClickhouseLoadViewsSpec,
)


def _spec(product: str) -> ClickhouseLoadViewsSpec:
    return ClickhouseLoadViewsSpec(
        name='clickhouse_load_views load served views',
        requires=['clickhouse_create_database release database'],
        clickhouse_database='platform2612',
        data_dir_parent='release_data',
        product=product,
    )


@pytest.mark.parametrize('product', ['platform', 'ppp'])
def test_one_load_per_served_view_of_the_product(product):
    task = ClickhouseLoadViews(_spec(product), TaskContext(MagicMock(), Scratchpad({})))
    ClickhouseLoadViews.run.__wrapped__(task)  # ty: ignore[unresolved-attribute]
    specs = [s for s in task.context.specs if isinstance(s, ClickhouseLoadSpec)]
    assert len(specs) == len(task.context.specs)
    assert [s.dataset for s in specs] == list(served_views(product))
    assert [s.name for s in specs] == [f'clickhouse_load clickhouse load {s.dataset}' for s in specs]
    for s in specs:
        assert (s.product, s.clickhouse_database, s.data_dir_parent) == (product, 'platform2612', 'release_data')
        assert s.requires == []
