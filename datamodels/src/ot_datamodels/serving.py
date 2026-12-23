"""How a view is served in ClickHouse, declared on its model as `clickhouse = Serving(...)`.

A served view is one table named after its `dataset_name`, built from the whole view. The rest is derived by pos:
the RocksDB key is the model's one `PrimaryKey`, the input folder `view/<dataset_name>`, the landing table
`<dataset_name>_log`, and the products the model's.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Serving:
    """How a view is served: its engine, a MergeTree's sort orders, its LowCardinality strings and ZSTD columns.

    Attributes:
        engine: `rocksdb` (point lookups on the model's one `PrimaryKey`) or `mergetree` (ordered by `order_by`).
        order_by: the MergeTree sort order, also its primary key; MergeTree only, and required there.
        projections: (name, sort order) of each projection, a copy of the table's rows in another sort order that
            ClickHouse reads for a query filtering on that order's leading columns; MergeTree only.
        low_cardinality: the string primitives served as `LowCardinality(String)`, by `spec.walk` path (`column`,
            `column[]`, `column/field`); every other type comes from the model.
        zstd: the top-level columns compressed with `ZSTD(3)` rather than the default LZ4; MergeTree only.
    """

    engine: Literal['rocksdb', 'mergetree']
    order_by: tuple[str, ...] = ()
    projections: tuple[tuple[str, tuple[str, ...]], ...] = ()
    low_cardinality: frozenset[str] = frozenset()
    zstd: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.engine not in ('rocksdb', 'mergetree'):
            raise ValueError(f'unknown engine {self.engine!r}')
        if self.engine == 'mergetree' and not self.order_by:
            raise ValueError('a mergetree table needs an order_by')
        if self.engine == 'rocksdb' and self.order_by:
            raise ValueError('a rocksdb table takes no order_by')
        if self.engine == 'rocksdb' and self.projections:
            raise ValueError('a rocksdb table takes no projections')
        if self.engine == 'rocksdb' and self.zstd:
            raise ValueError('a rocksdb table takes no zstd columns')
        names = [name for name, _ in self.projections]
        if len(set(names)) != len(names) or not all(order_by for _, order_by in self.projections):
            raise ValueError(f'projections need unique names and a sort order each: {self.projections}')
