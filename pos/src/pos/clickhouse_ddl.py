"""The served views' ClickHouse SQL, generated from their `ot_datamodels` models.

A view model with `clickhouse = Serving(...)` is one table named after its `dataset_name`, built from the whole view:
it lands in `<dataset_name>_log` from `view/<dataset_name>`, its table and dictionaries are built from the landing
table, which is then dropped. `load_sql` is that whole sequence; `pos.clickhouse_serving` runs it.
"""

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace

import polars as pl
from ot_datamodels.base import DatasetModel
from ot_datamodels.discovery import discover_datasets, discover_models
from ot_datamodels.serving import ClickHouseDictionary, Serving
from ot_datamodels.spec import Node, dataset_spec, walk

_POLARS_NAMES = {'Boolean': 'Bool'}
_ENUM8_MIN, _ENUM8_MAX = -128, 127
_WIDTHS = (8, 16, 32, 64)


@dataclass(frozen=True)
class CHType:
    """A ClickHouse type: a primitive (`args` hold Enum entries), an Array or a Tuple."""

    name: str
    nullable: bool = False
    low_cardinality: bool = False
    args: tuple[str, ...] = ()
    element: 'CHType | None' = None
    fields: tuple[tuple[str, 'CHType'], ...] = ()


def render(t: CHType) -> str:
    """The type as ClickHouse accepts it: `LowCardinality(Nullable(...))`, Tuple field names backtick-quoted."""
    if t.name == 'Array' and t.element is not None:
        text = f'Array({render(t.element)})'
    elif t.name == 'Tuple':
        text = f'Tuple({", ".join(f"{_name(n)} {render(f)}" for n, f in t.fields)})'
    elif t.args:
        text = f'{t.name}({", ".join(t.args)})'
    else:
        text = t.name
    if t.nullable:
        text = f'Nullable({text})'
    if t.low_cardinality:
        text = f'LowCardinality({text})'
    return text


def _name(name: str) -> str:
    return f'`{name}`'


# models


def _quote(label: str) -> str:
    return "'" + label.replace('\\', '\\\\').replace("'", "\\'") + "'"


def _primitive(node: Node, path: str, low_cardinality: Set[str]) -> CHType:
    """The non-null type of a primitive: its dtype's, LowCardinality where `low_cardinality` (a view's) names it."""
    return replace(_dtype_type(node, path), low_cardinality=path in low_cardinality)


def _dtype_type(node: Node, path: str) -> CHType:
    """The non-null type of a primitive's polars dtype."""
    dtype = node.dtype
    if isinstance(dtype, pl.Enum):
        categories = dtype.categories.to_list()
        if len(categories) > _ENUM8_MAX:
            raise ValueError(f'{path or "value"}: {len(categories)} Enum categories do not fit Enum8')
        return CHType('Enum8', args=tuple(f'{_quote(c)} = {i}' for i, c in enumerate(categories, 1)))
    name = type(dtype).__name__
    if dtype.is_integer() and node.constraints.allowed is not None:
        return _integer_enum(node.constraints.allowed, path)
    if dtype.is_integer():
        return CHType(_integer_type(node, name, path))
    return CHType(_POLARS_NAMES.get(name, name))


def _integer_enum(values: tuple[str | int, ...], path: str) -> CHType:
    """An integer `Literal`'s `Enum8`, each value labelled by itself."""
    if not all(isinstance(v, int) and _ENUM8_MIN <= v <= _ENUM8_MAX for v in values):
        raise ValueError(f'{path or "value"}: Literal values {values} do not fit Enum8')
    return CHType('Enum8', args=tuple(f"'{v}' = {v}" for v in values))


def _integer_type(node: Node, dtype: str, path: str) -> str:
    """An integer's ClickHouse type from its bounds and dtype.

    It is unsigned when its lower bound is `>= 0` or its dtype unsigned, and as narrow as its two bounds allow; with
    a bound missing, it is as wide as its dtype.

    Raises:
        ValueError: if the bounds fit no 64-bit integer.
    """
    c = node.constraints
    ge, gt, le, lt = (v if isinstance(v, int | float) else None for v in (c.ge, c.gt, c.le, c.lt))
    lower = math.ceil(ge) if ge is not None else math.floor(gt) + 1 if gt is not None else None
    upper = math.floor(le) if le is not None else math.ceil(lt) - 1 if lt is not None else None
    if dtype.startswith('U'):
        lower = max(lower or 0, 0)
    unsigned = lower is not None and lower >= 0
    prefix = 'UInt' if unsigned else 'Int'
    if lower is None or upper is None:
        return f'{prefix}{int(dtype.removeprefix("U").removeprefix("Int"))}'
    for width in _WIDTHS:
        low, high = (0, 2**width - 1) if unsigned else (-(2 ** (width - 1)), 2 ** (width - 1) - 1)
        if low <= lower and upper <= high:
            return f'{prefix}{width}'
    raise ValueError(f'{path or "value"}: bounds [{lower}, {upper}] fit no 64-bit integer')


def _type(node: Node, force: bool, path: str, low_cardinality: Set[str]) -> CHType:
    if node.kind == 'list':
        assert node.element is not None
        return CHType('Array', element=_type(node.element, False, f'{path}[]', low_cardinality))
    if node.kind == 'struct':
        inner = force or node.nullable
        return CHType(
            'Tuple',
            fields=tuple((f.name, _type(f.node, inner, f'{path}/{f.name}', low_cardinality)) for f in node.fields),
        )
    return replace(_primitive(node, path, low_cardinality), nullable=node.nullable or force)


def columns(model: type[DatasetModel]) -> list[tuple[str, CHType]]:
    """The model's top-level columns and their landing types, in model order; a served view's `low_cardinality` taken.

    Raises:
        ValueError: if a `low_cardinality` path is not a string primitive of the view.
    """
    spec = dataset_spec(model)
    low_cardinality = model.clickhouse.low_cardinality if model.clickhouse is not None else frozenset()
    strings = {path for path, node in walk(spec) if node.kind == 'primitive' and node.dtype == pl.String}
    if unknown := sorted(low_cardinality - strings):
        raise ValueError(f'{model.dataset_name}: low_cardinality paths {unknown} are not string primitives')
    return [(f.name, _type(f.node, False, f.name, low_cardinality)) for f in spec.fields]


def _create_table(table: str, cols: Sequence[tuple[str, CHType]], engine: str = 'Log', *, replace: bool = False) -> str:
    """`CREATE TABLE IF NOT EXISTS` for the columns, identifiers backtick-quoted; plain `CREATE TABLE` for `replace`."""
    body = ', '.join(f'{_name(name)} {render(t)}' for name, t in cols)
    exists = '' if replace else 'IF NOT EXISTS '
    return f'CREATE TABLE {exists}{_name(table)} ({body}) ENGINE = {engine}'


# served views


def served_views(product: str | None = None) -> dict[str, type[DatasetModel]]:
    """Every served view model (`clickhouse` set), by `dataset_name`; for `product`, only the views it loads.

    Raises:
        ValueError: if an output model declares `clickhouse`.
    """
    if outputs := sorted(name for name, model in discover_datasets().items() if model.clickhouse is not None):
        raise ValueError(f'output models {outputs} declare clickhouse: only a view is served')
    return {
        name: model
        for name, model in sorted(discover_models().items())
        if model.clickhouse is not None and (product is None or product in model.products)
    }


def _serving(model: type[DatasetModel]) -> Serving:
    if model.clickhouse is None:
        raise ValueError(f'{model.dataset_name} is not a served view')
    return model.clickhouse


def _landing_table(model: type[DatasetModel]) -> str:
    """The landing table a view loads into: `<dataset_name>_log`."""
    return f'{model.dataset_name}_log'


def input_dir(model: type[DatasetModel]) -> str:
    """The folder a view loads from, under the synced release data: `view/<dataset_name>`."""
    return f'view/{model.dataset_name}'


def landing_ddl(model: type[DatasetModel]) -> str:
    """`CREATE TABLE` of the view's landing table, a Log table of its columns."""
    return _create_table(_landing_table(model), columns(model))


def _rocksdb_key(model: type[DatasetModel]) -> str:
    """The RocksDB key of a view's table: the model's one `PrimaryKey` column."""
    key = dataset_spec(model).primary_key
    if len(key) != 1:
        raise ValueError(f'{model.dataset_name}: rocksdb needs one PrimaryKey column, found {key or "none"}')
    return key[0]


#: A RocksDB table is filled in this many inserts, one per hash bucket of its key, which bounds each insert's memory.
ROCKSDB_BUCKETS = 16


def _table_sql(model: type[DatasetModel]) -> list[str]:
    """The statements that rebuild a view's table, named `dataset_name`, from its landing table.

    A RocksDB table is keyed on the model's `PrimaryKey` and filled in `ROCKSDB_BUCKETS` inserts by `cityHash64` of
    the key. A MergeTree table's primary key is its sort key; it allows a nullable key when an `order_by` or projection
    column is nullable, gets its projections before the insert, which builds them, and is optimised after it. The
    statements drop the table first, so a re-run leaves one copy of the rows.
    """
    serving, table, cols = _serving(model), model.dataset_name, columns(model)
    if serving.engine == 'rocksdb':
        engine = f'EmbeddedRocksDB() PRIMARY KEY {_name(_rocksdb_key(model))}'
    else:
        engine = f'MergeTree() ORDER BY ({_names(serving.order_by)})'
        keys = {*serving.order_by, *(c for _, order_by in serving.projections for c in order_by)}
        if any(t.nullable for name, t in cols if name in keys):
            engine += ' SETTINGS allow_nullable_key = 1'
    select = _names([name for name, _ in cols])
    insert = f'INSERT INTO {_name(table)} SELECT {select} FROM {_name(_landing_table(model))}'  # noqa: S608 quoted identifiers
    statements = [f'DROP TABLE IF EXISTS {_name(table)} SYNC', _create_table(table, cols, engine, replace=True)]
    statements += [
        f'ALTER TABLE {_name(table)} ADD PROJECTION {_name(name)} (SELECT * ORDER BY ({_names(order_by)}))'
        for name, order_by in serving.projections
    ]
    if serving.engine == 'rocksdb':
        key = _name(_rocksdb_key(model))
        statements += [f'{insert} WHERE cityHash64({key}) % {ROCKSDB_BUCKETS} = {i}' for i in range(ROCKSDB_BUCKETS)]
    else:
        statements += [insert, f'OPTIMIZE TABLE {_name(table)} FINAL']
    return statements


def _dictionary_sql(d: ClickHouseDictionary, table: str, cols: Sequence[tuple[str, CHType]]) -> str:
    """`CREATE DICTIONARY` over the table `table`; `cols` are the table's own. Renames go through EXPRESSION.

    Columns take their source's type without LowCardinality, which dictionaries do not accept.
    """
    types = dict(cols)
    parts = []
    for name in (d.key, *d.attributes):
        source = d.source_columns.get(name, name)
        expression = f' EXPRESSION {_name(source)}' if source != name else ''
        parts.append(f'{_name(name)} {render(replace(types[source], low_cardinality=False))}{expression}')
    return (
        f'CREATE OR REPLACE DICTIONARY {_name(d.name)} ({", ".join(parts)}) PRIMARY KEY {_name(d.key)} '
        f"SOURCE(CLICKHOUSE(TABLE '{table}')) LAYOUT(COMPLEX_KEY_HASHED()) LIFETIME(0)"
    )


def _drop_dictionary_sql(d: ClickHouseDictionary) -> str:
    """Drops the dictionary; run it before `_table_sql` on the source table, which ClickHouse will not drop under it."""
    return f'DROP DICTIONARY IF EXISTS {_name(d.name)} SYNC'


#: per view, the dictionaries an earlier pos built over its table, dropped so a rebuild can drop the table
RETIRED_DICTIONARIES: Mapping[str, tuple[str, ...]] = {
    'biosample_view': ('biosample_names',),
    'so_view': ('sequence_ontology',),
    'target_view': ('target_symbols',),
}


def _served_sql(model: type[DatasetModel]) -> list[str]:
    """The statements that build a view's table and dictionaries from its filled landing table, then drop it."""
    dictionaries, cols = _serving(model).dictionaries, columns(model)
    return [
        *(f'DROP DICTIONARY IF EXISTS {_name(name)} SYNC' for name in RETIRED_DICTIONARIES.get(model.dataset_name, ())),
        *(_drop_dictionary_sql(d) for d in dictionaries),
        *_table_sql(model),
        *(_dictionary_sql(d, model.dataset_name, cols) for d in dictionaries),
        f'DROP TABLE {_name(_landing_table(model))} SYNC',
    ]


def _unique_key(model: type[DatasetModel]) -> str | None:
    """The column a view's rows are unique in: the RocksDB key, or a MergeTree view's one `PrimaryKey` column."""
    if _serving(model).engine == 'rocksdb':
        return _rocksdb_key(model)
    key = dataset_spec(model).primary_key
    return key[0] if len(key) == 1 else None


def _uniqueness_sql(model: type[DatasetModel], key: str) -> str:
    """A query that throws when the view's key repeats in its landing table.

    It reads the landing table: RocksDB keeps the last row of a repeated key, so the table itself never repeats one;
    a MergeTree table keeps every copy. A NULL key counts as a value.
    """
    table = model.dataset_name
    return (
        f"SELECT throwIf(count() != uniqExact(tuple({_name(key)})), 'duplicate {key} in {table}') "  # noqa: S608 declared names
        f'FROM {_name(_landing_table(model))}'
    )


@dataclass(frozen=True)
class LoadSql:
    """The SQL that loads a served view, in the order it runs.

    Attributes:
        landing: the landing table the view's parquet is inserted into.
        create: drop and create the landing table.
        checks: queries that throw when the landing rows cannot be served (a repeated key: the RocksDB key, or a
            MergeTree view's one `PrimaryKey` column).
        build: build the view's table and dictionaries from the landing table, then drop it; a re-run leaves one copy.
        count: counts the served rows, where that is cheap (MergeTree); None for RocksDB.
    """

    landing: str
    create: tuple[str, ...]
    checks: tuple[str, ...]
    build: tuple[str, ...]
    count: str | None


def load_sql(model: type[DatasetModel]) -> LoadSql:
    """The SQL that loads a served view.

    Raises:
        ValueError: if the model is not a served view, or a RocksDB view has not one `PrimaryKey` column.

    A view with one `PrimaryKey` column is checked for a repeated key whatever its engine.
    """
    rocksdb = _serving(model).engine == 'rocksdb'
    landing = _landing_table(model)
    key = _unique_key(model)
    return LoadSql(
        landing=landing,
        create=(f'DROP TABLE IF EXISTS {_name(landing)} SYNC', landing_ddl(model)),
        checks=(_uniqueness_sql(model, key),) if key else (),
        build=tuple(_served_sql(model)),
        count=None if rocksdb else f'SELECT count() FROM {_name(model.dataset_name)}',  # noqa: S608 quoted identifier
    )


def _names(names: Sequence[str]) -> str:
    return ', '.join(_name(n) for n in names)


# fixtures

#: Fixture id values are `id-<n>`: a view's own key takes `id-0`, `id-1`, ..., every other id column (`id` or
#: `<x>Id`, a string) cycles through the first `FIXTURE_ID_SPAN`, so a lookup of `id-0` finds rows in every view.
FIXTURE_ID_SPAN = 3


def _string(t: CHType) -> bool:
    return t.name == 'String' and not t.args


def _fixture_value(name: str, t: CHType, key: bool) -> str | None:
    """The fixture expression replacing a generated column: a key's unique value, an id's cycling one, else None."""
    if key:
        number = 'rowNumberInAllBlocks()'
        return f"concat('id-', toString({number}))" if _string(t) else number
    if _string(t) and (name == 'id' or name.endswith('Id')):
        return f"concat('id-', toString(rowNumberInAllBlocks() % {FIXTURE_ID_SPAN}))"
    return None


def fixture_sql(model: type[DatasetModel], rows: int, seed: int = 1) -> str:
    """Inserts `rows` generated rows into the view's landing table, the same for the same `seed` on every server.

    Values are `generateRandom`'s (a few percent of a Nullable column NULL), except the ids: see `FIXTURE_ID_SPAN`.
    A view's unique key (`_unique_key`) is unique.
    """
    cols = columns(model)
    keys = {key} if (key := _unique_key(model)) else set()
    structure = ', '.join(f'{_name(name)} {render(t)}' for name, t in cols)
    literal = structure.replace('\\', '\\\\').replace("'", "\\'")
    fixed = [(name, _fixture_value(name, t, name in keys)) for name, t in cols]
    replaced = ', '.join(f'{value} AS {_name(name)}' for name, value in fixed if value is not None)
    replace = f' REPLACE ({replaced})' if replaced else ''
    return (
        f'INSERT INTO {_name(_landing_table(model))} SELECT *{replace} '  # noqa: S608 generated names
        f"FROM generateRandom('{literal}', {seed}, 12, 3) LIMIT {rows}"
    )


def create_sql(product: str, fixture_rows: int = 0) -> list[str]:
    """The statements that create every served view of `product` and its dictionaries, through the load's own SQL.

    The views are empty, or hold `fixture_rows` fixture rows each (`fixture_sql`).
    """
    statements: list[str] = []
    for model in served_views(product).values():
        sql = load_sql(model)
        statements += [*sql.create, *([fixture_sql(model, fixture_rows)] if fixture_rows else []), *sql.build]
    return statements


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Print the generated ClickHouse landing DDL of the served views, or a test bed of a product.'
    )
    parser.add_argument('dataset', nargs='?', help='a served view')
    parser.add_argument('--all', action='store_true', help='every served view of the product')
    parser.add_argument('--product', default='platform', choices=('platform', 'ppp'))
    parser.add_argument(
        '--create', action='store_true', help="the SQL that creates the product's served views and dictionaries"
    )
    parser.add_argument('--rows', type=int, default=0, help='with --create: fixture rows per view (fixture_sql)')
    parser.add_argument(
        '--indices', action='store_true', help="the product's OpenSearch indices, {name: mappings} as JSON"
    )
    args = parser.parse_args()
    if args.create or args.indices:
        if args.dataset or args.all or (args.create and args.indices):
            parser.error('--create and --indices take only --product (and --rows)')
        if args.create:
            sys.stdout.write(''.join(f'{statement};\n' for statement in create_sql(args.product, args.rows)))
        else:
            from pos.opensearch_indices import indices

            body = {i.name: json.loads(i.mappings.read_text()) for i in indices(args.product).values()}
            sys.stdout.write(json.dumps(body, indent=1) + '\n')
        return
    if bool(args.dataset) == args.all:
        parser.error('give one dataset or --all')
    views = served_views()
    if args.dataset and args.dataset not in views:
        parser.error(f'no served view {args.dataset}')
    models = list(served_views(args.product).values()) if args.all else [views[args.dataset]]
    sys.stdout.write(''.join(f'{landing_ddl(model)};\n' for model in models))
