"""What the metadata measures on the data: files, rows, column statistics and reference coverage.

A measurement that fails (a column the data lacks, say) is logged and left out, not raised: the document
describes the release as it is.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import polars as pl
from loguru import logger

_STEP = re.compile(r'\[\]|/[^/\[]+')

#: Types whose distinct values are counted, and those with a minimum and maximum.
_DISTINCT = {'string', 'integer', 'boolean', 'date'}
_ORDERED = {'integer', 'float', 'date'}

#: The statistics measured, as `Statistics` names them.
_STATISTICS = ('nulls', 'distinct', 'min', 'max', 'emptyLists', 'minItems', 'maxItems')


def top_column(path: str) -> str:
    """The top-level column a path is in."""
    return re.split(r'[/\[]', path, maxsplit=1)[0]


def value_expr(path: str) -> pl.Expr:
    """The values at `path`: a list's items exploded, a struct's field taken."""
    column = top_column(path)
    expr = pl.col(column)
    for step in _STEP.findall(path[len(column) :]):
        expr = expr.explode() if step == '[]' else expr.struct.field(step[1:])
    return expr


def parquet_files(folder: Path) -> list[Path]:
    """The parquet files of a dataset folder, partition folders included, sorted."""
    return sorted(folder.rglob('*.parquet'))


def scan(folder: Path) -> pl.LazyFrame:
    """The dataset in `folder`, hive partitions read as columns."""
    return pl.scan_parquet(folder / '**' / '*.parquet', hive_partitioning=True)


def sha256(path: Path) -> str:
    """The SHA-256 of a file, hex."""
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def files(folder: Path) -> list[dict[str, Any]]:
    """The file entries of a dataset folder: path relative to it, size and checksum."""
    return [
        {'path': path.relative_to(folder).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha256(path)}
        for path in parquet_files(folder)
    ]


def rows(lazy: pl.LazyFrame) -> int:
    """The number of rows."""
    return lazy.select(pl.len()).collect(engine='streaming').item()


def schema_drift(lazy: pl.LazyFrame, expected: pl.Schema) -> list[str]:
    """The columns whose stored type differs from the model's, or that only one side has."""
    actual = lazy.collect_schema()
    return sorted(name for name in set(expected) | set(actual) if expected.get(name) != actual.get(name))


def add_statistics(dataset: str, lazy: pl.LazyFrame, columns: list[dict[str, Any]]) -> None:
    """Set `statistics` on every column entry, in one pass over each top-level column.

    Null where they could not be measured, a column the data lacks among them.
    """
    by_column: dict[str, list[dict[str, Any]]] = {}
    for column in columns:
        by_column.setdefault(top_column(column['path']), []).append(column)
    for top, entries in by_column.items():
        aggs = []
        for i, column in enumerate(entries):
            values = value_expr(column['path'])
            aggs.append(values.null_count().alias(f'{i}/nulls'))
            if column['type'] in _DISTINCT:
                aggs.append(values.drop_nulls().cast(pl.String).n_unique().alias(f'{i}/distinct'))
            if column['type'] in _ORDERED:
                aggs += [values.min().cast(pl.String).alias(f'{i}/min'), values.max().cast(pl.String).alias(f'{i}/max')]
            if column['type'] == 'list':
                items = values.list.len()
                aggs += [
                    (items == 0).sum().alias(f'{i}/emptyLists'),
                    items.min().alias(f'{i}/minItems'),
                    items.max().alias(f'{i}/maxItems'),
                ]
        try:
            measured = lazy.select(aggs).collect(engine='streaming').row(0, named=True)
        except pl.exceptions.PolarsError as error:
            logger.warning(f'[{dataset}]: no statistics of {top}: {error}')
            measured = {}
        for i, column in enumerate(entries):
            stats = {k: measured[f'{i}/{k}'] for k in _STATISTICS if f'{i}/{k}' in measured}
            if stats and column.get('values') is not None:
                counts = value_counts(dataset, lazy, column)
                if counts is not None:
                    stats['valueCounts'] = counts
            column['statistics'] = stats or None


def value_counts(dataset: str, lazy: pl.LazyFrame, column: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The occurrences of each value of a column with `values`: the allowed ones in order, then any other.

    Counted in a query of its own, which streams: one over the main pass would not. Values compare as strings,
    so a vocabulary stored as plain strings counts like an Enum. None when the count failed.
    """
    try:
        observed = dict(
            lazy
            .select(value_expr(column['path']).cast(pl.String).alias('value'))
            .drop_nulls()
            .group_by('value')
            .len()
            .collect(engine='streaming')
            .iter_rows()
        )
    except pl.exceptions.PolarsError as error:
        logger.warning(f'[{dataset}]: no value counts of {column["path"]}: {error}')
        return None
    counts = [{'value': value['value'], 'count': observed.pop(value['value'], 0)} for value in column['values']]
    if observed:
        logger.warning(f'[{dataset}]: {column["path"]} holds values outside its set: {sorted(observed)}')
    return counts + [{'value': value, 'count': count} for value, count in sorted(observed.items())]


def references(dataset: str, columns: list[dict[str, Any]], lazies: dict[str, pl.LazyFrame]) -> list[dict[str, Any]]:
    """The references of a dataset's columns, each with the distinct values missing from the referenced column.

    `missing` is null when the referenced dataset is not in `lazies`, or the check failed.
    """
    out = []
    for column in columns:
        target = column.get('reference')
        if target is None:
            continue
        missing = None
        if target['dataset'] in lazies:
            keys = lazies[target['dataset']].select(value_expr(target['column']).alias('k')).unique()
            values = lazies[dataset].select(value_expr(column['path']).alias('k')).drop_nulls().unique()
            try:
                missing = values.join(keys, on='k', how='anti').select(pl.len()).collect(engine='streaming').item()
            except pl.exceptions.PolarsError as error:
                logger.warning(f'[{dataset}]: reference from {column["path"]} not checked: {error}')
        if missing:
            logger.warning(
                f'[{dataset}]: {missing} distinct {column["path"]} values not in {target["dataset"]}.{target["column"]}'
            )
        out.append({
            'column': column['path'],
            'referencedDataset': target['dataset'],
            'referencedColumn': target['column'],
            'strict': target['strict'],
            'missing': missing,
        })
    return out
