"""Profile the release's datasets against their models, for metadata and AI context.

For every modelled output dataset, one row per value of the model (`walk` paths, nested values
included) is written into `PROFILE_SCHEMA`:

* how often the value is populated: `count`, `nullCount`, `nullFraction`;
* how many values it takes: `distinctCount`, `distinctRatio`;
* how those values concentrate: `topValue`, `topShare`, `topValues`, `other`;
* where numbers and dates sit: `min`, `max`, `p25`, `p50`, `p75`, `p90`, `p99`;
* how long lists are: `meanElements`, `p95Elements`.

A path counts slots: one per row for a column, a struct or a list node; one per element for
`column[]` and everything below it. A primitive path with at most `VALUE_LIMIT` distinct values
gets exact counts and its value counts; a wider one gets an approximate `distinctCount` (HyperLogLog)
and no value counts. A column missing from the data, or whose data does not have the shape the model
describes, fails the dataset: the profile is written alongside the release it describes, by the same
models.

Each dataset is read one column at a time, lazily, so memory stays bounded whatever its size::

    uv run python -m pts.schemas.dataset.profile ../work/output ../work/profiles
"""

from __future__ import annotations

import io
import json
import re
import sys
from collections.abc import Sequence
from typing import Any

import polars as pl
from loguru import logger
from ot_datamodels.base import DatasetModel
from ot_datamodels.discovery import discover_datasets
from ot_datamodels.spec import Node, dataset_spec, walk
from otter.storage.synchronous.handle import StorageHandle
from otter.util.errors import NotFoundError

from pts.transformers.utils.dataset import list_parts

#: Most value counts kept in `topValues`; `other` holds the rest.
MAX_VALUES = 20

#: A primitive path with at most this many distinct values gets exact value counts.
VALUE_LIMIT = 100

#: The quantiles of numeric and temporal values, written as `p25` ... `p99`.
QUANTILES = (0.25, 0.5, 0.75, 0.9, 0.99)

PROFILE_SCHEMA = pl.Schema({
    'dataset': pl.String,
    'path': pl.String,
    'kind': pl.String,
    'count': pl.Int64,
    'nullCount': pl.Int64,
    'nullFraction': pl.Float64,
    'distinctCount': pl.Int64,
    'distinctRatio': pl.Float64,
    'min': pl.String,
    'max': pl.String,
    'p25': pl.String,
    'p50': pl.String,
    'p75': pl.String,
    'p90': pl.String,
    'p99': pl.String,
    'topValue': pl.String,
    'topShare': pl.Float64,
    'topValues': pl.String,
    'other': pl.Int64,
    'meanElements': pl.Float64,
    'p95Elements': pl.Float64,
})

_STEP = re.compile(r'\[\]|/[^/\[]+')


def _column(path: str) -> str:
    """The top-level column of a `walk` path."""
    return re.split(r'[/\[]', path, maxsplit=1)[0]


def _value(path: str) -> pl.Expr:
    """The values at a `walk` path: a list level explodes to its elements, a struct field is taken.

    `keep_nulls=False` keeps null elements and drops null lists: a null list has no elements, so it
    adds no slot to `column[]`; null elements are slots, counted by `nullCount`.
    """
    column = _column(path)
    expr = pl.col(column)
    for step in _STEP.findall(path[len(column) :]):
        expr = (
            expr.list.explode(empty_as_null=False, keep_nulls=False)
            if step == '[]'
            else expr.struct.field(step[1:])
        )
    return expr


def _quantile_name(quantile: float) -> str:
    """The column name of a quantile, e.g. `p25` for 0.25."""
    return f'p{round(quantile * 100)}'


def _empty_row(dataset: str, path: str, kind: str) -> dict[str, Any]:
    """A profile row with no statistics yet."""
    return {
        'dataset': dataset,
        'path': path,
        'kind': kind,
        'count': None,
        'nullCount': None,
        'nullFraction': None,
        'distinctCount': None,
        'distinctRatio': None,
        'min': None,
        'max': None,
        'p25': None,
        'p50': None,
        'p75': None,
        'p90': None,
        'p99': None,
        'topValue': None,
        'topShare': None,
        'topValues': None,
        'other': None,
        'meanElements': None,
        'p95Elements': None,
    }


def _column_profile(
    lazy: pl.LazyFrame,
    dataset: str,
    paths: Sequence[tuple[str, Node]],
) -> list[dict[str, Any]]:
    """The profile rows of one top-level column and everything nested in it.

    The first pass computes every scalar statistic of every path in one select; the second lists the
    value counts of the primitive paths with at most `VALUE_LIMIT` distinct values.
    """
    aggregates: list[pl.Expr] = []
    for i, (path, node) in enumerate(paths):
        expr = _value(path)
        aggregates += [expr.len().alias(f'{i}/len'), expr.null_count().alias(f'{i}/nulls')]
        if node.kind == 'list':
            lengths = expr.list.len()
            aggregates += [
                lengths.mean().alias(f'{i}/mean'),
                lengths.quantile(0.95, interpolation='linear').alias(f'{i}/p95'),
            ]
        if node.kind == 'primitive':
            if node.dtype.is_numeric() or node.dtype.is_temporal():
                aggregates += [
                    expr.min().alias(f'{i}/min'),
                    expr.max().alias(f'{i}/max'),
                ]
                aggregates += [
                    expr.quantile(quantile, interpolation='linear').alias(f'{i}/{_quantile_name(quantile)}')
                    for quantile in QUANTILES
                ]
            aggregates.append(expr.approx_n_unique().alias(f'{i}/distinct'))
    stats = lazy.select(aggregates).collect(engine='streaming').row(0, named=True)

    counts: dict[int, pl.DataFrame] = {}
    for i, (path, node) in enumerate(paths):
        if node.kind == 'primitive' and (stats[f'{i}/distinct'] or 0) <= VALUE_LIMIT:
            counts[i] = (
                lazy
                .select(_value(path).cast(pl.String).alias('value'))
                .drop_nulls()
                .group_by('value')
                .agg(pl.len().alias('count'))
                .sort(['count', 'value'], descending=[True, False])
                .collect(engine='streaming')
            )
    return [
        _row(dataset, path, node, i, stats, counts.get(i))
        for i, (path, node) in enumerate(paths)
    ]


def _row(
    dataset: str,
    path: str,
    node: Node,
    index: int,
    stats: dict[str, Any],
    counts: pl.DataFrame | None,
) -> dict[str, Any]:
    """One profile row: the statistics of one path."""
    row = _empty_row(dataset, path, node.kind)
    count = int(stats[f'{index}/len'])
    nulls = int(stats[f'{index}/nulls'])
    row['count'] = count
    row['nullCount'] = nulls
    row['nullFraction'] = _float_stat(nulls / count) if count else None
    if node.kind == 'list':
        row['meanElements'] = _float_stat(stats[f'{index}/mean'])
        row['p95Elements'] = _float_stat(stats[f'{index}/p95'])
    if node.kind == 'primitive':
        non_null = count - nulls
        if counts is not None:
            values = counts['value'].to_list()
            frequencies = [int(frequency) for frequency in counts['count'].to_list()]
            distinct = len(values)
            row['distinctCount'] = distinct
            row['distinctRatio'] = _float_stat(distinct / non_null) if non_null else None
            top = [
                {'value': value, 'count': frequency}
                for value, frequency in zip(values[:MAX_VALUES], frequencies[:MAX_VALUES], strict=True)
            ]
            row['topValues'] = json.dumps(top, ensure_ascii=False, separators=(',', ':'))
            row['other'] = non_null - sum(item['count'] for item in top)
            if values:
                row['topValue'] = values[0]
                row['topShare'] = _float_stat(frequencies[0] / non_null)
        else:
            distinct = min(int(stats[f'{index}/distinct']), non_null)
            row['distinctCount'] = distinct
            row['distinctRatio'] = _float_stat(distinct / non_null) if non_null else None
        if node.dtype.is_numeric() or node.dtype.is_temporal():
            row['min'] = _number_text(stats[f'{index}/min'])
            row['max'] = _number_text(stats[f'{index}/max'])
            for quantile in QUANTILES:
                row[_quantile_name(quantile)] = _number_text(stats[f'{index}/{_quantile_name(quantile)}'])
    return row


def _float_stat(value: float | None) -> float | None:
    """A float statistic to four significant digits, e.g. 0.01067683... -> 0.01068."""
    if value is None:
        return None
    return float(f'{value:.4g}')


def _number_text(value: Any) -> str | None:
    """A statistic as compact text: integers bare, floats to four significant digits, dates ISO."""
    if value is None:
        return None
    if hasattr(value, 'isoformat'):
        return value.isoformat()
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    number = float(value)
    if number.is_integer() and abs(number) < 1e16:
        return str(int(number))
    text = f'{number:.4g}'
    mantissa, _, exponent = text.partition('e')
    return f'{mantissa}e{int(exponent)}' if exponent else text


def field_profile(path: str, model: type[DatasetModel]) -> pl.DataFrame:
    """Profile one dataset folder (or one parquet file) against its model.

    Args:
        path: the dataset: a directory of parquet parts, or a single parquet file. Local or remote.
        model: the dataset model whose values are profiled.

    Returns:
        One row per `walk` path, in `PROFILE_SCHEMA`, in model order.

    Raises:
        ValueError: if a modelled column is missing from the data, or has another shape than the
            model describes.
    """
    spec = dataset_spec(model)
    lazy = pl.scan_parquet(list_parts(path, '*.parquet'))
    by_column: dict[str, list[tuple[str, Node]]] = {}
    for value_path, node in walk(spec):
        by_column.setdefault(_column(value_path), []).append((value_path, node))

    rows: list[dict[str, Any]] = []
    for column, paths in by_column.items():
        try:
            rows += _column_profile(lazy, model.dataset_name, paths)
        except pl.exceptions.PolarsError as error:
            msg = f'{model.dataset_name}: column {column} does not match the data: {error}'
            raise ValueError(msg) from error
    return pl.DataFrame(rows, schema=PROFILE_SCHEMA)


def _write(frame: pl.DataFrame, path: str) -> None:
    """Write `frame` as one upload: polars flushes a writer mid-file, which a GCS upload rejects."""
    buffer = io.BytesIO()
    frame.write_parquet(buffer)
    try:
        StorageHandle(path).write(buffer.getvalue())
    except Exception as error:
        raise RuntimeError(f'could not write {path}: {error}') from error


def _exists(path: str) -> bool:
    """Whether `path` is a directory on storage."""
    try:
        return StorageHandle(path).stat().is_dir
    except NotFoundError:
        return False


def profile_release(
    output_dir: str,
    profile_dir: str,
    *,
    names: Sequence[str] | None = None,
) -> list[str]:
    """Profile every modelled dataset found under `output_dir` into `profile_dir`.

    Dataset `x` is read from `<output_dir>/x` and written to `<profile_dir>/x.parquet`; the profiles
    of every dataset are combined into `<profile_dir>/profile.parquet`. A model with no folder under
    `output_dir` is skipped.

    Args:
        output_dir: the release's output folder, holding one folder per dataset. Local or remote.
        profile_dir: the folder to write the profiles to. Local or remote.
        names: profile only these datasets; every modelled dataset found when None.

    Returns:
        The names of the datasets profiled, sorted.

    Raises:
        ValueError: if `names` holds a name with no dataset model.
        RuntimeError: if a dataset folder found could not be profiled; the others are still written.
    """
    models = discover_datasets()
    if names is not None:
        unknown = sorted(set(names) - set(models))
        if unknown:
            raise ValueError(f'no dataset model for {unknown}')
        selected = [(name, models[name]) for name in names]
    else:
        selected = sorted(models.items())

    output_dir = output_dir.rstrip('/')
    profile_dir = profile_dir.rstrip('/')
    frames: list[pl.DataFrame] = []
    profiled: list[str] = []
    failed: list[str] = []
    for name, model in selected:
        location = f'{output_dir}/{name}'
        if not _exists(location):
            logger.info('skipping {}: no dataset at {}', name, location)
            continue
        try:
            frame = field_profile(location, model)
        except Exception:  # one bad dataset must not lose the rest of the release
            logger.exception('{}: failed to profile', name)
            failed.append(name)
            continue
        _write(frame, f'{profile_dir}/{name}.parquet')
        frames.append(frame)
        profiled.append(name)
    if frames:
        _write(pl.concat([PROFILE_SCHEMA.to_frame(), *frames]), f'{profile_dir}/profile.parquet')
    if failed:
        raise RuntimeError(f'could not profile {", ".join(sorted(failed))}')
    return sorted(profiled)


def main(argv: list[str]) -> int:
    """Profile modelled datasets under an output directory: `<output_dir> <profile_dir> [dataset ...]`."""
    if len(argv) < 2:
        print(  # noqa: T201
            'usage: python -m pts.schemas.dataset.profile <output_dir> <profile_dir> [dataset ...]',
            file=sys.stderr,
        )
        return 2
    output_dir, profile_dir, names = argv[0], argv[1], argv[2:] or None
    if names is not None:
        unknown = sorted(set(names) - set(discover_datasets()))
        if unknown:
            print(f'no dataset model for {unknown}', file=sys.stderr)  # noqa: T201
            return 2
    try:
        profiled = profile_release(output_dir, profile_dir, names=names)
    except RuntimeError as error:
        print(f'{error}; see the log above', file=sys.stderr)  # noqa: T201
        return 1
    print(f'{len(profiled)} dataset(s) profiled into {profile_dir}')  # noqa: T201
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
