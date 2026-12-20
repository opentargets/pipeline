"""Copy a served output into its view: the columns of the view model, in model order, selected from the output.

The view is the model whose `dataset_name` is the destination's basename, as pos names a view's `input_dir`.
With the setting `drop_nulls: true`, a source row null in a column the view declares non-nullable is left out.
A view with `labels` takes its output as source `output` and each label's output by dataset name; each label is the
labelled output's field joined on the view's key column, null when that output has no row for the id.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, NamedTuple

import polars as pl
from google.cloud import storage
from loguru import logger
from ot_datamodels.base import DatasetModel
from ot_datamodels.discovery import VIEWS_PACKAGE, discover_models
from ot_datamodels.spec import dataset_spec
from otter.config.model import Config

from pts.schemas.dataset.validate import validate_dataset
from pts.transformers.utils.dataset import scan_dataset, write_dataset


def view_model(destination: str) -> type[DatasetModel]:
    """The view model whose dataset name is the basename of `destination`.

    Raises:
        ValueError: if the basename names no view model.
    """
    name = Path(str(destination)).name
    models = discover_models([VIEWS_PACKAGE])
    if name not in models:
        raise ValueError(f'{name!r} (from {destination}) names no view model')
    return models[name]


def clear_destination(destination: str) -> None:
    """Delete the directory at `destination`, local or `gs://`; a missing one is fine.

    otter's `check_destination` clears only a local file and `StorageHandle` has no delete.
    """
    if destination.startswith('gs://'):
        bucket, _, prefix = destination.removeprefix('gs://').partition('/')
        for blob in storage.Client().bucket(bucket).list_blobs(prefix=prefix.rstrip('/') + '/'):
            blob.delete()
    else:
        shutil.rmtree(destination, ignore_errors=True)


def _sources(model: type[DatasetModel], source: str | dict[str, str]) -> dict[str, str]:
    """The output under `output` and each label's output by dataset name."""
    if not model.labels:
        if not isinstance(source, str):
            raise ValueError(f'{model.__name__} has no labels: its source is the output alone')
        return {'output': str(source)}
    if not isinstance(source, dict):
        raise TypeError(f'{model.__name__} has labels: its source names the output and each label output')
    missing = sorted({'output', *(label.output.dataset_name for label in model.labels.values())} - set(source))
    if missing:
        raise ValueError(f'{model.__name__}: no source for {missing}')
    return {name: str(path) for name, path in source.items()}


def label_frames(model: type[DatasetModel], sources: dict[str, str]) -> dict[str, tuple[str, pl.LazyFrame]]:
    """Per label of `model`, by path: its key and the frame of `key`, `<path>` read from the label's output."""
    frames = {}
    for column, label in model.labels.items():
        output, field, key = label.output, label.field, label.key
        (primary_key,) = dataset_spec(output).primary_key
        labels = scan_dataset(sources[output.dataset_name])
        frames[column] = (key, labels.select(pl.col(primary_key).alias(key), pl.col(field).alias(column)))
    return frames


def join_labels(frame: pl.LazyFrame, labels: dict[str, tuple[str, pl.LazyFrame]]) -> pl.LazyFrame:
    """`frame` with each label, in order; null where the key has no label row.

    A top-level label with a top-level key is left-joined on. Any other key is looked up value by value in the
    label frame, collected, and gives a list per list on the way below the label's parent, `[]` where a list is
    null. A label inside a column (`a[]/label`) is added last to its parent struct, for each element of the lists
    on the way.
    """
    nested: dict[str, list[_Nested]] = {}
    for path, (key, label) in labels.items():
        if '/' not in path and '[]' not in key:
            frame = frame.join(label, on=key, how='left', maintain_order='left')
            continue
        table = label.collect()
        if '/' not in path:
            frame = frame.with_columns(_label_lookup(key.split('/'), None, table[key], table[path]).alias(path))
            continue
        column = path.split('/')[0].removesuffix('[]')
        nested.setdefault(column, []).append(_Nested(path, key, table[key], table[path]))
    for column, items in nested.items():
        frame = frame.with_columns(_place(column, pl.col(column), items).alias(column))
    return frame


class _Nested(NamedTuple):
    """A label inside a column: its path, its key's path, and the key values with their labels."""

    path: str
    key: str
    ids: pl.Series
    labels: pl.Series


def _place(path: str, value: pl.Expr, items: list[_Nested]) -> pl.Expr:
    """`value`, the value at `path`, with the labels of `items` under it added to their parent structs."""
    items = [item for item in items if item.path.startswith((path + '/', path + '[]/'))]
    if any(item.path.startswith(path + '[]/') for item in items):
        return value.list.eval(_place(path + '[]', pl.element(), items))
    children = dict.fromkeys(
        item.path.removeprefix(path + '/').split('/')[0].removesuffix('[]')
        for item in items
        if item.path.rpartition('/')[0] != path
    )
    fields = [_place(f'{path}/{child}', value.struct.field(child), items).alias(child) for child in children]
    for item in items:
        if item.path.rpartition('/')[0] == path:
            steps = item.key.removeprefix(path + '/').split('/')
            name = item.path.rpartition('/')[2]
            fields.append(_label_lookup(steps, value, item.ids, item.labels).alias(name))
    return pl.when(value.is_not_null()).then(value.struct.with_fields(fields))


def _label_lookup(steps: list[str], value: pl.Expr | None, ids: pl.Series, labels: pl.Series) -> pl.Expr:
    """The labels of the key at `steps`, from `value` (a struct, or the frame's columns when None)."""
    step, *rest = steps
    name = step.removesuffix('[]')
    inner = pl.col(name) if value is None else value.struct.field(name)
    if not step.endswith('[]'):
        if rest:
            return _label_lookup(rest, inner, ids, labels)
        return inner.replace_strict(ids, labels, default=None, return_dtype=labels.dtype)
    element = (
        _label_lookup(rest, pl.element(), ids, labels)
        if rest
        else pl.element().replace_strict(ids, labels, default=None, return_dtype=labels.dtype)
    )
    dtype: pl.DataType = labels.dtype
    for _ in range(sum(s.endswith('[]') for s in steps)):
        dtype = pl.List(dtype)
    return inner.list.eval(element).fill_null(pl.lit([], dtype=dtype))


def copy_view(
    source: str | dict[str, str],
    destination: str,
    settings: dict[str, Any] | None,
    config: Config | None,
) -> None:
    """Write the view's columns of the output, in model order, then its labels, replacing any earlier copy.

    Args:
        source: the output dataset the view copies; for a view with labels, `output` and each label's output by
            dataset name.
        destination: the view directory; its basename is the view's dataset name.
        settings: `drop_nulls` (default false): leave out the rows null in a non-nullable column of the view.
        config: unused.

    Raises:
        TypeError: if `drop_nulls` is not a bool.
        ValueError: if the destination names no view model, the source does not fit the view's labels, or the
            output lacks a view column.
        TypeError: if a view with labels is given its output alone.
    """
    drop_nulls = (settings or {}).get('drop_nulls', False)
    if not isinstance(drop_nulls, bool):
        raise TypeError(f'drop_nulls must be true or false, got {drop_nulls!r}')
    model = view_model(destination)
    sources = _sources(model, source)
    columns = list(model.model_fields)
    frame = scan_dataset(sources['output'])
    names = set(frame.collect_schema().names())
    missing = [column for column in columns if column not in model.labels and column not in names]
    if missing:
        raise ValueError(f'{sources["output"]} lacks the columns {missing} of {model.__name__}')
    frame = frame.select([c for c in columns if c not in model.labels])
    if drop_nulls:
        required = [f.name for f in dataset_spec(model).fields if not f.node.nullable]
        logger.info(f'dropping the rows null in any of {required}')
        frame = frame.drop_nulls(required)
    frame = join_labels(frame, label_frames(model, sources))
    logger.info(f'copying {sources["output"]} into {destination} as {model.__name__}')
    clear_destination(str(destination))
    write_dataset(frame.select(columns), str(destination))


def validate(
    source: str | dict[str, str],
    destination: str,
    settings: dict[str, Any] | None,
    config: Config | None,
) -> None:
    """Validate the written view against its model."""
    validate_dataset(view_model(destination), str(destination))
