"""Write an evidence view: its output's rows and columns, then the labels of each row.

The view is the model whose `dataset_name` is the destination's basename (`evidence_<source>_view`). Each label
(`evidence_views.LABELS`) is a field of an output joined on the evidence column it labels, null when the output has
no row for the id.
"""

from __future__ import annotations

from typing import Any

import polars as pl
from loguru import logger
from ot_datamodels.views.evidence_views import LABELS
from otter.config.model import Config

from pts.schemas.dataset.validate import validate_dataset
from pts.transformers.copy_view import clear_destination, view_model
from pts.transformers.utils.dataset import scan_dataset, write_dataset


def evidence_view(
    source: dict[str, str],
    destination: str,
    settings: dict[str, Any] | None,
    config: Config | None,
) -> None:
    """Write the evidence rows and their labels, replacing any earlier copy.

    Args:
        source: `evidence`, the output the view copies, and each label's output by dataset name (`disease`, `target`).
        destination: the view directory; its basename is the view's dataset name.
        settings: unused.
        config: unused.

    Raises:
        ValueError: if the destination names no view model, the model has no labels, or a source is missing or lacks
            a view column.
    """
    model = view_model(destination)
    columns = list(model.model_fields)
    if not set(LABELS) <= set(columns):
        raise ValueError(f'{model.__name__} has no labels: write it with copy_view')
    missing = sorted({'evidence', *(output.dataset_name for output, _, _ in LABELS.values())} - set(source))
    if missing:
        raise ValueError(f'{destination}: no source for {missing}')
    frame = scan_dataset(source['evidence'])
    names = set(frame.collect_schema().names())
    absent = [c for c in columns if c not in LABELS and c not in names]
    if absent:
        raise ValueError(f'{source["evidence"]} lacks the columns {absent} of {model.__name__}')
    for label, (output, field, key) in LABELS.items():
        labels = scan_dataset(source[output.dataset_name]).select(pl.col('id').alias(key), pl.col(field).alias(label))
        frame = frame.join(labels, on=key, how='left', maintain_order='left')
    logger.info(f'writing {model.__name__} from {source["evidence"]} into {destination}')
    clear_destination(str(destination))
    write_dataset(frame.select(columns), str(destination))


def validate(
    source: dict[str, str],
    destination: str,
    settings: dict[str, Any] | None,
    config: Config | None,
) -> None:
    """Validate the written view against its model."""
    validate_dataset(view_model(destination), str(destination))
