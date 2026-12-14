"""Release transformer: the staged surfaceome snapshot as the `target_surface_accessibility` dataset.

The release calls no model. The ``surfaceome_staging`` DAG publishes the snapshot, pis copies the one pinned in
``pis/config.yaml``, and this step checks the snapshot's tag against the model and effort in its settings,
keeps the targets of the release being built and writes the published columns. Staging reads the target
dataset of an earlier release, so a gene id retired since then is dropped here.
"""

from __future__ import annotations

from typing import Any, Literal

import polars as pl
from loguru import logger
from ot_datamodels.outputs.target_surface_accessibility import TargetSurfaceAccessibility
from otter.config.model import Config
from pydantic import BaseModel, ConfigDict

from pts.schemas.dataset.conform import conform
from pts.task_outputs import writes
from pts.transformers.surfaceome import staging
from pts.transformers.utils.dataset import scan_dataset, write_dataset

RELEASE_COLUMNS = [
    'targetId',
    'verdict',
    'reason',
    'topology',
    'restrictions',
    'risks',
    'confidence',
    'claims',
    'sentences',
]
"""The snapshot columns the release publishes, in order."""


class TargetSurfaceAccessibilitySettings(BaseModel):
    """Settings for the target_surface_accessibility transformer: the model and effort the pinned snapshot is of."""

    model_config = ConfigDict(extra='forbid')

    model: Literal['claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5']
    effort: Literal['low', 'medium', 'high']


def release_rows(snapshot: pl.DataFrame, target_ids: pl.DataFrame) -> pl.DataFrame:
    """The published rows: the snapshot's targets that are in ``target_ids``, with ``RELEASE_COLUMNS``.

    ``sentences`` is cast from the snapshot's unsigned count to the dataset's ``Int32``.

    Args:
        snapshot: The snapshot's ``data.parquet``.
        target_ids: Frame with the ``id`` column of the release's target dataset.
    """
    kept = snapshot.join(target_ids.select(targetId='id'), on='targetId', how='semi')
    dropped = snapshot.height - kept.height
    if dropped:
        logger.warning(f'{dropped} targets of the snapshot are not in the target dataset and are dropped')
    return kept.select(RELEASE_COLUMNS).with_columns(pl.col('sentences').cast(pl.Int32)).sort('targetId')


@writes(TargetSurfaceAccessibility)
def target_surface_accessibility(
    source: dict[str, str],
    destination: str,
    settings: dict[str, Any],
    config: Config | None,
) -> None:
    """Write the staged surface answers of the release's targets.

    Args:
        source: ``surfaceome``, the copied snapshot directory (``data.parquet`` and ``metadata.json``), and
            ``target``, the release's target dataset.
        destination: Output path of the dataset.
        settings: See :py:class:`TargetSurfaceAccessibilitySettings`.
        config: Unused.
    """
    s = TargetSurfaceAccessibilitySettings.model_validate(settings)
    snapshot = staging.surfaceome_output(s.model, s.effort).read(str(source['surfaceome']))
    target_ids = scan_dataset(source['target']).select('id').collect()
    result = release_rows(snapshot, target_ids)
    logger.info(f'writing {result.height} target surface answers to {destination}')
    write_dataset(conform(result, TargetSurfaceAccessibility), destination)
