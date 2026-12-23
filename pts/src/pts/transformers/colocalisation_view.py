"""Colocalisation by credible set: the served `colocalisation_by_credible_set_view` rows.

Every output row twice: as is (`leftLocusId` as `credibleSetId`) and swapped (`rightLocusId` as `credibleSetId`,
`rightStudyType` `gwas`). Repeated tuples are kept once, then each credible set's tuples are sorted by every field in
tuple order, `rightStudyType` and `chromosome` in vocabulary order whether the input stores them as Enums or (as Spark
writes them) strings, and numbered from 1 in `idx`. Each row then takes the labels of its other credible set, looked up
once for every credible set. The input is split into `bucket_count` hash buckets of `credibleSetId` on local disk
first, and the buckets are built `concurrency` at a time, one output part each.
"""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, get_args

import polars as pl
from loguru import logger
from ot_datamodels.views.colocalisation_by_credible_set_view import ColocalisationByCredibleSetView
from ot_datamodels.vocabularies import Chromosome, StudyType
from otter.config.model import Config

from pts.schemas.dataset.conform import conform
from pts.task_outputs import writes
from pts.transformers.copy_view import join_labels, label_frames
from pts.transformers.utils.buckets import for_each_bucket, read_bucket, write_buckets
from pts.transformers.utils.dataset import check_destinations_absent, list_parts

DEFAULT_BUCKET_COUNT = 64
DEFAULT_CONCURRENCY = 8
#: The served tuple, also its sort order.
FIELDS = [
    'credibleSetId',
    'otherCredibleSetId',
    'rightStudyType',
    'chromosome',
    'colocalisationMethod',
    'numberColocalisingVariants',
    'h3',
    'h4',
    'clpp',
    'betaRatioSignAverage',
]
#: The fields copied as they are on both sides.
SHARED = FIELDS[3:]
STUDY_TYPE = pl.Enum(get_args(StudyType))
CHROMOSOME = pl.Enum(get_args(Chromosome))


def both_sides(rows: pl.DataFrame) -> pl.DataFrame:
    """Each colocalisation output row seen from its left set, then from its right set."""
    rows = rows.with_columns(
        pl.col('rightStudyType').cast(pl.String).cast(STUDY_TYPE),
        pl.col('chromosome').cast(pl.String).cast(CHROMOSOME),
        pl.col('colocalisationMethod').cast(pl.String),
    )
    left = rows.select(
        pl.col('leftLocusId').alias('credibleSetId'),
        pl.col('rightLocusId').alias('otherCredibleSetId'),
        'rightStudyType',
        *SHARED,
    )
    right = rows.select(
        pl.col('rightLocusId').alias('credibleSetId'),
        pl.col('leftLocusId').alias('otherCredibleSetId'),
        pl.lit('gwas', dtype=STUDY_TYPE).alias('rightStudyType'),
        *SHARED,
    )
    return pl.concat([left, right])


def by_credible_set(tuples: pl.DataFrame) -> pl.DataFrame:
    """The distinct tuples, sorted, each numbered from 1 in `idx` within its credible set."""
    return (
        tuples
        .unique()
        .sort(FIELDS, nulls_last=True)
        .select(
            'credibleSetId',
            pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over('credibleSetId').alias('idx'),
            *FIELDS[1:],
        )
    )


def other_credible_sets(sources: dict[str, str]) -> pl.DataFrame:
    """Every credible set as the other set of a colocalisation: its `otherCredibleSetId` and the view's labels."""
    labels = label_frames(ColocalisationByCredibleSetView, sources)
    key, first = next(iter(labels.values()))
    return join_labels(first.select(key), labels).collect()


def with_labels(view: pl.DataFrame, others: pl.DataFrame) -> pl.DataFrame:
    """The view's rows with the labels of their other credible set, conformed."""
    labelled = view.join(others, on='otherCredibleSetId', how='left', maintain_order='left')
    return conform(labelled, ColocalisationByCredibleSetView)


def colocalisation_view_frame(rows: pl.DataFrame, others: pl.DataFrame) -> pl.DataFrame:
    """The view of colocalisation output rows, unbucketed."""
    return with_labels(by_credible_set(both_sides(rows)), others)


@writes(view=ColocalisationByCredibleSetView)
def colocalisation_view(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any] | None,
    config: Config | None,
) -> None:
    """Build the colocalisation by credible set view in buckets and write it.

    Args:
        source: `colocalisation`, the output, and each label's output by dataset name.
        destination: `view`, the view directory.
        settings: optional `bucket_count` and `concurrency`.
        config: for `work_path`, where the buckets go.
    """
    settings = settings or {}
    bucket_count = int(settings.get('bucket_count', DEFAULT_BUCKET_COUNT))
    concurrency = int(settings.get('concurrency', DEFAULT_CONCURRENCY))
    path = str(destination['view'])
    check_destinations_absent([path])
    parts = list_parts(str(source['colocalisation']), '*.parquet')
    others = other_credible_sets(source)
    logger.info(f'labels of {others.height} credible sets')
    work = config.work_path if config is not None else None
    if work is not None:
        Path(work).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work, prefix='colocalisation_view_') as tmp:
        directory = Path(tmp)
        tuples = write_buckets(parts, both_sides, 'credibleSetId', bucket_count, directory, concurrency)
        logger.info(f'{tuples} colocalisation tuples from {len(parts)} parts in {bucket_count} buckets')
        if not tuples:
            raise ValueError(f'no colocalisation rows in {source["colocalisation"]}')
        if '://' not in path:
            os.makedirs(path)

        def build(bucket: int) -> tuple[int, int]:
            rows = read_bucket(directory, bucket)
            if rows is None:
                return 0, 0
            view = with_labels(by_credible_set(rows), others)
            view.write_parquet(f'{path}/part-{bucket:05d}.parquet', compression='zstd', statistics=True)
            sets = view['credibleSetId'].n_unique()
            logger.info(f'colocalisation bucket {bucket + 1}/{bucket_count}: {sets} sets, {view.height} rows')
            return sets, view.height

        built = for_each_bucket(build, bucket_count, concurrency)
    sets, served = sum(b[0] for b in built), sum(b[1] for b in built)
    logger.info(f'{sets} credible sets, {served} rows served, {tuples - served} repeated tuples dropped')
