"""Variant view: the served `variant_view` and `transcript_consequence_by_variant_view`.

Every variant with its credible-set and pharmacogenomics ids and labels, and its transcript consequences one per
row with theirs.

Replaces `variants.sql`. The id lists are held in memory; `variant` is read one part at a time, each written
as one part of each view.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import polars as pl
from loguru import logger
from ot_datamodels.polars import to_polars_schema
from ot_datamodels.views.transcript_consequence_by_variant_view import TranscriptConsequenceByVariantView
from ot_datamodels.views.variant_view import VariantView
from otter.config.model import Config

from pts.schemas.dataset.conform import conform
from pts.task_outputs import writes
from pts.transformers.copy_view import join_labels, label_frames
from pts.transformers.utils.dataset import check_destinations_absent, list_parts, scan_dataset

DEFAULT_CONCURRENCY = 8
ROW_GROUP_SIZE = 100_000
VIEW_SCHEMA = to_polars_schema(VariantView)
CONSEQUENCE_SCHEMA = to_polars_schema(TranscriptConsequenceByVariantView)
ID_LISTS = ['credibleSetIds', 'pharmacogenomicsIds']


def variant_ids(credible_set_variant: pl.LazyFrame, pharmacogenomics: pl.LazyFrame) -> pl.DataFrame:
    """Per `variantId`, its credible-set ids and pharmacogenomics ids, each sorted; null for none.

    Args:
        credible_set_variant: `credibleSetId`, `variantId` of the credible set variant output.
        pharmacogenomics: `pharmacogenomicsId`, `variantId` of the pharmacogenomics output.
    """
    sets = credible_set_variant.group_by('variantId').agg(credibleSetIds=pl.col('credibleSetId').sort())
    pgx = (
        pharmacogenomics
        .filter(pl.col('variantId').is_not_null())
        .group_by('variantId')
        .agg(pharmacogenomicsIds=pl.col('pharmacogenomicsId').sort())
    )
    return sets.join(pgx, on='variantId', how='full', coalesce=True).collect()


def build_variant_view(
    variant: pl.DataFrame, ids: pl.DataFrame, labels: dict[str, tuple[str, pl.DataFrame]]
) -> pl.DataFrame:
    """Every variant row, in variant order, then its id lists, `[]` for none, and its labels; conformed to the model.

    Args:
        variant: variant rows.
        ids: the id lists per `variantId`, from `variant_ids`.
        labels: per label column of `VariantView`, its key column and the frame of key and label.
    """
    found = ids.filter(pl.col('variantId').is_in(variant['variantId'].implode()))
    view = variant.join(found, on='variantId', how='left', maintain_order='left').with_columns(
        pl.col(name).cast(VIEW_SCHEMA[name]).fill_null(pl.lit([], dtype=VIEW_SCHEMA[name])) for name in ID_LISTS
    )
    lazy = {column: (key, frame.lazy()) for column, (key, frame) in labels.items()}
    return conform(join_labels(view.lazy(), lazy).select(VIEW_SCHEMA.names()).collect(), VariantView)


def build_transcript_consequences(
    variant: pl.DataFrame, labels: dict[str, tuple[str, pl.DataFrame]]
) -> pl.DataFrame:
    """Each variant's transcript consequences, one per row, numbered from 1 per variant as `idx`; conformed.

    Rows are in variant then list order, with their labels.

    Args:
        variant: variant rows.
        labels: per label column of `TranscriptConsequenceByVariantView`, its key column and the frame of key and
            label.
    """
    consequences = (
        variant
        .lazy()
        .select('variantId', 'transcriptConsequences')
        .explode('transcriptConsequences')
        .filter(pl.col('transcriptConsequences').is_not_null())
        .with_columns(idx=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over('variantId'))
        .unnest('transcriptConsequences')
    )
    lazy = {column: (key, frame.lazy()) for column, (key, frame) in labels.items()}
    frame = join_labels(consequences, lazy).select(CONSEQUENCE_SCHEMA.names()).collect()
    return conform(frame, TranscriptConsequenceByVariantView)


@writes(view=VariantView, transcript_consequence=TranscriptConsequenceByVariantView)
def variant_view(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any] | None,
    config: Config | None,
) -> None:
    """Build the variant view and the transcript consequences and write them, `concurrency` parts at a time.

    One part of each per `variant` part.

    Args:
        source: `variant`, `credible_set_variant`, `pharmacogenomics` and the label outputs (`so`, `target`) locations.
        destination: the `view` and `transcript_consequence` directories.
        settings: optional `concurrency`.
        config: unused.

    Raises:
        ValueError: if anything already exists at the destination.
    """
    concurrency = int((settings or {}).get('concurrency', DEFAULT_CONCURRENCY))
    path = str(destination['view']).rstrip('/')
    consequence_path = str(destination['transcript_consequence']).rstrip('/')
    check_destinations_absent([path, consequence_path])
    if '://' not in path:
        os.makedirs(path)
        os.makedirs(consequence_path)
    ids = variant_ids(
        scan_dataset(source['credible_set_variant']).select('credibleSetId', 'variantId'),
        scan_dataset(source['pharmacogenomics']).select('pharmacogenomicsId', 'variantId'),
    )
    labels = {column: (key, frame.collect()) for column, (key, frame) in label_frames(VariantView, source).items()}
    consequence_labels = {
        column: (key, frame.collect())
        for column, (key, frame) in label_frames(TranscriptConsequenceByVariantView, source).items()
    }
    parts = list_parts(source['variant'], '*.parquet')
    logger.info(f'{ids.height} variants with ids; {len(parts)} variant parts')

    def run(index: int, part: str) -> tuple[int, int]:
        variant = pl.scan_parquet(part).collect()
        written = (
            (path, build_variant_view(variant, ids, labels)),
            (consequence_path, build_transcript_consequences(variant, consequence_labels)),
        )
        for directory, frame in written:
            frame.write_parquet(
                f'{directory}/part-{index:05d}.parquet',
                compression='zstd',
                statistics=True,
                row_group_size=ROW_GROUP_SIZE,
            )
        return written[0][1].height, written[1][1].height

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(run, index, part) for index, part in enumerate(parts)]
        try:
            counts = [future.result() for future in futures]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    logger.info(
        f'{sum(c[0] for c in counts)} variants in the variant view, '
        f'{sum(c[1] for c in counts)} transcript consequences'
    )
