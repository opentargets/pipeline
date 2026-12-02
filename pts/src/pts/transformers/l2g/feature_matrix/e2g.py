"""Enhancer-to-gene feature: how strongly the credible set's variants sit in a gene's enhancers."""

import polars as pl

from pts.schemas.dataset.conform import without_enums
from pts.transformers.l2g.feature_matrix.candidates import overlaps
from pts.transformers.l2g.feature_matrix.inputs import KEYS
from pts.transformers.utils.dataset import scan_dataset

#: Variants below this posterior probability are not looked up in the intervals.
MIN_POSTERIOR_PROBABILITY = 0.001


def e2g_features(intervals_path: str, variants: pl.DataFrame) -> pl.DataFrame:
    """`e2gMean`: the sum of `posteriorProbability * score` over the credible set's variants.

    A variant's score for a gene is the highest score of the gene's intervals containing it.

    Args:
        intervals_path: the enhancer-to-gene intervals.
        variants: `credibleSetId`, `chromosome`, `position` and `posteriorProbability`.

    Returns:
        `credibleSetId`, `geneId` and `e2gMean`.
    """
    kept = variants.lazy().filter(pl.col('posteriorProbability') >= MIN_POSTERIOR_PROBABILITY)
    positions = kept.select('chromosome', 'position').unique()
    intervals = (
        without_enums(scan_dataset(intervals_path).select('chromosome', 'start', 'end', 'geneId', 'score'))
        .select(
            'chromosome',
            pl.col('start').cast(pl.Int64).alias('intervalStart'),
            pl.col('end').cast(pl.Int64).alias('intervalEnd'),
            'geneId',
            pl.col('score').cast(pl.Float64),
        )
        .drop_nulls()
    )
    scores = (
        overlaps(
            positions.with_columns(pl.col('position').alias('_end')),
            intervals,
            left_range=('position', '_end'),
            right_range=('intervalStart', 'intervalEnd'),
            bin_size=100_000,
        )
        .group_by('chromosome', 'position', 'geneId')
        .agg(pl.col('score').max())
    )
    return (
        kept
        .join(scores, on=['chromosome', 'position'])
        .group_by(KEYS)
        .agg((pl.col('posteriorProbability') * pl.col('score')).sum().alias('e2gMean'))
        .collect(engine='streaming')
    )
