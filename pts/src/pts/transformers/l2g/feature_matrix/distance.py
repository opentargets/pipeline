"""Distance features: how close the lead variant and the credible set are to a gene.

Distances come from the target index: to the TSS, and to the footprint (0 inside the gene body).
A distance `d` scores `log10(window - d + 1) / log10(window + 1)`: 1 on the gene, 0 at `window`.
"""

import math

import polars as pl

from pts.transformers.l2g.feature_matrix.inputs import KEYS


def _footprint_distance(position: pl.Expr) -> pl.Expr:
    return pl.max_horizontal(pl.col('start') - position, position - pl.col('end'), pl.lit(0))


def _tss_distance(position: pl.Expr) -> pl.Expr:
    return (position - pl.col('tss')).abs()


def _closeness(distance: pl.Expr, window: int) -> pl.Expr:
    """`window - d + 1`, the base of the score; 0 beyond `window`."""
    return pl.max_horizontal(pl.lit(window) - distance + 1, pl.lit(0)).cast(pl.Float64)


def _score(closeness: pl.Expr, window: int) -> pl.Expr:
    return (closeness.log10() / math.log10(window + 1)).clip(0.0, 1.0).fill_nan(0.0)


def distance_features(
    candidates: pl.DataFrame, variants: pl.DataFrame, loci: pl.DataFrame, window: int
) -> pl.DataFrame:
    """`distanceSentinelTss`, `distanceSentinelFootprint`, `distanceTssMean` and `distanceFootprintMean`.

    The sentinel features score the lead variant's distance. The mean features score the sum of
    `posteriorProbability * (window - d + 1)` over the credible set's variants, so variants beyond
    `window` add nothing.

    Args:
        candidates: as returned by `candidates.candidates`.
        variants: `credibleSetId`, `chromosome`, `position` and `posteriorProbability`.
        loci: `credibleSetId`, `chromosome` and `leadPosition`.
        window: distance in base pairs at which a score reaches 0.

    Returns:
        One row per candidate: `credibleSetId`, `geneId` and the four features.
    """
    # a variant only scores the genes on its own chromosome
    genes = candidates.lazy().select(*KEYS, 'chromosome', 'start', 'end', 'tss')
    on = ['credibleSetId', 'chromosome']
    sentinel = genes.join(loci.lazy().select(*on, 'leadPosition'), on=on).select(
        *KEYS,
        _score(_closeness(_tss_distance(pl.col('leadPosition')), window), window).alias('distanceSentinelTss'),
        _score(_closeness(_footprint_distance(pl.col('leadPosition')), window), window).alias(
            'distanceSentinelFootprint'
        ),
    )
    position, weight = pl.col('position'), pl.col('posteriorProbability')
    mean = (
        genes
        .join(variants.lazy().select(*on, 'position', 'posteriorProbability'), on=on)
        .group_by(KEYS)
        .agg(
            (weight * _closeness(_tss_distance(position), window)).sum().alias('distanceTssMean'),
            (weight * _closeness(_footprint_distance(position), window)).sum().alias('distanceFootprintMean'),
        )
        .with_columns(_score(pl.col(name), window) for name in ('distanceTssMean', 'distanceFootprintMean'))
    )
    return sentinel.join(mean, on=KEYS, how='full', coalesce=True).collect(engine='streaming')
