"""The genes scored for each credible set, and the neighbourhood transform shared by the features."""

import polars as pl

from pts.transformers.l2g.feature_matrix.inputs import KEYS


def overlaps(
    left: pl.LazyFrame,
    right: pl.LazyFrame,
    *,
    left_range: tuple[str, str],
    right_range: tuple[str, str],
    bin_size: int,
) -> pl.LazyFrame:
    """Every pair of a `left` and a `right` row on the same chromosome whose closed ranges overlap.

    Both sides are cut into `bin_size` bins and joined on chromosome and bin, so no pair is ever
    compared across a whole chromosome.

    Args:
        left: frame with `chromosome` and the columns of `left_range`.
        right: frame with `chromosome` and the columns of `right_range`.
        left_range: start and end columns of `left`.
        right_range: start and end columns of `right`; must not share names with `left`.
        bin_size: width of the bins, in base pairs.

    Returns:
        The columns of both sides, one row per overlapping pair.
    """

    def binned(frame: pl.LazyFrame, start: str, end: str) -> pl.LazyFrame:
        bins = pl.int_ranges(pl.col(start) // bin_size, pl.col(end) // bin_size + 1)
        return frame.with_columns(bins.alias('_bin')).explode('_bin')

    (left_start, left_end), (right_start, right_end) = left_range, right_range
    # a pair sharing several bins is found in each; keep it once, in the bin of the later start
    first_shared_bin = pl.max_horizontal(pl.col(left_start), pl.col(right_start)) // bin_size
    return (
        binned(left, left_start, left_end)
        .join(binned(right, right_start, right_end), on=['chromosome', '_bin'])
        .filter(
            (pl.col(left_start) <= pl.col(right_end))
            & (pl.col(right_start) <= pl.col(left_end))
            & (pl.col('_bin') == first_shared_bin)
        )
        .drop('_bin')
    )


def candidates(variants: pl.DataFrame, genes: pl.DataFrame, window: int) -> pl.DataFrame:
    """Every gene whose footprint lies within `window` of a credible set's variants.

    A gene is a candidate when its body overlaps the span of the credible set's variants extended
    by `window` on both sides.

    Args:
        variants: `credibleSetId`, `chromosome` and `position`.
        genes: as returned by `inputs.genes`.
        window: distance in base pairs.

    Returns:
        `credibleSetId`, `geneId`, `chromosome`, `start`, `end`, `tss` and `isProteinCoding`.
    """
    spans = (
        variants
        .lazy()
        .group_by('credibleSetId', 'chromosome')
        .agg((pl.col('position').min() - window).alias('_from'), (pl.col('position').max() + window).alias('_to'))
    )
    return (
        overlaps(spans, genes.lazy(), left_range=('_from', '_to'), right_range=('start', 'end'), bin_size=1_000_000)
        .select(*KEYS, 'chromosome', 'start', 'end', 'tss', 'isProteinCoding')
        .sort(KEYS)
        .collect(engine='streaming')
    )


def neighbourhood(value: str) -> pl.Expr:
    """`value` relative to its maximum over the protein-coding candidates of the credible set.

    Clipped to [0, 1]; 0 when that maximum is 0 or missing. Expects one row per candidate, with
    `isProteinCoding` and no null in `value`.
    """
    regional_max = pl.col(value).filter(pl.col('isProteinCoding')).max().over('credibleSetId')
    return (
        pl
        .when(regional_max > 0)
        .then((pl.col(value) / regional_max).clip(0.0, 1.0))
        .otherwise(0.0)
        .alias(f'{value}Neighbourhood')
    )
