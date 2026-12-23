"""The major population of a study's `ldPopulationStructure`, by the two rules that need it.

`major_ancestry` groups studies for fine-mapping; `major_population` chooses a study's LD panel.
They differ only on ties for the largest share.

>>> share = lambda population, size: {'ldPopulation': population, 'relativeSampleSize': size}
>>> df = pl.DataFrame({'s': [[share('eas', 0.5), share('afr', 0.5)]]})
>>> df.select(major_ancestry(pl.col('s')).alias('a'), major_population(pl.col('s')).alias('p')).row(0)
('eas', 'afr')
"""

import polars as pl


def major_ancestry(structure: pl.Expr) -> pl.Expr:
    """The population with the largest share of a study's samples, by which studies are grouped.

    A tie for the largest share goes to `nfe` when exactly one `nfe` is among the tied
    populations; otherwise the study's first listed tied population wins. A null share ranks
    below every other.

    >>> share = lambda population, size: {'ldPopulation': population, 'relativeSampleSize': size}
    >>> df = pl.DataFrame({'p': [
    ...     [share('afr', 0.5), share('nfe', 0.5)],
    ...     [share('eas', 0.5), share('afr', 0.5)],
    ...     [share('afr', 0.2), share('nfe', 0.8)],
    ...     [share('nfe', None), share('afr', 0.1)],
    ...     [],
    ...     None,
    ... ]})
    >>> df.select(major_ancestry(pl.col('p'))).to_series().to_list()
    ['nfe', 'eas', 'nfe', 'afr', None, None]
    """
    size = pl.element().struct.field('relativeSampleSize')
    # largest share first; equal shares keep the study's order, null shares go last
    ordered = structure.list.eval(pl.element().sort_by(size, descending=True, nulls_last=True, maintain_order=True))
    largest = ordered.list.eval(pl.element().filter(size == size.first()))
    nfe_count = largest.list.eval((pl.element().struct.field('ldPopulation') == 'nfe').sum()).list.first()
    return (
        pl
        .when((largest.list.len() > 1) & (nfe_count == 1))
        .then(pl.lit('nfe'))
        .otherwise(ordered.list.first().struct.field('ldPopulation'))
    )


def major_population(structure: pl.Expr) -> pl.Expr:
    """The population with the largest share of a study's samples, which chooses its LD panel.

    A tie goes to `nfe` when it is among the largest, since its LD panel is the largest;
    otherwise to the first tied population by name, whatever order the study lists them in. A
    missing share counts as 0: a study without a reported sample size lists its population with
    a null share, and it still has that population.

    >>> share = lambda population, size: {'ldPopulation': population, 'relativeSampleSize': size}
    >>> df = pl.DataFrame({'s': [
    ...     [share('afr', 0.8), share('nfe', 0.2)], [share('afr', 0.5), share('nfe', 0.5)],
    ...     [share('eas', 0.5), share('afr', 0.5)], [share('nfe', None)], [share('eas', None), share('afr', 0.3)],
    ...     [], None,
    ... ]})
    >>> df.select(major_population(pl.col('s'))).to_series().to_list()
    ['afr', 'nfe', 'afr', 'nfe', 'afr', None, None]
    """
    size = pl.element().struct.field('relativeSampleSize').fill_null(0.0)
    tied = structure.list.eval(pl.element().struct.field('ldPopulation').filter(size == size.max()))
    return pl.when(tied.list.contains('nfe')).then(pl.lit('nfe')).otherwise(tied.list.min())
