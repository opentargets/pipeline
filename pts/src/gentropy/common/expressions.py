"""Polars expressions over list columns."""

from collections.abc import Sequence

import polars as pl


def arrays_overlap(column: pl.Expr, values: Sequence[str]) -> pl.Expr:
    """True where the list `column` shares a non-null element with `values`.

    The result is null for a null list, and for a non-empty list holding a null that shares
    nothing with non-empty `values`.

    >>> df = pl.DataFrame({'c': [['x', None], ['x'], None]})
    >>> df.select(arrays_overlap(pl.col('c'), ['y'])).to_series().to_list()
    [None, False, None]
    """
    # an all-empty column can be typed List(Null), which set operations reject
    column = column.cast(pl.List(pl.String))
    shared = column.list.set_intersection(pl.lit(list(values), dtype=pl.List(pl.String))).list.len() > 0
    holds_null = column.list.eval(pl.element().is_null().any()).list.first()
    return (
        pl
        .when(column.is_null())
        .then(None)
        .when(shared)
        .then(True)
        .when(holds_null & (column.list.len() > 0) & (len(values) > 0))
        .then(None)
        .otherwise(False)
    )
