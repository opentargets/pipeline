"""Plausibility of dates given by the sources."""

import polars as pl

MAX_YEARS_AHEAD = 2
"""A date more calendar years than this after the current one is implausible."""


def is_implausible_year(year: pl.Expr, this_year: int) -> pl.Expr:
    """True where `year` is more than `MAX_YEARS_AHEAD` years after `this_year`; null where it is null."""
    return year > this_year + MAX_YEARS_AHEAD
