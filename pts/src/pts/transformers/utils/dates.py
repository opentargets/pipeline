"""Plausibility of dates given by the sources."""

import polars as pl

MAX_YEARS_AHEAD = 2
"""A date more calendar years than this after the current one is implausible."""


def is_implausible_year(year: pl.Expr, this_year: int) -> pl.Expr:
    """True where `year` is more than `MAX_YEARS_AHEAD` years after `this_year`; null where it is null."""
    return year > this_year + MAX_YEARS_AHEAD


def usable_date(date: pl.Expr, this_year: int) -> pl.Expr:
    """`date`, a string, where it is a calendar date (`YYYY-MM-DD`) or a year (`YYYY`) and plausible; else null."""
    is_year = date.str.contains(r'^\d{4}$')
    is_date = date.str.contains(r'^\d{4}-\d{2}-\d{2}$') & date.str.to_date('%Y-%m-%d', strict=False).is_not_null()
    year = date.str.extract(r'^(\d{4})').cast(pl.Int32)
    return pl.when((is_year | is_date) & ~is_implausible_year(year, this_year)).then(date)
