"""The shared constraint-set interface: constraints resolved per study."""

import polars as pl

from gentropy.method.fine_mapping.constraint import has_sumstats
from gentropy.method.fine_mapping.constraint_set import resolve_constraints


def test_a_null_constraint_stays_null_unless_counted_as_a_value() -> None:
    frame = pl.DataFrame({'hasSumstats': [None]}, schema={'hasSumstats': pl.Boolean})
    assert frame.select(resolve_constraints([has_sumstats()])).item()[0]['value'] is None
    assert frame.select(resolve_constraints([has_sumstats()], null_as=False)).item()[0]['value'] is False
