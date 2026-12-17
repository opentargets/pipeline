"""Constraint sets: the constraints of one fine-mapping method, resolved over a study index.

A `ConstraintSet` decides which studies are eligible for one fine-mapping route: `resolve`
evaluates its constraints over a study index frame and returns the `FineMappingPlanner` of that
route. The sets are `MultiSuSiEConstraintSet` (`multi_susie`), `SuShiEConstraintSet` (`sushie`),
`SuSiEConstraintSet` (`susie`) and `PICSConstraintSet` (`pics`).
"""

from collections.abc import Sequence
from typing import Protocol

import polars as pl

from gentropy.dataset import FineMappingPlanner
from gentropy.dataset.fine_mapping import FineMappingRoute
from gentropy.method.fine_mapping.constraint import Constraint


class ConstraintSet(Protocol):
    """The constraints of one fine-mapping method."""

    route: FineMappingRoute
    """The route the plan is for."""

    def resolve(self, studies: pl.DataFrame) -> FineMappingPlanner:
        """The plan of this method over `studies`, one row per study."""
        ...


def resolve_constraints(constraints: Sequence[Constraint], null_as: bool | None = None) -> pl.Expr:
    """The `constraints` list of each study: every constraint's name and value, in order.

    A constraint that cannot be evaluated is null, or `null_as` when given.

    >>> from gentropy.method.fine_mapping.constraint import has_sumstats
    >>> studies = pl.DataFrame({'hasSumstats': [True, None]})
    >>> studies.select(resolve_constraints([has_sumstats()], null_as=False)).to_series().to_list()
    [[{'name': 'hasSumstats', 'value': True}], [{'name': 'hasSumstats', 'value': False}]]
    """
    return pl.concat_list([
        pl.struct(
            pl.lit(c.name).alias('name'),
            (c.expression if null_as is None else c.expression.fill_null(null_as)).alias('value'),
        )
        for c in constraints
    ]).alias('constraints')


def all_met(constraints: pl.Expr) -> pl.Expr:
    """True where every constraint of the list is met, null where none fails and one is null.

    >>> df = pl.DataFrame({'c': [[{'value': True}, {'value': True}], [{'value': True}, {'value': False}],
    ...                          [{'value': None}], []]})
    >>> df.select(all_met(pl.col('c'))).to_series().to_list()
    [True, False, None, True]
    """
    return constraints.list.eval(pl.element().struct.field('value').all(ignore_nulls=False)).list.first()


def single_study_plan(
    studies: pl.DataFrame, constraints: Sequence[Constraint], route: FineMappingRoute
) -> FineMappingPlanner:
    """The plan of a route that fine-maps each eligible study on its own: its run id is its study id.

    A constraint that cannot be evaluated (a null value) is not met.

    >>> from gentropy.method.fine_mapping.constraint import is_allowed_study_type
    >>> studies = pl.DataFrame({'studyId': ['GCST90002357', 'GCST90002999'], 'studyType': ['gwas', None]})
    >>> plan = single_study_plan(studies, [is_allowed_study_type(['gwas'])], FineMappingRoute.PICS_ROUTE)
    >>> plan.df['runId'].to_list()
    ['GCST90002357', None]
    """
    return FineMappingPlanner(
        df=studies.select('studyId', resolve_constraints(constraints, null_as=False)).select(
            pl.when(all_met(pl.col('constraints'))).then(pl.col('studyId')).alias('runId'),
            'studyId',
            pl.lit(route.value, dtype=FineMappingPlanner.dataset_schema['route']).alias('route'),
            'constraints',
        )
    )
