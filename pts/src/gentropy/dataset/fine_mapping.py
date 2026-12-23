"""Fine-mapping planner dataset: the eligibility of each study for each fine-mapping route.

The dataset is unique per (studyId, route). A study's eligibility under a route is the set of
constraints that route places on it; the planner keeps every study, eligible or not, with the
value of each named constraint.

>>> FineMappingPlanner(df=pl.DataFrame(
...     {'runId': [None], 'studyId': ['GCST90002357'], 'route': ['multi_susie_route'],
...      'constraints': [[{'name': 'hasSumstats', 'value': True}]]},
...     schema=FineMappingPlanner.dataset_schema,
... )).df.height
1
"""

from enum import StrEnum

import polars as pl

from gentropy.dataset.dataset import Dataset


class FineMappingRoute(StrEnum):
    """The fine-mapping method routes."""

    MULTI_SUSIE_ROUTE = 'multi_susie_route'
    """Multi-ancestry SuSiE fine-mapping."""
    SUSIE_ROUTE = 'susie_route'
    """Single-study SuSiE fine-mapping."""
    PICS_ROUTE = 'pics_route'
    """Single-study PICS fine-mapping."""
    SUSHIE_ROUTE = 'sushie_route'
    """Multi-ancestry SuShiE fine-mapping."""


class FineMappingPlanner(Dataset):
    """The eligibility of each study under one or more fine-mapping routes.

    - runId: the run shared by the studies fine-mapped together; null outside a run.
    - studyId: the study.
    - route: the fine-mapping route, an Enum of the `FineMappingRoute` values.
    - constraints: each constraint of the route, by name, with whether the study satisfies it.

    >>> FineMappingPlanner.dataset_schema.names()
    ['runId', 'studyId', 'route', 'constraints']
    """

    dataset_schema = pl.Schema({
        'runId': pl.String,
        'studyId': pl.String,
        'route': pl.Enum(FineMappingRoute),
        'constraints': pl.List(pl.Struct({'name': pl.String, 'value': pl.Boolean})),
    })
