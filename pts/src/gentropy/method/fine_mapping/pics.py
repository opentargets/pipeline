"""The PICS constraint set: each study of an allowed type fine-mapped on its own."""

from collections.abc import Sequence

import polars as pl

from gentropy.dataset import FineMappingPlanner
from gentropy.dataset.fine_mapping import FineMappingRoute
from gentropy.method.fine_mapping.constraint import is_allowed_study_type
from gentropy.method.fine_mapping.constraint_set import single_study_plan


class PICSConstraintSet:
    """The constraints of single-study PICS fine-mapping.

    A study is eligible when it is a study of an allowed type. PICS needs neither summary
    statistics nor an LD panel: a locus without LD gives a credible set of its lead alone. Each
    eligible study is fine-mapped on its own (`single_study_plan`).

    >>> constraint_set = PICSConstraintSet(['gwas', 'pqtl'])
    >>> studies = pl.DataFrame({'studyId': ['GCST90002357', 'GCST90002999'], 'studyType': ['pqtl', 'eqtl']})
    >>> constraint_set.resolve(studies).df['runId'].to_list()
    ['GCST90002357', None]
    """

    route = FineMappingRoute.PICS_ROUTE

    def __init__(self, allowed_study_types: Sequence[str]) -> None:
        self.constraints = [is_allowed_study_type(allowed_study_types)]

    def resolve(self, studies: pl.DataFrame) -> FineMappingPlanner:
        """The PICS plan of `studies`, one row per study, eligible or not."""
        return single_study_plan(studies, self.constraints, self.route)
