"""The SuSiE constraint set: each eligible study fine-mapped on its own."""

from collections.abc import Sequence

import polars as pl

from gentropy.dataset import FineMappingPlanner
from gentropy.dataset.fine_mapping import FineMappingRoute
from gentropy.method.fine_mapping.constraint import (
    has_allowed_analysis_flags,
    has_allowed_major_ancestry,
    has_ld_population,
    has_sumstats,
    is_allowed_study_type,
    pass_sumstat_qc,
)
from gentropy.method.fine_mapping.constraint_set import single_study_plan


class SuSiEConstraintSet:
    """The constraints of single-study SuSiE fine-mapping.

    A study is eligible when it is a study of an allowed type with summary statistics, passing
    QC, no disallowed analysis flag, an allowed major ancestry and a major population to choose
    its LD panel by. Each eligible study is fine-mapped on its own (`single_study_plan`).

    >>> constraint_set = SuSiEConstraintSet(['gwas', 'pqtl'], ['nfe'], 0.95, [], [])
    >>> studies = pl.DataFrame({
    ...     'studyId': ['GCST90002357', 'GCST90002999'], 'studyType': ['gwas', None], 'hasSumstats': [True, True],
    ...     'qualityControls': [[], []], 'analysisFlags': [None, None],
    ...     'ldPopulationStructure': [[{'ldPopulation': 'nfe', 'relativeSampleSize': 1.0}]] * 2,
    ... })
    >>> constraint_set.resolve(studies).df['runId'].to_list()
    ['GCST90002357', None]
    """

    route = FineMappingRoute.SUSIE_ROUTE

    def __init__(
        self,
        allowed_study_types: Sequence[str],
        allowed_ancestries: Sequence[str],
        relative_sample_size_threshold: float,
        disallowed_reasons: Sequence[str],
        disallowed_flags: Sequence[str],
    ) -> None:
        self.constraints = [
            is_allowed_study_type(allowed_study_types),
            has_sumstats(),
            pass_sumstat_qc(disallowed_reasons),
            has_allowed_analysis_flags(disallowed_flags),
            has_allowed_major_ancestry(allowed_ancestries, relative_sample_size_threshold),
            has_ld_population(),
        ]

    def resolve(self, studies: pl.DataFrame) -> FineMappingPlanner:
        """The SuSiE plan of `studies`, one row per study, eligible or not."""
        return single_study_plan(studies, self.constraints, self.route)
