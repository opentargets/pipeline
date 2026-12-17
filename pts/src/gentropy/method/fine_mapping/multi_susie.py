"""The MultiSuSiE constraint set: studies of one trait set fine-mapped across ancestries."""

from collections.abc import Sequence

import polars as pl

from gentropy.common.ld import major_ancestry
from gentropy.common.stats import StudyDesign
from gentropy.dataset import FineMappingPlanner
from gentropy.dataset.fine_mapping import FineMappingRoute
from gentropy.method.fine_mapping.constraint import (
    has_allowed_analysis_flags,
    has_allowed_major_ancestry,
    has_mapped_trait,
    has_sufficient_ess,
    has_sumstats,
    is_allowed_study_type,
    pass_sumstat_qc,
)
from gentropy.method.fine_mapping.constraint_set import all_met, resolve_constraints


class MultiSuSiEConstraintSet:
    """The constraints of multi-ancestry SuSiE fine-mapping.

    A study is eligible when it is a study of an allowed type with summary statistics, a mapped
    trait, passing QC, no disallowed analysis flag, an allowed major ancestry and a sufficient
    effective sample size. Among eligible studies of one trait set and major ancestry, the one
    with the largest effective sample size represents them; representatives of one trait set in
    more than one ancestry form a run.

    >>> design = StudyDesign(case_control='cc', measurement='m')
    >>> constraint_set = MultiSuSiEConstraintSet(['gwas'], ['nfe', 'afr'], 0.95, [], [], design, min_ess=1000)
    >>> structure = lambda population: [{'ldPopulation': population, 'relativeSampleSize': 1.0}]
    >>> studies = pl.DataFrame({
    ...     'studyId': ['GCST90002357', 'GCST90002412'], 'studyType': ['gwas', 'gwas'], 'hasSumstats': [True, True],
    ...     'traitFromSourceMappedIds': [['EFO_0004340']] * 2, 'qualityControls': [['m']] * 2,
    ...     'analysisFlags': [[], []], 'ldPopulationStructure': [structure('nfe'), structure('afr')],
    ...     'nSamples': [20_000, 20_000], 'nCases': [None, None], 'nControls': [None, None],
    ... })
    >>> constraint_set.resolve(studies).df['runId'].to_list()
    ['GCST90002357,GCST90002412', 'GCST90002357,GCST90002412']
    """

    route = FineMappingRoute.MULTI_SUSIE_ROUTE

    def __init__(
        self,
        allowed_study_types: Sequence[str],
        allowed_ancestries: Sequence[str],
        relative_sample_size_threshold: float,
        disallowed_reasons: Sequence[str],
        disallowed_flags: Sequence[str],
        design: StudyDesign,
        min_ess: int,
    ) -> None:
        self.design = design
        self.constraints = [
            is_allowed_study_type(allowed_study_types),
            has_sumstats(),
            has_mapped_trait(),
            pass_sumstat_qc(disallowed_reasons),
            has_allowed_analysis_flags(disallowed_flags),
            has_allowed_major_ancestry(allowed_ancestries, relative_sample_size_threshold),
            has_sufficient_ess(min_ess, design),
        ]

    def resolve(self, studies: pl.DataFrame) -> FineMappingPlanner:
        """The MultiSuSiE plan of `studies`, one row per study, eligible or not.

        `studies` carries its study design in `qualityControls` (`StudyDesign`).

        1. Evaluate every constraint per study; a study is eligible when all are met.
        2. Within each trait set and major ancestry, mark the eligible study with the largest
           effective sample size as representative; on equal sizes the smaller study id wins.
        3. Mark representatives whose trait set has a representative of another ancestry.
        4. Prepend both marks to the constraints, and give each such group of representatives a
           run id: their sorted study ids, comma-joined.
        """
        plan = (
            studies
            .select(
                'studyId',
                pl.col('traitFromSourceMappedIds').list.unique().list.sort(nulls_last=True).alias('traitSet'),
                self.design.effective_sample_size().alias('n_eff'),
                major_ancestry(pl.col('ldPopulationStructure')).alias('majorAncestry'),
                resolve_constraints(self.constraints),
            )
            .with_columns(all_met(pl.col('constraints')).alias('isEligible'))
            .pipe(_select_representative_studies)
            .pipe(_mark_other_ancestry_counterparts)
            .pipe(_prepend_derived_constraints)
            .pipe(_assign_run_id)
            .select(
                'runId',
                'studyId',
                pl.lit(self.route.value, dtype=FineMappingPlanner.dataset_schema['route']).alias('route'),
                'constraints',
            )
        )
        return FineMappingPlanner(df=plan)


def _select_representative_studies(studies: pl.DataFrame) -> pl.DataFrame:
    """Mark, per trait set and major ancestry, the eligible study with the largest effective sample size."""
    rank = pl.int_range(pl.len()).over('traitSet', 'majorAncestry', 'isEligible')
    return studies.sort(
        ['n_eff', 'studyId'], descending=[True, False], nulls_last=True, maintain_order=True
    ).with_columns(((rank == 0) & pl.col('isEligible')).alias('representativeStudy'))


def _mark_other_ancestry_counterparts(studies: pl.DataFrame) -> pl.DataFrame:
    """Mark representatives whose trait set has a representative of another major ancestry."""
    ancestries = pl.col('majorAncestry').drop_nulls().n_unique().over('traitSet', 'representativeStudy')
    return studies.with_columns(
        pl
        .when(pl.col('representativeStudy'))
        .then(ancestries > 1)
        .otherwise(False)
        .alias('hasOtherAncestryCounterpart')
    )


def _prepend_derived_constraints(studies: pl.DataFrame) -> pl.DataFrame:
    """Prepend `representativeStudy` and `hasOtherAncestryCounterpart` to the constraints."""
    derived = [
        pl.struct(pl.lit(name).alias('name'), pl.col(name).alias('value'))
        for name in ('representativeStudy', 'hasOtherAncestryCounterpart')
    ]
    return studies.with_columns(pl.concat_list([*derived, pl.col('constraints')]).alias('constraints'))


def _assign_run_id(studies: pl.DataFrame) -> pl.DataFrame:
    """Give the representatives with a counterpart in each trait set one shared run id: their sorted study ids."""
    in_run = pl.col('hasOtherAncestryCounterpart')
    run_id = pl.col('studyId').filter(in_run).unique().sort().str.join(',').over('traitSet')
    return studies.with_columns(pl.when(in_run).then(run_id).alias('runId'))
