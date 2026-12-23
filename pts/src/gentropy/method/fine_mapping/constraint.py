"""Per-study constraints of the fine-mapping methods.

A constraint is a `name` and a boolean `expression` over a study index frame, so a route builds
one combined `select` from its constraints. The study vocabularies (study types, quality
controls, analysis flags, LD populations) are the caller's, passed in as their stored values.
"""

from collections.abc import Sequence

import polars as pl
from pydantic import BaseModel, ConfigDict

from gentropy.common.expressions import arrays_overlap
from gentropy.common.ld import major_ancestry, major_population
from gentropy.common.stats import StudyDesign


class Constraint(BaseModel):
    """A named condition a study meets to be eligible for a fine-mapping method.

    >>> studies = pl.DataFrame({'studyId': ['GCST90002357', 'UKB_PPP_EUR_A1BG'], 'studyType': ['gwas', 'pqtl']})
    >>> constraint = is_allowed_study_type(['gwas'])
    >>> constraint.name, studies.select(constraint.expression).to_series().to_list()
    ('isAllowedStudyType', [True, False])
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, use_attribute_docstrings=True)

    name: str
    """The name of the constraint."""
    expression: pl.Expr
    """True where a study satisfies the constraint."""


def is_allowed_study_type(allowed_study_types: Sequence[str]) -> Constraint:
    """The study type is one of `allowed_study_types`.

    >>> df = pl.DataFrame({'studyType': ['gwas', 'eqtl', None]})
    >>> df.select(is_allowed_study_type(['gwas']).expression).to_series().to_list()
    [True, False, None]
    """
    return Constraint(name='isAllowedStudyType', expression=pl.col('studyType').is_in(list(allowed_study_types)))


def has_sumstats() -> Constraint:
    """The study has summary statistics.

    >>> df = pl.DataFrame({'hasSumstats': [True, False, None]})
    >>> df.select(has_sumstats().expression).to_series().to_list()
    [True, False, None]
    """
    return Constraint(name='hasSumstats', expression=pl.col('hasSumstats') == True)  # noqa: E712


def pass_sumstat_qc(disallowed_reasons: Sequence[str]) -> Constraint:
    """The study passed QC: its `qualityControls` list exists and holds none of `disallowed_reasons`.

    A null list means no QC ran, and fails.

    >>> df = pl.DataFrame({'qualityControls': [[], ['Target/gene identifier could not match to reference'], None]})
    >>> constraint = pass_sumstat_qc(['Target/gene identifier could not match to reference'])
    >>> df.select(constraint.expression).to_series().to_list()
    [True, False, False]
    """
    qc = pl.col('qualityControls')
    return Constraint(
        name='passSumstatQC', expression=~arrays_overlap(qc.fill_null([]), disallowed_reasons) & qc.is_not_null()
    )


def has_allowed_analysis_flags(disallowed_flags: Sequence[str]) -> Constraint:
    """The study's `analysisFlags` hold none of `disallowed_flags`; a missing list holds none.

    >>> df = pl.DataFrame({'analysisFlags': [[], ['Case-case study'], None]})
    >>> df.select(has_allowed_analysis_flags(['Case-case study']).expression).to_series().to_list()
    [True, False, True]
    """
    return Constraint(
        name='hasAllowedAnalysisFlags',
        expression=~arrays_overlap(pl.col('analysisFlags').fill_null([]), disallowed_flags),
    )


def has_mapped_trait() -> Constraint:
    """The study maps to at least one trait; a null list maps to none.

    >>> df = pl.DataFrame({'traitFromSourceMappedIds': [['EFO_0004340'], [], None]})
    >>> df.select(has_mapped_trait().expression).to_series().to_list()
    [True, False, False]
    """
    return Constraint(name='hasMappedTrait', expression=pl.col('traitFromSourceMappedIds').fill_null([]).list.len() > 0)


def has_allowed_major_ancestry(allowed_ancestries: Sequence[str], relative_sample_size_threshold: float) -> Constraint:
    """The study's `major_ancestry` is one of `allowed_ancestries`, and its largest share at least the threshold.

    >>> share = lambda population, size: {'ldPopulation': population, 'relativeSampleSize': size}
    >>> df = pl.DataFrame({'ldPopulationStructure': [
    ...     [share('nfe', 0.8), share('afr', 0.2)], [share('nfe', 0.4), share('afr', 0.6)], [share('eas', 0.9)],
    ... ]})
    >>> df.select(has_allowed_major_ancestry(['nfe'], 0.5).expression).to_series().to_list()
    [True, False, False]
    """
    structure = pl.col('ldPopulationStructure')
    ld_exists = structure.is_not_null() & (structure.list.len() > 0)
    largest_share = structure.list.eval(pl.element().struct.field('relativeSampleSize')).list.max()
    major_allowed = major_ancestry(structure).is_in(list(allowed_ancestries))
    return Constraint(
        name='hasAllowedMajorAncestry',
        expression=ld_exists & (largest_share >= relative_sample_size_threshold) & major_allowed,
    )


def has_ld_population() -> Constraint:
    """The study has a `major_population` to choose its LD panel by; a null or empty structure has none.

    >>> share = pl.Struct({'ldPopulation': pl.String, 'relativeSampleSize': pl.Float64})
    >>> df = pl.DataFrame(
    ...     {'ldPopulationStructure': [[{'ldPopulation': 'nfe', 'relativeSampleSize': None}], [], None]},
    ...     schema={'ldPopulationStructure': pl.List(share)},
    ... )
    >>> df.select(has_ld_population().expression).to_series().to_list()
    [True, False, False]
    """
    return Constraint(
        name='hasLDPopulation', expression=major_population(pl.col('ldPopulationStructure')).is_not_null()
    )


def has_sufficient_ess(min_ess: int, design: StudyDesign) -> Constraint:
    """The study's effective sample size is known and at least `min_ess`.

    A study whose design is neither case-control nor measurement has no effective sample size,
    and fails.

    >>> design = StudyDesign(case_control='cc', measurement='m')
    >>> df = pl.DataFrame({'qualityControls': [['m'], ['m'], ['cc'], []], 'nSamples': [500, 1000, 2000, 10000],
    ...                    'nCases': [None, None, 1000, None], 'nControls': [None, None, 1000, None]})
    >>> df.select(has_sufficient_ess(1000, design).expression).to_series().to_list()
    [False, True, True, False]
    """
    ess = design.effective_sample_size()
    return Constraint(name='hasSufficientESS', expression=ess.is_not_null() & (ess >= min_ess))
