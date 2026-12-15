"""Study index frames for the gentropy fine-mapping tests, typed as the pts study sources."""

from typing import Any

import polars as pl

from gentropy.dataset import FineMappingPlanner
from pts.transformers.study import QualityFlag
from tests.study_fixtures import studies_frame


def study_row(
    study_id: str,
    trait_ids: list[str] | None,
    ld_population_structure: list[tuple[str, float | None]] | None,
    n_samples: int | None = 1000,
    n_cases: int | None = None,
    n_controls: int | None = None,
    study_type: str | None = 'gwas',
    has_sumstats: bool | None = True,
    quality_controls: list[str] | None = None,
    analysis_flags: list[str] | None = None,
) -> dict[str, Any]:
    """One GWAS Catalog study, a measurement study by default."""
    return {
        'studyId': study_id,
        'projectId': 'GCST',
        'studyType': study_type,
        'hasSumstats': has_sumstats,
        'qualityControls': [QualityFlag.MEASUREMENT_STUDY_DESIGN.value]
        if quality_controls is None
        else quality_controls,
        'analysisFlags': analysis_flags or [],
        'ldPopulationStructure': None
        if ld_population_structure is None
        else [{'ldPopulation': p, 'relativeSampleSize': s} for p, s in ld_population_structure],
        'traitFromSourceMappedIds': trait_ids,
        'nSamples': n_samples,
        'nCases': n_cases,
        'nControls': n_controls,
    }


def studies(*rows: dict[str, Any]) -> pl.DataFrame:
    """A study index frame of `rows`."""
    return studies_frame(list(rows)).collect()


def rows_by_study(plan: FineMappingPlanner) -> dict[str, dict[str, Any]]:
    """The rows of `plan`, by study id."""
    return {row['studyId']: row for row in plan.df.iter_rows(named=True)}


def flag(row: dict[str, Any], name: str) -> bool | None:
    """The value of the constraint `name` in a plan row."""
    return next(c['value'] for c in row['constraints'] if c['name'] == name)
