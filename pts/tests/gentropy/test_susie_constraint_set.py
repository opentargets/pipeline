"""The SuSiE constraint set: each eligible study is its own run."""

from typing import Any

import pytest

from gentropy.dataset.fine_mapping import FineMappingRoute
from gentropy.method.fine_mapping.susie import SuSiEConstraintSet
from pts.transformers.study import AnalysisFlag, QualityFlag
from tests.gentropy.studies import flag, rows_by_study, studies, study_row

TRAIT = ['EFO_0004340']


def _susie(*rows: dict[str, Any]) -> dict[str, dict[str, Any]]:
    constraint_set = SuSiEConstraintSet(
        allowed_study_types=['gwas', 'pqtl'],
        allowed_ancestries=['nfe', 'csa', 'afr'],
        relative_sample_size_threshold=0.95,
        disallowed_reasons=[QualityFlag.FAILED_GC_LAMBDA_CHECK],
        disallowed_flags=[AnalysisFlag.CASE_CASE_STUDY],
    )
    return rows_by_study(constraint_set.resolve(studies(*rows)))


def test_an_eligible_susie_study_is_its_own_run() -> None:
    row = _susie(study_row('GCST90002357', TRAIT, [('nfe', 1.0)]))['GCST90002357']
    assert row['runId'] == 'GCST90002357'
    assert row['route'] == FineMappingRoute.SUSIE_ROUTE
    assert all(c['value'] for c in row['constraints'])


def test_the_susie_constraints_in_order() -> None:
    row = _susie(study_row('GCST90002357', TRAIT, [('nfe', 1.0)]))['GCST90002357']
    assert [c['name'] for c in row['constraints']] == [
        'isAllowedStudyType',
        'hasSumstats',
        'passSumstatQC',
        'hasAllowedAnalysisFlags',
        'hasAllowedMajorAncestry',
        'hasLDPopulation',
    ]


@pytest.mark.parametrize(
    ('overrides', 'failed'),
    [
        pytest.param({'study_type': None}, 'isAllowedStudyType', id='null study type'),
        pytest.param({'has_sumstats': None}, 'hasSumstats', id='null hasSumstats'),
        pytest.param({'has_sumstats': False}, 'hasSumstats', id='no summary statistics'),
        pytest.param({'quality_controls': [QualityFlag.FAILED_GC_LAMBDA_CHECK]}, 'passSumstatQC', id='failed QC'),
        pytest.param(
            {'analysis_flags': [AnalysisFlag.CASE_CASE_STUDY]}, 'hasAllowedAnalysisFlags', id='case-case study'
        ),
    ],
)
def test_a_failed_or_unknown_susie_constraint_is_false_and_leaves_no_run(
    overrides: dict[str, Any], failed: str
) -> None:
    row = _susie(study_row('s1', TRAIT, [('nfe', 1.0)], **overrides))['s1']
    assert row['runId'] is None
    assert flag(row, failed) is False


@pytest.mark.parametrize(
    'ld_population_structure',
    [pytest.param(None, id='null structure'), pytest.param([], id='empty structure')],
)
def test_a_study_without_an_ld_population_has_no_susie_run(
    ld_population_structure: list[tuple[str, float]] | None,
) -> None:
    row = _susie(study_row('s1', TRAIT, ld_population_structure))['s1']
    assert flag(row, 'hasAllowedMajorAncestry') is False
    assert flag(row, 'hasLDPopulation') is False
    assert row['runId'] is None
