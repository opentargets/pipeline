"""The MultiSuSiE constraint set over a study index that carries its study design."""

from typing import Any

import polars as pl
import pytest

from gentropy.dataset import FineMappingPlanner
from gentropy.dataset.fine_mapping import FineMappingRoute
from gentropy.method.fine_mapping.multi_susie import MultiSuSiEConstraintSet
from pts.transformers.fine_mapping_planner import STUDY_DESIGN
from pts.transformers.study import QualityFlag
from tests.gentropy.studies import flag, rows_by_study, studies, study_row

TRAIT = ['EFO_0004340']


def _constraint_set(min_ess: int = 1000) -> MultiSuSiEConstraintSet:
    """A permissive constraint set: nothing disallowed, nfe and afr allowed."""
    return MultiSuSiEConstraintSet(
        allowed_study_types=['gwas'],
        allowed_ancestries=['nfe', 'afr'],
        relative_sample_size_threshold=0.5,
        disallowed_reasons=[],
        disallowed_flags=[],
        design=STUDY_DESIGN,
        min_ess=min_ess,
    )


def _resolve(*rows: dict[str, Any], min_ess: int = 1000) -> dict[str, dict[str, Any]]:
    return rows_by_study(_constraint_set(min_ess).resolve(studies(*rows)))


def test_resolve_returns_a_fine_mapping_planner() -> None:
    plan = _constraint_set().resolve(studies(study_row('GCST90002357', TRAIT, [('nfe', 1.0)])))
    assert isinstance(plan, FineMappingPlanner)
    assert plan.df.columns == ['runId', 'studyId', 'route', 'constraints']
    assert plan.df.schema['route'] == pl.Enum(FineMappingRoute)


def test_a_lone_eligible_study_represents_its_trait_without_a_run() -> None:
    row = _resolve(study_row('GCST90002357', TRAIT, [('nfe', 1.0)]))['GCST90002357']
    assert row['runId'] is None
    assert row['route'] == FineMappingRoute.MULTI_SUSIE_ROUTE
    assert flag(row, 'representativeStudy') is True
    assert flag(row, 'hasOtherAncestryCounterpart') is False


def test_studies_of_one_trait_in_two_ancestries_share_a_run() -> None:
    rows = _resolve(
        study_row('GCST90002357', TRAIT, [('nfe', 1.0)]),
        study_row('GCST90002412', TRAIT, [('afr', 1.0)]),
    )
    assert rows['GCST90002357']['runId'] == rows['GCST90002412']['runId'] == 'GCST90002357,GCST90002412'
    for row in rows.values():
        assert flag(row, 'representativeStudy') is True
        assert flag(row, 'hasOtherAncestryCounterpart') is True


def test_only_the_larger_study_of_one_trait_and_ancestry_represents_it() -> None:
    rows = _resolve(
        study_row('small', TRAIT, [('nfe', 1.0)], n_samples=1000),
        study_row('large', TRAIT, [('nfe', 1.0)], n_samples=10_000),
    )
    assert flag(rows['large'], 'representativeStudy') is True
    assert flag(rows['small'], 'representativeStudy') is False
    assert flag(rows['large'], 'hasOtherAncestryCounterpart') is False


def test_an_ineligible_study_never_represents_its_trait() -> None:
    rows = _resolve(
        study_row('no_sumstats', TRAIT, [('nfe', 1.0)], n_samples=100_000, has_sumstats=False),
        study_row('eligible', TRAIT, [('nfe', 1.0)], n_samples=1000),
    )
    assert flag(rows['eligible'], 'representativeStudy') is True
    assert flag(rows['no_sumstats'], 'hasSumstats') is False
    assert flag(rows['no_sumstats'], 'representativeStudy') is False


def test_a_case_control_study_competes_on_its_effective_sample_size() -> None:
    rows = _resolve(
        # 4 * 5000 * 5000 / 10000 = 10 000, above the measurement study's 8 000
        study_row(
            'case_control',
            TRAIT,
            [('nfe', 1.0)],
            n_samples=10_000,
            n_cases=5_000,
            n_controls=5_000,
            quality_controls=[QualityFlag.CASE_CONTROL_STUDY_DESIGN],
        ),
        study_row('measurement', TRAIT, [('nfe', 1.0)], n_samples=8_000),
    )
    assert flag(rows['case_control'], 'representativeStudy') is True
    assert flag(rows['measurement'], 'representativeStudy') is False


def test_a_study_of_undetermined_design_never_represents_its_trait() -> None:
    row = _resolve(study_row('s1', TRAIT, [('nfe', 1.0)], n_samples=10_000, n_cases=5_000, quality_controls=[]))['s1']
    assert flag(row, 'representativeStudy') is False
    assert flag(row, 'hasSufficientESS') is False


@pytest.mark.parametrize(
    ('n_samples', 'expected'),
    [
        pytest.param(999, False, id='just below threshold'),
        pytest.param(1000, True, id='at threshold'),
        pytest.param(1001, True, id='just above threshold'),
    ],
)
def test_the_minimum_effective_sample_size_is_inclusive(n_samples: int, expected: bool) -> None:
    row = _resolve(study_row('s1', TRAIT, [('nfe', 1.0)], n_samples=n_samples))['s1']
    assert flag(row, 'hasSufficientESS') is expected


def test_a_study_below_the_minimum_never_represents_its_trait() -> None:
    row = _resolve(study_row('s1', TRAIT, [('nfe', 1.0)], n_samples=500))['s1']
    assert flag(row, 'hasSufficientESS') is False
    assert flag(row, 'representativeStudy') is False
    assert row['runId'] is None


def test_the_minimum_effective_sample_size_is_configurable() -> None:
    row = _resolve(study_row('s1', TRAIT, [('nfe', 1.0)], n_samples=500), min_ess=100)['s1']
    assert flag(row, 'hasSufficientESS') is True
    assert flag(row, 'representativeStudy') is True


def test_studies_of_different_traits_never_share_a_run() -> None:
    rows = _resolve(
        study_row('s1', ['EFO_0004340'], [('nfe', 1.0)]),
        study_row('s2', ['EFO_0001360'], [('afr', 1.0)]),
    )
    for row in rows.values():
        assert row['runId'] is None
        assert flag(row, 'hasOtherAncestryCounterpart') is False


def test_a_study_without_a_mapped_trait_is_ineligible() -> None:
    row = _resolve(study_row('s1', [], [('nfe', 1.0)]))['s1']
    assert flag(row, 'hasMappedTrait') is False


def test_no_study_represents_a_group_of_ineligible_studies() -> None:
    rows = _resolve(
        study_row('s1', TRAIT, [('nfe', 1.0)], n_samples=100, has_sumstats=False),
        study_row('s2', TRAIT, [('nfe', 1.0)], n_samples=200, has_sumstats=False),
    )
    for row in rows.values():
        assert flag(row, 'representativeStudy') is False


def test_resolve_keeps_every_study_once() -> None:
    rows = _resolve(
        study_row('s1', TRAIT, [('nfe', 1.0)]),
        study_row('s2', TRAIT, [('afr', 1.0)]),
        study_row('s3', [], [('nfe', 1.0)]),
        study_row('s4', ['EFO_0001360'], [('nfe', 1.0)], has_sumstats=False),
    )
    assert set(rows) == {'s1', 's2', 's3', 's4'}


def test_the_derived_constraints_come_before_the_route_constraints() -> None:
    row = _resolve(study_row('s1', TRAIT, [('nfe', 1.0)]))['s1']
    assert [c['name'] for c in row['constraints']] == [
        'representativeStudy',
        'hasOtherAncestryCounterpart',
        'isAllowedStudyType',
        'hasSumstats',
        'hasMappedTrait',
        'passSumstatQC',
        'hasAllowedAnalysisFlags',
        'hasAllowedMajorAncestry',
        'hasSufficientESS',
    ]
