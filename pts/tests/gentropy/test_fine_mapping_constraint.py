"""Edge cases of the fine-mapping constraints: nulls and ordering.

The happy path of each constraint is in its doctest.
"""

import polars as pl
import pytest

from gentropy.method.fine_mapping.constraint import (
    Constraint,
    has_allowed_major_ancestry,
    has_mapped_trait,
    has_sufficient_ess,
    pass_sumstat_qc,
)
from pts.transformers.fine_mapping_planner import STUDY_DESIGN
from pts.transformers.study import QualityFlag
from tests.gentropy.studies import studies, study_row

UNRESOLVED_TARGET = QualityFlag.UNRESOLVED_TARGET


def _value(frame: pl.DataFrame, constraint: Constraint) -> bool | None:
    return frame.select(constraint.expression).item()


@pytest.mark.parametrize(
    ('trait_ids', 'expected'),
    [
        pytest.param([], False, id='empty trait list is disallowed'),
        pytest.param(None, False, id='null trait list is disallowed'),
        pytest.param(['EFO_0004340', 'EFO_0001360'], True, id='multiple mapped traits allowed'),
    ],
)
def test_has_mapped_trait_treats_null_and_empty_as_unmapped(trait_ids: list[str] | None, expected: bool) -> None:
    frame = studies(study_row('GCST90002357', trait_ids, [('nfe', 1.0)]))
    assert _value(frame, has_mapped_trait()) is expected


def test_the_major_ancestry_is_the_largest_share_whatever_the_list_order() -> None:
    frame = studies(study_row('GCST90002357', ['EFO_0004340'], [('afr', 0.3), ('nfe', 0.7)]))
    assert _value(frame, has_allowed_major_ancestry(['nfe'], relative_sample_size_threshold=0.5)) is True


def test_a_share_equal_to_the_threshold_is_allowed() -> None:
    frame = studies(study_row('GCST90002357', ['EFO_0004340'], [('nfe', 0.5)]))
    assert _value(frame, has_allowed_major_ancestry(['nfe'], relative_sample_size_threshold=0.5)) is True


@pytest.mark.parametrize(
    ('ld_population_structure', 'expected'),
    [
        pytest.param(None, False, id='null structure'),
        pytest.param([], False, id='empty structure'),
        pytest.param([('nfe', None)], None, id='null share is unknown'),
    ],
)
def test_a_missing_ld_population_structure_is_not_an_allowed_ancestry(
    ld_population_structure: list[tuple[str, float | None]] | None, expected: bool | None
) -> None:
    frame = studies(study_row('GCST90002357', ['EFO_0004340'], ld_population_structure))
    assert _value(frame, has_allowed_major_ancestry(['nfe'], relative_sample_size_threshold=0.5)) is expected


@pytest.mark.parametrize(
    ('quality_controls', 'expected'),
    [
        pytest.param([], True, id='empty quality control list passes'),
        pytest.param(None, False, id='null quality control list is disallowed'),
        pytest.param([UNRESOLVED_TARGET], False, id='disallowed reason present fails'),
    ],
)
def test_pass_sumstat_qc_fails_a_null_quality_control_list(quality_controls: list[str] | None, expected: bool) -> None:
    frame = studies(study_row('GCST90002357', ['EFO_0004340'], [('nfe', 1.0)])).with_columns(
        pl.Series('qualityControls', [quality_controls], dtype=pl.List(pl.String))
    )
    assert _value(frame, pass_sumstat_qc([UNRESOLVED_TARGET])) is expected


def test_an_effective_sample_size_equal_to_the_minimum_is_sufficient() -> None:
    frame = studies(study_row('GCST90002357', ['EFO_0004340'], [('nfe', 1.0)], n_samples=1000))
    assert _value(frame, has_sufficient_ess(1000, STUDY_DESIGN)) is True


@pytest.mark.parametrize(
    ('quality_controls', 'n_samples', 'n_cases', 'n_controls'),
    [
        pytest.param(
            [QualityFlag.CASE_CONTROL_STUDY_DESIGN], 200, None, None, id='case-control design with null counts'
        ),
        pytest.param(
            [QualityFlag.MEASUREMENT_STUDY_DESIGN], None, None, None, id='measurement design with null nSamples'
        ),
        pytest.param([], 1_000_000, 500_000, 500_000, id='undetermined study design'),
        pytest.param(None, 1_000_000, None, None, id='null quality controls'),
    ],
)
def test_an_uncomputable_effective_sample_size_fails(
    quality_controls: list[str] | None, n_samples: int | None, n_cases: int | None, n_controls: int | None
) -> None:
    frame = studies(
        study_row(
            'GCST90002357', ['EFO_0004340'], [('nfe', 1.0)], n_samples=n_samples, n_cases=n_cases, n_controls=n_controls
        )
    ).with_columns(pl.Series('qualityControls', [quality_controls], dtype=pl.List(pl.String)))
    assert _value(frame, has_sufficient_ess(1000, STUDY_DESIGN)) is False
