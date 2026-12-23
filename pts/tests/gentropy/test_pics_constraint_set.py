"""The PICS constraint set: each study of an allowed type is its own run."""

import pytest

from gentropy.dataset.fine_mapping import FineMappingRoute
from gentropy.method.fine_mapping.pics import PICSConstraintSet
from tests.gentropy.studies import flag, rows_by_study, studies, study_row


def _pics(*rows: dict) -> dict[str, dict]:
    return rows_by_study(PICSConstraintSet(['gwas', 'pqtl']).resolve(studies(*rows)))


@pytest.mark.parametrize(
    ('study_type', 'eligible'),
    [
        pytest.param('gwas', True, id='gwas'),
        pytest.param('pqtl', True, id='pqtl'),
        pytest.param('eqtl', False, id='eqtl'),
        pytest.param(None, False, id='null study type'),
    ],
)
def test_pics_plans_gwas_and_pqtl_studies(study_type: str | None, eligible: bool) -> None:
    row = _pics(study_row('GCST90002357', None, None, study_type=study_type))['GCST90002357']
    assert row['route'] == FineMappingRoute.PICS_ROUTE
    assert flag(row, 'isAllowedStudyType') is eligible
    assert (row['runId'] == 'GCST90002357') is eligible


def test_pics_plans_a_study_without_summary_statistics_ld_or_passing_qc() -> None:
    row = _pics(
        study_row(
            'GCST90002357',
            None,
            None,
            n_samples=None,
            has_sumstats=False,
            quality_controls=['The GC lambda value is not within the expected range'],
            analysis_flags=['Case-case study'],
        )
    )['GCST90002357']
    assert [c['name'] for c in row['constraints']] == ['isAllowedStudyType']
    assert row['runId'] == 'GCST90002357'
