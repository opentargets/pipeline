"""Tests for the clinical_target step."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from pts.transformers.clinical_target import clinical_target

REPORT_SCHEMA = {
    'id': pl.String,
    'clinicalStage': pl.String,
    'drugs': pl.List(pl.Struct({'drugFromSource': pl.String, 'drugId': pl.String})),
    'diseases': pl.List(pl.Struct({'diseaseFromSource': pl.String, 'diseaseId': pl.String})),
    'qualityControls': pl.List(pl.String),
}
MOA_SCHEMA = {'chemblIds': pl.List(pl.String), 'targets': pl.List(pl.String), 'curation': pl.String}


def _report(report_id: str, drug_id: str, stage: str = 'PHASE_2') -> dict:
    return {
        'id': report_id,
        'clinicalStage': stage,
        'drugs': [{'drugFromSource': drug_id.lower(), 'drugId': drug_id}],
        'diseases': [{'diseaseFromSource': 'Asthma', 'diseaseId': 'EFO_1'}],
        'qualityControls': [],
    }


def _run(tmp_path: Path, reports: list[dict], moa: list[dict]) -> pl.DataFrame:
    (tmp_path / 'report').mkdir()
    (tmp_path / 'moa').mkdir()
    pl.DataFrame(reports, schema=REPORT_SCHEMA).write_parquet(tmp_path / 'report' / 'part.parquet')
    pl.DataFrame(moa, schema=MOA_SCHEMA).write_parquet(tmp_path / 'moa' / 'part.parquet')
    clinical_target(
        {'clinical_report': tmp_path / 'report', 'drug_mechanism_of_action': tmp_path / 'moa'},
        {'output': tmp_path / 'out', 'excluded': tmp_path / 'excluded'},
        {},
        None,  # type: ignore[arg-type]
    )
    return pl.read_parquet(tmp_path / 'out' / '*.parquet').sort('drugId')


def test_a_drug_with_only_an_electronic_mechanism_gets_a_clinical_target_row(tmp_path: Path) -> None:
    """CHEMBL9 has no ChEMBL mechanism; its electronic row yields a clinical target like a manual one."""
    reports = [_report('R1', 'CHEMBL1'), _report('R2', 'CHEMBL9')]
    moa = [
        {'chemblIds': ['CHEMBL1'], 'targets': ['ENSG1'], 'curation': 'manual'},
        {'chemblIds': ['CHEMBL9'], 'targets': ['ENSG9'], 'curation': 'electronic'},
    ]
    got = _run(tmp_path, reports, moa)
    assert got.select('drugId', 'targetId', 'clinicalReportIds', 'maxClinicalStage').rows() == [
        ('CHEMBL1', 'ENSG1', ['R1'], 'PHASE_2'),
        ('CHEMBL9', 'ENSG9', ['R2'], 'PHASE_2'),
    ]


def test_withdrawal_and_phase_4_count_as_approval_for_the_max_stage(tmp_path: Path) -> None:
    """As in drug_molecule, WITHDRAWAL and PHASE_4 count as APPROVAL, not as stages past it."""
    reports = [
        _report('R1', 'CHEMBL1', 'WITHDRAWAL'),
        _report('R2', 'CHEMBL1', 'PHASE_3'),
        _report('R3', 'CHEMBL2', 'PHASE_4'),
        _report('R4', 'CHEMBL3', 'PRECLINICAL'),
    ]
    moa = [{'chemblIds': ['CHEMBL1', 'CHEMBL2', 'CHEMBL3'], 'targets': ['ENSG1'], 'curation': 'manual'}]

    got = _run(tmp_path, reports, moa)

    assert got.select('drugId', 'maxClinicalStage').rows() == [
        ('CHEMBL1', 'APPROVAL'),
        ('CHEMBL2', 'APPROVAL'),
        ('CHEMBL3', 'PRECLINICAL'),
    ]
