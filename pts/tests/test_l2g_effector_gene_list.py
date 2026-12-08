"""Tests for the L2G effector gene list, ported from gentropy's `test_effector_gene_list_step.py`."""

import json
from pathlib import Path

import polars as pl
import pytest

from pts.transformers.l2g.effector_gene_list import effector_gene_list


@pytest.fixture
def rare_variant_evidence(tmp_path: Path) -> str:
    path = tmp_path / 'evidence_rare'
    path.mkdir()
    pl.DataFrame({
        'diseaseId': ['EFO_1', 'EFO_2', 'EFO_3', 'EFO_1'],
        'targetId': ['ENSG_A', 'ENSG_B', 'ENSG_C', 'ENSG_A'],
        # kept, kept at the threshold, dropped, a duplicate pair kept once
        'score': [0.92, 0.75, 0.50, 0.80],
    }).write_parquet(path / 'part.parquet')
    return str(path)


@pytest.fixture
def clinical_precedence(tmp_path: Path) -> str:
    path = tmp_path / 'evidence_clinical'
    path.mkdir()
    pl.DataFrame({
        'diseaseId': ['EFO_4', 'EFO_5', 'EFO_6'],
        'targetId': ['ENSG_D', 'ENSG_E', 'ENSG_F'],
        'clinicalStage': pl.Series(
            ['APPROVAL', 'PHASE_3', 'PHASE_1'], dtype=pl.Enum(['APPROVAL', 'PHASE_3', 'PHASE_1'])
        ),
    }).write_parquet(path / 'part.parquet')
    return str(path)


@pytest.fixture
def gold_standard(tmp_path: Path) -> str:
    path = tmp_path / 'otg_gold_standard.json'
    path.mkdir()
    rows = [
        {
            'association_info': {'otg_id': 'GCST1'},
            'gold_standard_info': {'gene_id': 'ENSG_G', 'highest_confidence': 'High'},
            'trait_info': {'ontology': ['EFO_7', 'EFO_8']},
        },
        {
            'gold_standard_info': {'gene_id': 'ENSG_H', 'highest_confidence': 'Medium'},
            'trait_info': {'ontology': ['EFO_9']},
        },
        # low confidence: dropped
        {
            'gold_standard_info': {'gene_id': 'ENSG_I', 'highest_confidence': 'Low'},
            'trait_info': {'ontology': ['EFO_10']},
        },
        # no disease: no pair
        {'gold_standard_info': {'gene_id': 'ENSG_J', 'highest_confidence': 'High'}, 'trait_info': {'ontology': []}},
    ]
    (path / 'curation.json').write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    return str(path)


def _run(tmp_path: Path, source: dict, settings: dict | None = None) -> pl.DataFrame:
    out = tmp_path / 'egl'
    effector_gene_list(source, str(out), settings or {}, None)
    return pl.read_parquet(out)


def test_all_sources(tmp_path: Path, rare_variant_evidence: str, clinical_precedence: str, gold_standard: str) -> None:
    source = {
        'rare_variant_evidence': [rare_variant_evidence],
        'clinical_precedence': clinical_precedence,
        'gold_standard': gold_standard,
    }
    out = _run(tmp_path, source)
    assert out.rows() == [
        ('EFO_1', 'ENSG_A'),
        ('EFO_2', 'ENSG_B'),
        ('EFO_4', 'ENSG_D'),
        ('EFO_5', 'ENSG_E'),
        ('EFO_7', 'ENSG_G'),
        ('EFO_8', 'ENSG_G'),
        ('EFO_9', 'ENSG_H'),
    ]
    assert out.schema == pl.Schema({'diseaseId': pl.String, 'targetId': pl.String})


def test_a_single_source_is_enough(tmp_path: Path, clinical_precedence: str) -> None:
    assert _run(tmp_path, {'clinical_precedence': clinical_precedence}).height == 2


def test_source_filters_are_settings(tmp_path: Path, rare_variant_evidence: str, clinical_precedence: str) -> None:
    source = {'rare_variant_evidence': [rare_variant_evidence], 'clinical_precedence': clinical_precedence}
    settings = {'rare_variant_score_threshold': 0.9, 'approved_clinical_phases': ['APPROVAL']}
    assert _run(tmp_path, source, settings).rows() == [('EFO_1', 'ENSG_A'), ('EFO_4', 'ENSG_D')]


def test_a_single_phase_is_not_split(tmp_path: Path, clinical_precedence: str) -> None:
    as_list = _run(
        tmp_path / 'list', {'clinical_precedence': clinical_precedence}, {'approved_clinical_phases': ['APPROVAL']}
    )
    as_str = _run(
        tmp_path / 'str', {'clinical_precedence': clinical_precedence}, {'approved_clinical_phases': 'APPROVAL'}
    )
    assert as_str.height > 0
    assert as_str.rows() == as_list.rows()


def test_no_source_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='at least one of'):
        _run(tmp_path, {})
