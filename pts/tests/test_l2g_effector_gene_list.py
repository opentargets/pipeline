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
        'drugId': ['CHEMBL_D', 'CHEMBL_E', 'CHEMBL_F'],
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
    """The effector gene list written to a single destination."""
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
        ('EFO_1', 'ENSG_A', False),
        ('EFO_2', 'ENSG_B', False),
        ('EFO_4', 'ENSG_D', False),
        ('EFO_5', 'ENSG_E', False),
        ('EFO_7', 'ENSG_G', False),
        ('EFO_8', 'ENSG_G', False),
        ('EFO_9', 'ENSG_H', False),
    ]
    assert out.schema == pl.Schema({'diseaseId': pl.String, 'targetId': pl.String, 'isPlausible': pl.Boolean})


def test_a_single_source_is_enough(tmp_path: Path, clinical_precedence: str) -> None:
    assert _run(tmp_path, {'clinical_precedence': clinical_precedence}).height == 2


def test_source_filters_are_settings(tmp_path: Path, rare_variant_evidence: str, clinical_precedence: str) -> None:
    source = {'rare_variant_evidence': [rare_variant_evidence], 'clinical_precedence': clinical_precedence}
    settings = {'rare_variant_score_threshold': 0.9, 'approved_clinical_phases': ['APPROVAL']}
    assert _run(tmp_path, source, settings).rows() == [('EFO_1', 'ENSG_A', False), ('EFO_4', 'ENSG_D', False)]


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


@pytest.fixture
def multi_target_clinical(tmp_path: Path) -> str:
    """Clinical evidence with one drug above a limit of 5 targets and two within it."""
    rows = [
        # CHEMBL_MULTI: 6 targets, 5 at an approved stage and 1 only in phase 1
        *[('CHEMBL_MULTI', 'EFO_1', f'ENSG_{i}', 'APPROVAL') for i in range(1, 6)],
        ('CHEMBL_MULTI', 'EFO_2', 'ENSG_6', 'PHASE_1'),
        # CHEMBL_SINGLE: 1 target, also supports (EFO_1, ENSG_1)
        ('CHEMBL_SINGLE', 'EFO_1', 'ENSG_1', 'PHASE_4'),
        # CHEMBL_FEW: 2 targets, one approved and one in phase 2
        ('CHEMBL_FEW', 'EFO_3', 'ENSG_7', 'PHASE_3'),
        ('CHEMBL_FEW', 'EFO_3', 'ENSG_8', 'PHASE_2'),
    ]
    path = tmp_path / 'evidence_clinical_multi'
    path.mkdir()
    pl.DataFrame(rows, schema=['drugId', 'diseaseId', 'targetId', 'clinicalStage'], orient='row').write_parquet(
        path / 'part.parquet'
    )
    return str(path)


def _plausible(out: pl.DataFrame) -> dict[tuple[str, str], bool]:
    return {(disease, target): plausible for disease, target, plausible in out.rows()}


def test_pairs_only_from_multi_target_drugs_are_plausible(tmp_path: Path, multi_target_clinical: str) -> None:
    """The phase 1 row counts towards the 6 targets of CHEMBL_MULTI but is not in the list.

    (EFO_1, ENSG_1) is also supported by a 1-target drug and (EFO_1, ENSG_2) by rare-variant
    evidence, so neither is plausible.
    """
    rare = tmp_path / 'evidence_rare'
    rare.mkdir()
    pl.DataFrame({'diseaseId': ['EFO_1'], 'targetId': ['ENSG_2'], 'score': [0.9]}).write_parquet(rare / 'p.parquet')
    source = {'rare_variant_evidence': [str(rare)], 'clinical_precedence': multi_target_clinical}
    out = _run(tmp_path, source, {'max_targets_per_drug': 5})
    assert _plausible(out) == {
        ('EFO_1', 'ENSG_1'): False,
        ('EFO_1', 'ENSG_2'): False,
        ('EFO_1', 'ENSG_3'): True,
        ('EFO_1', 'ENSG_4'): True,
        ('EFO_1', 'ENSG_5'): True,
        ('EFO_3', 'ENSG_7'): False,
    }


def test_the_limit_counts_targets_at_every_stage(tmp_path: Path, multi_target_clinical: str) -> None:
    """With a limit of 6, CHEMBL_MULTI is within the limit."""
    out = _run(tmp_path, {'clinical_precedence': multi_target_clinical}, {'max_targets_per_drug': 6})
    assert out.height == 6
    assert not out['isPlausible'].any()


def test_no_limit_flags_no_pair(tmp_path: Path, multi_target_clinical: str) -> None:
    out = _run(tmp_path, {'clinical_precedence': multi_target_clinical})
    assert out.height == 6
    assert not out['isPlausible'].any()


def test_gold_standard_sets_can_be_excluded(tmp_path: Path) -> None:
    path = tmp_path / 'gold_standard'
    path.mkdir()
    rows = [
        {
            'gold_standard_info': {'gene_id': gene, 'highest_confidence': 'High'},
            'trait_info': {'ontology': [disease]},
            **({'metadata': {'set_label': label}} if label else {}),
        }
        for gene, disease, label in [
            ('ENSG_A', 'EFO_1', 'ot_platform'),
            ('ENSG_B', 'EFO_2', 'ProGeM'),
            # no set label: kept
            ('ENSG_C', 'EFO_3', None),
        ]
    ]
    (path / 'curation.json').write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    out = _run(tmp_path, {'gold_standard': str(path)}, {'gold_standard_excluded_sets': ['ot_platform']})
    assert out.rows() == [('EFO_2', 'ENSG_B', False), ('EFO_3', 'ENSG_C', False)]
    assert _run(tmp_path / 'all', {'gold_standard': str(path)}).height == 3
