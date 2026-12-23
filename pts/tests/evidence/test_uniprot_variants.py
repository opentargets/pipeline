"""Tests for UniProt variants evidence."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from pts.transformers.evidence.uniprot_variants import UNIPROT_VARIANTS, uniprot_variants
from pts.transformers.utils.variant import VARIANT_HASH_LENGTH, hash_long_variant_ids
from tests.evidence.fixtures import SETTINGS, write_disease, write_literature, write_target, write_variant


def test_score_is_the_confidence_score() -> None:
    df = pl.DataFrame({'confidence': ['high', 'medium', 'low', None]})
    assert df.select(UNIPROT_VARIANTS.score.alias('s'))['s'].to_list() == [1.0, 0.5, None, None]


def test_long_variant_ids_are_hashed(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    src.mkdir()
    long_id = '1_100_' + 'A' * 400 + '_C'
    rows = [
        {
            'datasourceId': 'uniprot_variants',
            'datatypeId': 'genetic_association',
            'targetFromSourceId': 'A1',
            'diseaseFromSourceMappedId': 'EFO_1',
            'diseaseFromSource': 'd',
            'variantRsId': 'rs1',
            'variantId': variant_id,
            'confidence': 'high',
            'literature': ['1'],
        }
        for variant_id in ('1_100_A_C', long_id)
    ]
    (src / 'uniprot_variants.json').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    dst = tmp_path / 'out'

    uniprot_variants(
        {
            'evidence': str(src / 'uniprot_variants.json'),
            'disease': write_disease(src / 'disease', ['EFO_1']),
            'target': write_target(src / 'target', ['ENSG1'], {'ENSG1': 'A1'}),
            'literature': write_literature(src / 'literature', {'1': '2020-01-01'}),
            'variant': write_variant(src / 'variant', ['1_100_A_C', _hashed(long_id)]),
        },
        {'evidence': str(dst / 'valid'), 'failed_evidence': str(dst / 'failed')},
        SETTINGS,
        None,
    )

    valid = pl.read_parquet(dst / 'valid').sort('variantId')
    assert valid['score'].to_list() == [1.0, 1.0]
    short, hashed = valid['variantId'].to_list()
    assert short == '1_100_A_C'
    assert hashed.startswith('OTVAR_')
    assert len(hashed) < 100


def _hashed(variant_id: str) -> str:
    return pl.select(hash_long_variant_ids(pl.lit(variant_id), threshold=VARIANT_HASH_LENGTH)).item()


def test_variant_ids_are_resolved_against_the_variant_index(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    src.mkdir()
    rows = [
        {
            'datasourceId': 'uniprot_variants',
            'datatypeId': 'genetic_association',
            'targetFromSourceId': 'A1',
            'diseaseFromSourceMappedId': 'EFO_1',
            'diseaseFromSource': 'd',
            'variantRsId': rs_id,
            'variantId': variant_id,
            'confidence': 'high',
            'literature': ['1'],
        }
        for variant_id, rs_id in (
            ('1_100_A_C', 'rs1'),  # in the index
            ('2_215408303_GTT_-', 'rs2'),  # a deletion the index has left-normalised, found by its rsId
            ('3_500_GT_-', 'rs3'),  # the rsId's variant deletes a different number of bases
            ('4_600_A_G', 'rs4'),  # not a deletion, not in the index
        )
    ]
    (src / 'uniprot_variants.json').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    dst = tmp_path / 'out'

    uniprot_variants(
        {
            'evidence': str(src / 'uniprot_variants.json'),
            'disease': write_disease(src / 'disease', ['EFO_1']),
            'target': write_target(src / 'target', ['ENSG1'], {'ENSG1': 'A1'}),
            'literature': write_literature(src / 'literature', {'1': '2020-01-01'}),
            'variant': write_variant(
                src / 'variant',
                ['1_100_A_C', '2_215408298_CTGT_C', '3_498_CGTA_C', '4_600_A_T'],
                {'2_215408298_CTGT_C': ['rs2'], '3_498_CGTA_C': ['rs3'], '4_600_A_T': ['rs4']},
            ),
        },
        {'evidence': str(dst / 'valid'), 'failed_evidence': str(dst / 'failed')},
        SETTINGS,
        None,
    )

    valid = pl.read_parquet(dst / 'valid').sort('variantRsId')
    assert valid.select('variantRsId', 'variantId').rows() == [
        ('rs1', '1_100_A_C'),
        ('rs2', '2_215408298_CTGT_C'),
        ('rs3', None),
        ('rs4', None),
    ]
