"""Tests for UniProt variants evidence."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from pts.transformers.evidence.uniprot_variants import UNIPROT_VARIANTS, amino_acid_changes, uniprot_variants
from tests.evidence.fixtures import write_disease, write_literature, write_target


def test_score_is_the_confidence_score() -> None:
    df = pl.DataFrame({'confidence': ['high', 'medium', 'low', None]})
    assert df.select(UNIPROT_VARIANTS.score.alias('s'))['s'].to_list() == [1.0, 0.5, None, None]


def _write_variant(path: Path, consequences: dict[str, list[tuple[str | None, str | None]]]) -> str:
    """A variant output: each variant's transcript consequences as (targetId, aminoAcidChange)."""
    pl.DataFrame(
        {
            'variantId': list(consequences),
            'transcriptConsequences': [
                [{'targetId': target, 'aminoAcidChange': change} for target, change in rows]
                for rows in consequences.values()
            ],
        },
        schema={
            'variantId': pl.String,
            'transcriptConsequences': pl.List(pl.Struct({'targetId': pl.String, 'aminoAcidChange': pl.String})),
        },
    ).write_parquet(path)
    return str(path)


def test_amino_acid_change_is_the_first_on_each_target(tmp_path: Path) -> None:
    variant = _write_variant(
        tmp_path / 'variant.parquet',
        {
            'v1': [(None, 'X1Y'), ('ENSG2', 'A2B'), ('ENSG1', None), ('ENSG1', 'C3D')],
            'v2': [],
        },
    )
    changes = amino_acid_changes(pl.scan_parquet(variant)).collect().sort('targetId')
    assert changes.rows() == [('v1', 'ENSG1', None), ('v1', 'ENSG2', 'A2B')]


def test_long_variant_ids_are_hashed(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    src.mkdir()
    long_id = '1_100_' + 'A' * 400 + '_C'
    rows = [
        {
            'datasourceId': 'uniprot_variants',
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
            'variant': _write_variant(src / 'variant.parquet', {'1_100_A_C': [('ENSG2', 'A2B'), ('ENSG1', 'K10E')]}),
        },
        {'evidence': str(dst / 'valid'), 'failed_evidence': str(dst / 'failed')},
        {},
        None,
    )

    valid = pl.read_parquet(dst / 'valid').sort('variantId')
    assert valid['score'].to_list() == [1.0, 1.0]
    short, hashed = valid['variantId'].to_list()
    assert short == '1_100_A_C'
    assert hashed.startswith('OTVAR_')
    assert len(hashed) < 100
    assert valid['variantAminoAcidChange'].to_list() == ['K10E', None]
