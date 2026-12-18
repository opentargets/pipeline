"""UniProt location evidence and HPA reliability, which the target dataset does not keep."""

from __future__ import annotations

import polars as pl

from pts.transformers.surfaceome import references as r
from pts.transformers.surfaceome.target_surface_accessibility import annotation_evidence
from tests.surfaceome.test_candidates import SLTERMS, _targets

ENTRY = """ID   ERBB2_HUMAN             Reviewed;        1255 AA.
AC   P00001; Q00001;
CC   -!- FUNCTION: A receptor. {ECO:0000269|PubMed:1}.
CC   -!- SUBCELLULAR LOCATION: Cell membrane {ECO:0000269|PubMed:32381043};
CC       Single-pass type I membrane protein {ECO:0000255}. Early endosome
CC       {ECO:0000269|Ref.3, ECO:0000250|UniProtKB:P12345}. Cytoplasm.
CC       Note=Internalized {ECO:0000269|PubMed:9}.
CC   -!- SUBCELLULAR LOCATION: [Isoform 2]: Nucleus {ECO:0000305}.
CC   -----------------------------------------------------------------------
DR   GO; GO:0005886; C:plasma membrane; IDA:UniProtKB.
//
"""


def test_each_location_keeps_its_own_evidence_up_to_the_note() -> None:
    out = r.uniprot_location_evidence(iter(ENTRY.splitlines()))

    assert out.rows() == [
        ('P00001', None, 'Cell membrane; Single-pass type I membrane protein', 'ECO:0000269', 'PubMed:32381043'),
        ('P00001', None, 'Early endosome', 'ECO:0000269', 'Ref.3'),
        ('P00001', None, 'Early endosome', 'ECO:0000250', 'UniProtKB:P12345'),
        ('P00001', 'Isoform 2', 'Nucleus', 'ECO:0000305', None),
    ]


def test_the_key_ignores_the_space_the_target_step_leaves_for_a_brace() -> None:
    keys = pl.select(r.location_key(pl.lit('Cell membrane ;  Single-pass type I membrane protein'))).item()

    assert keys == 'Cell membrane; Single-pass type I membrane protein'


def test_hpa_reliability_is_per_main_and_additional_location() -> None:
    hpa = pl.DataFrame({
        'Gene': ['ENSG02'],
        'Main location': ['Nucleoplasm'],
        'Additional location': ['Plasma membrane'],
        'Enhanced': [''],
        'Supported': ['Nucleoplasm'],
        'Approved': [''],
        'Uncertain': ['Plasma membrane'],
    })

    assert r.hpa_reliability(hpa).sort('locationSource').rows() == [
        ('ENSG02', 'HPA_additional', 'Plasma membrane', 'Uncertain'),
        ('ENSG02', 'HPA_main', 'Nucleoplasm', 'Supported'),
    ]


def test_the_evidence_rows_carry_uniprot_references_and_hpa_reliability() -> None:
    uniprot = pl.DataFrame(
        [
            ('P00001', 'Isoform 2', 'Apical cell membrane', 'ECO:0000269', 'PubMed:1'),
            ('P00001', 'Isoform 2', 'Apical cell membrane', 'ECO:0000250', 'UniProtKB:P12345'),
        ],
        schema=r.UNIPROT_EVIDENCE_SCHEMA,
        orient='row',
    )
    hpa = pl.DataFrame({
        'targetId': ['ENSG02'],
        'locationSource': ['HPA_additional'],
        'location': ['Plasma membrane'],
        'reliability': ['Approved'],
    })

    out = annotation_evidence(
        _targets(),
        SLTERMS,
        pl.DataFrame({'id': [], 'label': []}, schema=dict.fromkeys(['id', 'label'], pl.String)),
        uniprot,
        hpa,
    )

    uni = out.filter(pl.col('datasourceId') == 'uniprot').select('location', 'evidenceCode', 'reference').rows()
    assert sorted(uni, key=str) == sorted(
        [
            ('Apical cell membrane', 'ECO:0000250', 'UniProtKB:P12345'),
            ('Apical cell membrane', 'ECO:0000269', 'PubMed:1'),
            ('Nucleus', None, None),
        ],
        key=str,
    )
    assert out.filter(pl.col('datasourceId') == 'hpa').select('targetId', 'reliability').rows() == [
        ('ENSG02', 'Approved'),
        ('ENSG03', None),
    ]
