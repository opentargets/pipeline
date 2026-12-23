"""Tests for the pharmacogenetics step."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl
import pytest
from loguru import logger
from ot_datamodels.outputs.pharmacogenomics import Pharmacogenomics

from pts.schemas.dataset.conform import conformed_schema
from pts.schemas.dataset.validate import validate_dataset
from pts.schemas.pharmacogenetics import PHARMACOGENOMICS
from pts.transformers import pharmacogenetics as pgx
from pts.transformers.pharmacogenetics import (
    add_pharmacogenomics_id,
    add_variant_id,
    annotate_phenotype,
    enrich_with_drugs,
    find_unparsed_texts,
    pharmacogenetics,
)
from pts.transformers.utils.disease_mapping.normalise import normalise_term
from tests.evidence.fixtures import write_ontoma_lut

PGX_SCHEMA = {
    'genotypeAnnotationText': pl.String,
    'phenotypeText': pl.String,
    'phenotypeFromSourceId': pl.String,
    'studyId': pl.String,
}
LUT_SCHEMA = {'genotypeAnnotationText': pl.String, 'phenotypeText': pl.List(pl.String)}

PGX_ROWS = [
    ('parsed', 'verbose', None, 's1'),
    ('parsed empty', 'verbose', None, 's2'),
    ('unparsed b', 'verbose', None, 's3'),
    ('unparsed a', 'verbose', None, 's4'),
    (None, 'verbose', None, 's5'),
]
LUT_ROWS = [('parsed', ['increased response']), ('parsed empty', [])]

DRUGS = pl.List(pl.Struct({'drugFromSource': pl.String}))
ENRICH_SCHEMA = {
    'studyId': pl.String,
    'targetFromSourceId': pl.String,
    'drugs': DRUGS,
}
MOLECULE_SCHEMA = {'id': pl.String, 'name': pl.String}
MOA_SCHEMA = {'chemblIds': pl.List(pl.String), 'targets': pl.List(pl.String)}


@pytest.fixture
def pgx_df() -> pl.DataFrame:
    return pl.DataFrame(PGX_ROWS, schema=PGX_SCHEMA, orient='row')


@pytest.fixture
def lut_df() -> pl.DataFrame:
    return pl.DataFrame(LUT_ROWS, schema=LUT_SCHEMA, orient='row')


def _rows(df: pl.DataFrame) -> list[tuple]:
    return sorted(df.rows(), key=repr)


class TestFindUnparsedTexts:
    def test_texts_missing_from_the_lookup_are_returned_sorted(self, pgx_df, lut_df) -> None:
        assert find_unparsed_texts(pgx_df, lut_df) == ['unparsed a', 'unparsed b']

    def test_empty_when_everything_is_parsed(self, lut_df) -> None:
        df = pl.DataFrame(
            [('parsed', None, None, 's1'), ('parsed empty', None, None, 's2')], schema=PGX_SCHEMA, orient='row'
        )
        assert find_unparsed_texts(df, lut_df) == []


class TestAnnotatePhenotype:
    def test_unparsed_rows_are_kept_with_a_null_phenotype(self, pgx_df, lut_df) -> None:
        rows = dict(annotate_phenotype(pgx_df, lut_df).select('studyId', 'phenotypeText').rows())
        assert rows == {
            's1': 'increased response',
            's2': None,
            's3': None,
            's4': None,
            's5': None,
        }

    def test_one_row_per_phenotype_and_identical_rows_once(self, lut_df) -> None:
        lut = pl.DataFrame([('multi', ['a', 'b', 'a'])], schema=LUT_SCHEMA, orient='row')
        df = pl.DataFrame(
            [('multi', 'verbose', 'X', 's1'), ('multi', 'other', None, 's1')], schema=PGX_SCHEMA, orient='row'
        )
        out = annotate_phenotype(df, lut)
        assert out.select('studyId', 'phenotypeText').rows() == [('s1', 'a'), ('s1', 'b')]
        assert 'phenotypeFromSourceId' not in out.columns

    def test_matches_spark_baseline(self, pgx_df, lut_df) -> None:
        out = annotate_phenotype(pgx_df, lut_df).select('genotypeAnnotationText', 'studyId', 'phenotypeText')
        # expected rows captured from the removed pyspark implementation
        assert _rows(out) == [
            ('parsed empty', 's2', None),
            ('parsed', 's1', 'increased response'),
            ('unparsed a', 's4', None),
            ('unparsed b', 's3', None),
            (None, 's5', None),
        ]


GENOTYPES = [
    ('1_100_C_C,T', 's1'),
    ('2_200_A_G,T', 's2'),
    ('3_300_G_G', 's3'),
    (None, 's4'),
    ('4_400_A_', 's5'),
    ('5_500_A', 's6'),
    ('6_600__G', 's7'),
    ('7_700_A_G,', 's8'),
    ('8_800_A_G_extra', 's9'),
    ('1_100_C_C,T', 's10'),
]


def _genotypes() -> pl.DataFrame:
    return pl.DataFrame(GENOTYPES, schema={'genotypeId': pl.String, 'studyId': pl.String}, orient='row')


def test_variant_id_from_genotype() -> None:
    out = add_variant_id(_genotypes())
    by_study = {
        s: sorted(v for sid, v in out.select('studyId', 'variantId').rows() if sid == s) for s in out['studyId']
    }
    assert by_study['s1'] == ['1_100_C_T']
    assert by_study['s2'] == ['2_200_A_G', '2_200_A_T']
    assert by_study['s3'] == [None]
    assert by_study['s4'] == [None]
    assert by_study['s10'] == ['1_100_C_T']


def test_empty_alt_gives_null_variant_id() -> None:
    out = dict(
        add_variant_id(_genotypes())
        .filter(pl.col('studyId').is_in(['s5', 's6', 's7']))
        .select('studyId', 'variantId')
        .rows()
    )
    assert out == {'s5': None, 's6': None, 's7': None}


def test_variant_id_trailing_comma_and_extra_tokens() -> None:
    out = add_variant_id(_genotypes())
    by_study = {s: sorted(v for sid, v in out.select('studyId', 'variantId').rows() if sid == s) for s in ['s8', 's9']}
    assert by_study == {'s8': ['7_700_A_', '7_700_A_G'], 's9': ['8_800_A_G']}


def test_variant_id_matches_spark_baseline() -> None:
    # expected rows captured from the removed pyspark implementation
    assert _rows(add_variant_id(_genotypes()).select('genotypeId', 'studyId', 'variantId')) == [
        ('1_100_C_C,T', 's1', '1_100_C_T'),
        ('1_100_C_C,T', 's10', '1_100_C_T'),
        ('2_200_A_G,T', 's2', '2_200_A_G'),
        ('2_200_A_G,T', 's2', '2_200_A_T'),
        ('3_300_G_G', 's3', None),
        ('4_400_A_', 's5', None),
        ('5_500_A', 's6', None),
        ('6_600__G', 's7', None),
        ('7_700_A_G,', 's8', '7_700_A_'),
        ('7_700_A_G,', 's8', '7_700_A_G'),
        ('8_800_A_G_extra', 's9', '8_800_A_G'),
        (None, 's4', None),
    ]


def _molecules(rows: list[tuple[str | None, str | None]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=MOLECULE_SCHEMA, orient='row')


def _moa(rows: list[tuple[list[str] | None, list[str | None] | None]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=MOA_SCHEMA, orient='row')


def _annotations(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=ENRICH_SCHEMA, orient='row')


def test_drug_name_lut_lowercases_and_takes_max_id() -> None:
    out = enrich_with_drugs(
        _annotations([('s1', 'ENSG1', [{'drugFromSource': 'Warfarin'}])]),
        _molecules([('CHEMBL10', 'WARFARIN'), ('CHEMBL9', 'warfarin'), (None, 'Warfarin'), ('CHEMBL1', None)]),
        _moa([]),
    )
    assert out['drugs'].to_list() == [[{'drugFromSource': 'warfarin', 'drugId': 'CHEMBL9'}]]


def test_is_direct_target_null_is_false() -> None:
    out = enrich_with_drugs(
        _annotations([
            ('no moa', 'ENSG1', [{'drugFromSource': 'a'}]),
            ('no target', None, [{'drugFromSource': 'b'}]),
            ('other target', 'ENSG1', [{'drugFromSource': 'b'}]),
            ('unknown drug', 'ENSG1', [{'drugFromSource': 'z'}]),
        ]),
        _molecules([('CHEMBL_A', 'a'), ('CHEMBL_B', 'b')]),
        _moa([(['CHEMBL_B'], ['ENSG2', None])]),
    )
    assert dict(out.select('studyId', 'isDirectTarget').rows()) == {
        'no moa': False,
        'no target': False,
        'other target': False,
        'unknown drug': False,
    }


def test_is_direct_target_with_a_null_among_the_targets() -> None:
    out = enrich_with_drugs(
        _annotations([('s1', 'ENSG1', [{'drugFromSource': 'b'}])]),
        _molecules([('CHEMBL_B', 'b')]),
        _moa([(['CHEMBL_B'], [None, 'ENSG1'])]),
    )
    assert out['isDirectTarget'].to_list() == [True]


def test_rows_without_drugs_are_dropped_and_counted() -> None:
    messages: list[str] = []
    sink_id = logger.add(messages.append, level='INFO')
    try:
        out = enrich_with_drugs(
            _annotations([
                ('null', 'ENSG1', None),
                ('empty', 'ENSG1', []),
                ('kept', 'ENSG1', [{'drugFromSource': 'a'}]),
            ]),
            _molecules([('CHEMBL_A', 'a')]),
            _moa([]),
        )
    finally:
        logger.remove(sink_id)
    assert out['studyId'].to_list() == ['kept']
    assert any('2 rows without drugs' in m for m in messages)


def test_direct_target_split_rows() -> None:
    out = enrich_with_drugs(
        _annotations([
            (
                's1',
                'ENSG1',
                [{'drugFromSource': 'a'}, {'drugFromSource': 'b'}, {'drugFromSource': 'c'}, {'drugFromSource': 'a'}],
            )
        ]),
        _molecules([('CHEMBL_A', 'a'), ('CHEMBL_B', 'b'), ('CHEMBL_C', 'c')]),
        _moa([(['CHEMBL_B', 'CHEMBL_X'], ['ENSG1']), (['CHEMBL_A'], []), (['CHEMBL_C'], None)]),
    )
    assert out.select('isDirectTarget', 'drugs').rows() == [
        (False, [{'drugFromSource': 'a', 'drugId': 'CHEMBL_A'}, {'drugFromSource': 'c', 'drugId': 'CHEMBL_C'}]),
        (True, [{'drugFromSource': 'b', 'drugId': 'CHEMBL_B'}]),
    ]


def test_case_variants_of_a_drug_are_kept_apart() -> None:
    out = enrich_with_drugs(
        _annotations([('s1', 'ENSG1', [{'drugFromSource': 'A'}, {'drugFromSource': 'a'}])]),
        _molecules([('CHEMBL_A', 'a')]),
        _moa([]),
    )
    assert out['drugs'].to_list() == [[{'drugFromSource': 'a', 'drugId': 'CHEMBL_A'}] * 2]


ENRICH_ROWS = [
    (
        's1',
        'ENSG1',
        [{'drugFromSource': 'a'}, {'drugFromSource': 'B'}, {'drugFromSource': 'a'}, {'drugFromSource': 'A'}],
    ),
    ('s2', None, [{'drugFromSource': 'b'}]),
    ('s3', 'ENSG2', [{'drugFromSource': 'unknown'}, {'drugFromSource': None}]),
    ('s4', 'ENSG1', None),
    ('s5', 'ENSG1', []),
    ('s1', 'ENSG1', [{'drugFromSource': 'c'}]),
]
MOLECULE_ROWS = [('CHEMBL_A', 'a'), ('CHEMBL_A2', 'A'), ('CHEMBL_B', 'b'), ('CHEMBL_C', 'C'), (None, 'c')]
MOA_ROWS = [
    (['CHEMBL_B'], ['ENSG1', None]),
    (['CHEMBL_A2', 'CHEMBL_C'], ['ENSG2']),
    (['CHEMBL_C'], ['ENSG1']),
    (None, ['ENSG1']),
]


def test_enrich_matches_spark_baseline() -> None:
    out = enrich_with_drugs(_annotations(ENRICH_ROWS), _molecules(MOLECULE_ROWS), _moa(MOA_ROWS)).select(
        'studyId', 'targetFromSourceId', 'isDirectTarget', 'drugs'
    )

    def drugs_sorted(rows: list[tuple]) -> list[tuple]:
        return sorted(((*r[:-1], sorted(r[-1], key=repr)) for r in rows), key=repr)

    # expected rows captured from the removed pyspark implementation
    assert drugs_sorted(out.rows()) == [
        ('s1', 'ENSG1', False, [{'drugFromSource': 'a', 'drugId': 'CHEMBL_A2'}] * 2),
        ('s1', 'ENSG1', True, [{'drugFromSource': 'b', 'drugId': 'CHEMBL_B'}]),
        ('s1', 'ENSG1', True, [{'drugFromSource': 'c', 'drugId': 'CHEMBL_C'}]),
        ('s2', None, False, [{'drugFromSource': 'b', 'drugId': 'CHEMBL_B'}]),
        (
            's3',
            'ENSG2',
            False,
            [{'drugFromSource': 'unknown', 'drugId': None}, {'drugFromSource': None, 'drugId': None}],
        ),
    ]


PUBLISHED_COLUMNS = [
    'pharmacogenomicsId',
    'datasourceId',
    'datasourceVersion',
    'datatypeId',
    'directionality',
    'evidenceLevel',
    'genotype',
    'genotypeAnnotationText',
    'genotypeId',
    'haplotypeFromSourceId',
    'haplotypeId',
    'literature',
    'pgxCategory',
    'phenotypeFromSourceId',
    'phenotypeText',
    'variantAnnotation',
    'studyId',
    'targetFromSourceId',
    'targetId',
    'variantFunctionalConsequenceId',
    'variantRsId',
    'variantId',
    'isDirectTarget',
    'drugs',
]

CLINPGX_RECORD = {
    'datasourceId': 'clinpgx',
    'datasourceVersion': '2026-07-05',
    'datatypeId': 'clinical_annotation',
    'studyId': '655384602',
    'evidenceLevel': '3',
    'literature': ['17588543'],
    'genotype': 'CT',
    'genotypeAnnotationText': 'parsed',
    'drugs': [{'drugFromSource': 'Risperidone'}],
    'pgxCategory': 'efficacy',
    'phenotypeText': 'Schizophrenia',
    'phenotypeFromSourceId': 'MONDO_0005090',
    'genotypeId': '1_163063901_C_C,T',
    'variantRsId': 'rs951439',
    'variantFunctionalConsequenceId': 'SO_0001631',
    'targetFromSourceId': 'ENSG00000117152',
    'variantAnnotation': [
        {
            'literature': '1',
            'effect': 'x',
            'id': 'v1',
            'entity': 'e',
            'effectType': 'drug',
            'effectDescription': 'd',
            'directionality': 'up',
            'comparisonAlleleOrGenotype': 'T',
            'baseAlleleOrGenotype': 'C',
        }
    ],
}


def _write_inputs(root: Path, records: list[dict], phenotypes: list[dict]) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    clinpgx = root / 'clinpgx_annotation.json.gz'
    clinpgx.write_bytes(gzip.compress(''.join(json.dumps(r) + '\n' for r in records).encode()))
    (root / 'phenotypes.json').write_text(json.dumps(phenotypes))
    (root / 'drug_molecule').mkdir()
    _molecules([('CHEMBL85', 'RISPERIDONE')]).write_parquet(root / 'drug_molecule' / 'part-0.parquet')
    (root / 'target').mkdir()
    pl.DataFrame({'id': ['ENSG00000117152']}).write_parquet(root / 'target' / 'part-0.parquet')
    (root / 'moa').mkdir()
    _moa([(['CHEMBL85'], ['ENSG00000117152'])]).write_parquet(root / 'moa' / 'part-0.parquet')
    return {
        'clinpgx': str(clinpgx),
        'phenotypes': str(root / 'phenotypes.json'),
        'ontoma_disease_label_lut': write_ontoma_lut(
            root / 'label_lut', 'label', normalise_term('increased response'), 'EFO_0000001'
        ),
        'target': str(root / 'target'),
        'drug_molecule': str(root / 'drug_molecule'),
        'drug_mechanism_of_action': str(root / 'moa'),
    }


def _destination(root: Path) -> dict[str, str]:
    return {'associations': str(root / 'out'), 'unparsed_texts': str(root / 'unparsed_texts.json')}


def _read_output(path: str) -> pl.DataFrame:
    return pl.read_parquet(f'{path}/*.parquet')


def test_output_schema_is_published(tmp_path: Path) -> None:
    source = _write_inputs(
        tmp_path / 'in',
        [CLINPGX_RECORD, {**CLINPGX_RECORD, 'genotypeAnnotationText': 'unmapped'}],
        [{'genotypeAnnotationText': 'parsed', 'phenotypeText': ['increased response']}],
    )
    destination = _destination(tmp_path)
    pharmacogenetics(source, destination, {}, None)
    out = _read_output(destination['associations'])
    assert list(PHARMACOGENOMICS) == PUBLISHED_COLUMNS
    assert out.schema == conformed_schema(PHARMACOGENOMICS, Pharmacogenomics)
    assert out.select('genotypeAnnotationText', 'phenotypeText', 'phenotypeFromSourceId', 'variantId').rows() == [
        ('parsed', 'increased response', 'EFO_0000001', '1_163063901_C_T'),
        ('unmapped', None, None, '1_163063901_C_T'),
    ]
    assert out['drugs'].to_list()[0] == [{'drugFromSource': 'risperidone', 'drugId': 'CHEMBL85'}]
    assert out['isDirectTarget'].to_list() == [True, True]
    assert out['variantAnnotation'].to_list()[0][0]['baseAlleleOrGenotype'] == 'C'


def test_electronic_mechanism_makes_the_gene_a_direct_target(tmp_path: Path) -> None:
    """CHEMBL85 has only an electronic mechanism; its target is still a direct target."""
    source = _write_inputs(
        tmp_path / 'in',
        [CLINPGX_RECORD],
        [{'genotypeAnnotationText': 'parsed', 'phenotypeText': ['increased response']}],
    )
    electronic = pl.DataFrame(
        [(['CHEMBL85'], ['ENSG00000117152'], 'electronic')],
        schema=MOA_SCHEMA | {'curation': pl.String},
        orient='row',
    )
    electronic.write_parquet(tmp_path / 'in' / 'moa' / 'part-0.parquet')
    destination = _destination(tmp_path)
    pharmacogenetics(source, destination, {}, None)
    out = _read_output(destination['associations'])
    assert out['isDirectTarget'].to_list() == [True]
    assert out['drugs'].to_list() == [[{'drugFromSource': 'risperidone', 'drugId': 'CHEMBL85'}]]


def test_empty_input_writes_empty_outputs(tmp_path: Path) -> None:
    source = _write_inputs(tmp_path / 'in', [], [])
    destination = _destination(tmp_path)
    pharmacogenetics(source, destination, {}, None)
    out = _read_output(destination['associations'])
    assert out.height == 0
    assert out.schema == conformed_schema(PHARMACOGENOMICS, Pharmacogenomics)
    assert json.loads(Path(destination['unparsed_texts']).read_text()) == []


def test_shared_and_duplicate_alt_genotypes_give_one_row_each(tmp_path: Path) -> None:
    records = [
        {**CLINPGX_RECORD, 'studyId': 's1', 'genotypeId': '1_100_C_T,T'},
        {**CLINPGX_RECORD, 'studyId': 's2', 'genotypeId': '1_100_C_T,T'},
    ]
    source = _write_inputs(
        tmp_path / 'in', records, [{'genotypeAnnotationText': 'parsed', 'phenotypeText': ['increased response']}]
    )
    destination = _destination(tmp_path)
    pharmacogenetics(source, destination, {}, None)
    out = _read_output(destination['associations'])
    assert sorted(out.select('studyId', 'variantId').rows()) == [('s1', '1_100_C_T'), ('s2', '1_100_C_T')]


def test_homozygous_alternate_genotype_rows_pass_writes(tmp_path: Path) -> None:
    annotation = [{**CLINPGX_RECORD['variantAnnotation'][0], 'id': '1'}]
    records = [{**CLINPGX_RECORD, 'genotypeId': '1_100_C_T,T', 'variantAnnotation': annotation}]
    source = _write_inputs(
        tmp_path / 'in', records, [{'genotypeAnnotationText': 'parsed', 'phenotypeText': ['increased response']}]
    )
    destination = _destination(tmp_path)
    pharmacogenetics(source, destination, {}, None)
    validate_dataset(Pharmacogenomics, destination['associations'])
    out = _read_output(destination['associations'])
    assert out.columns[0] == 'pharmacogenomicsId'
    assert out.height == 1  # the two genotype rows collapse upstream, so this never reaches the duplicate path
    assert out['pharmacogenomicsId'].n_unique() == out.height


def test_full_row_duplicates_pass_writes(tmp_path: Path) -> None:
    annotation = [{**CLINPGX_RECORD['variantAnnotation'][0], 'id': '1'}]
    record = {**CLINPGX_RECORD, 'variantAnnotation': annotation}
    records = [record, {**record, 'drugs': [{'drugFromSource': 'RISPERIDONE'}]}]
    source = _write_inputs(
        tmp_path / 'in', records, [{'genotypeAnnotationText': 'parsed', 'phenotypeText': ['increased response']}]
    )
    destination = _destination(tmp_path)
    pharmacogenetics(source, destination, {}, None)
    validate_dataset(Pharmacogenomics, destination['associations'])
    out = _read_output(destination['associations'])
    assert out.height == 2
    assert out.drop('pharmacogenomicsId').n_unique() == 1
    assert out['pharmacogenomicsId'].n_unique() == 2


def test_missing_column_in_a_non_empty_input_raises(tmp_path: Path) -> None:
    record = {k: v for k, v in CLINPGX_RECORD.items() if k != 'drugs'}
    source = _write_inputs(tmp_path / 'in', [record], [{'genotypeAnnotationText': 'parsed', 'phenotypeText': []}])
    with pytest.raises(ValueError, match="'drugs'"):
        pharmacogenetics(source, _destination(tmp_path), {}, None)


def test_missing_column_in_a_non_empty_phenotypes_lookup_raises(tmp_path: Path) -> None:
    source = _write_inputs(tmp_path / 'in', [CLINPGX_RECORD], [{'genotypeAnnotationText': 'parsed'}])
    with pytest.raises(ValueError, match="'phenotypeText'"):
        pharmacogenetics(source, _destination(tmp_path), {}, None)


class TestStep:
    """The step writes the unparsed texts and warns, without calling any external API."""

    def _run(self, monkeypatch, tmp_path, rows: list[tuple]) -> tuple[list[str], list[str]]:
        records = [
            {**dict(zip(PGX_SCHEMA, row, strict=True)), 'genotypeId': None, 'drugs': None, 'targetFromSourceId': None}
            for row in rows
        ]
        source = _write_inputs(
            tmp_path / 'in', records, [{'genotypeAnnotationText': t, 'phenotypeText': p} for t, p in LUT_ROWS]
        )
        monkeypatch.setattr(pgx, 'add_variant_id', lambda df: df.with_columns(variantId=pl.lit(None, pl.String)))
        monkeypatch.setattr(
            pgx, 'add_efo_mapping', lambda lf, **_: lf.with_columns(diseaseFromSourceMappedId=pl.lit(None, pl.String))
        )
        monkeypatch.setattr(pgx, 'enrich_with_drugs', lambda df, *_: df.with_columns(isDirectTarget=pl.lit(False)))

        destination = _destination(tmp_path)
        messages: list[str] = []
        sink_id = logger.add(messages.append, level='WARNING')
        try:
            pharmacogenetics(source, destination, {}, None)
        finally:
            logger.remove(sink_id)
        self.out = _read_output(destination['associations'])
        return json.loads(Path(destination['unparsed_texts']).read_text()), messages

    def test_unparsed_texts_are_written_and_warned(self, monkeypatch, tmp_path) -> None:
        unparsed, messages = self._run(monkeypatch, tmp_path, PGX_ROWS)
        assert unparsed == ['unparsed a', 'unparsed b']
        assert any('2 genotypeAnnotationText' in m for m in messages)
        assert self.out.height == 5
        assert self.out['phenotypeText'].null_count() == 4

    def test_an_empty_list_is_written_when_everything_is_parsed(self, monkeypatch, tmp_path) -> None:
        unparsed, messages = self._run(monkeypatch, tmp_path, [('parsed', None, None, 's1')])
        assert unparsed == []
        assert messages == []


def _id_frame(rows: list[dict]) -> pl.DataFrame:
    schema = {name: dtype for name, dtype in PHARMACOGENOMICS.items() if name != 'pharmacogenomicsId'}
    return pl.DataFrame([{name: row.get(name) for name in schema} for row in rows], schema=schema)


ID_ROWS = [
    {'studyId': 's1', 'genotypeId': '1_100_C_T,T', 'literature': ['1', '2'], 'isDirectTarget': True},
    {'studyId': 's1', 'genotypeId': '1_100_C_T,T', 'literature': ['1', '2'], 'isDirectTarget': True},
    {'studyId': 's2', 'drugs': [{'drugFromSource': 'a', 'drugId': None}]},
    {'studyId': 's3', 'variantAnnotation': [{'id': '1', 'effect': None}]},
]


class TestPharmacogenomicsId:
    def test_is_first_unique_non_negative_and_repeatable(self) -> None:
        df = _id_frame(ID_ROWS)
        out = add_pharmacogenomics_id(df)
        assert out.columns == ['pharmacogenomicsId', *df.columns]
        assert out.schema['pharmacogenomicsId'] == pl.Int64
        assert out['pharmacogenomicsId'].n_unique() == out.height
        assert (out['pharmacogenomicsId'] >= 0).all()
        assert out.equals(add_pharmacogenomics_id(df))
        assert out.drop('pharmacogenomicsId').equals(df)

    def test_row_order_does_not_change_ids(self) -> None:
        df = _id_frame(ID_ROWS)
        out = add_pharmacogenomics_id(df)
        shuffled = add_pharmacogenomics_id(df.sample(fraction=1.0, shuffle=True, seed=3).reverse())
        assert _rows(shuffled) == _rows(out)

    def test_identical_rows_get_distinct_ids(self) -> None:
        out = add_pharmacogenomics_id(_id_frame(ID_ROWS[:2]))
        assert out.drop('pharmacogenomicsId').n_unique() == 1
        assert out['pharmacogenomicsId'].n_unique() == 2

    @pytest.mark.parametrize(
        ('a', 'b'),
        [
            ({'genotype': None}, {'genotype': ''}),
            ({'literature': []}, {'literature': None}),
            ({'literature': ['1', '2']}, {'literature': ['2', '1']}),
            ({'literature': [None]}, {'literature': []}),
            ({'drugs': [{'drugFromSource': 'a', 'drugId': None}]}, {'drugs': [{'drugFromSource': 'a', 'drugId': ''}]}),
            ({'drugs': [None]}, {'drugs': [{'drugFromSource': None, 'drugId': None}]}),
            ({'isDirectTarget': None}, {'isDirectTarget': False}),
            ({'genotype': 'a', 'genotypeId': 'b'}, {'genotype': 'ab', 'genotypeId': None}),
        ],
    )
    def test_null_empty_and_order_variants_get_distinct_ids(self, a: dict, b: dict) -> None:
        out = add_pharmacogenomics_id(_id_frame([a, b]))
        assert out['pharmacogenomicsId'].n_unique() == 2

    def test_empty_frame(self) -> None:
        out = add_pharmacogenomics_id(_id_frame([]))
        assert out.height == 0
        assert out.schema['pharmacogenomicsId'] == pl.Int64


def test_target_id_is_null_for_a_gene_the_target_index_lacks(tmp_path: Path) -> None:
    unknown = {**CLINPGX_RECORD, 'targetFromSourceId': 'ENSG00000206237'}
    no_target = {**CLINPGX_RECORD, 'targetFromSourceId': None}
    source = _write_inputs(tmp_path / 'in', [CLINPGX_RECORD, unknown, no_target], [])
    destination = _destination(tmp_path)
    pharmacogenetics(source, destination, {}, None)
    out = _read_output(destination['associations'])
    assert set(out.select('targetFromSourceId', 'targetId').rows()) == {
        ('ENSG00000117152', 'ENSG00000117152'),
        ('ENSG00000206237', None),
        (None, None),
    }
    assert out.height == 3
