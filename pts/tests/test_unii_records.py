"""Tests for the molecule records of INN substances ChEMBL does not have."""

import polars as pl
import pytest

from pts.schemas.drug_molecule import label_source_schema
from pts.transformers.utils import obsolete_id_map
from pts.transformers.utils.unii import name_links, unii_annotations
from pts.transformers.utils.unii_records import drug_type, new_records

RECORD_COLUMNS = ['UNII', 'DISPLAY_NAME', 'NCIT', 'INN_ID', 'INCHIKEY', 'SMILES', 'SUBSTANCE_TYPE']


def records() -> pl.DataFrame:
    return pl.DataFrame(
        [
            ('U_IPA0000A', 'IPAROMLIMAB', 'C184', '1', None, None, 'protein'),
            ('U_BIR0000B', 'BIRELENTINIB', None, '2', 'KEY-BIR', 'C1CC', 'chemical'),
            ('U_DARA000C', 'DARAXONRASIB', None, '3', 'KEY-DARA', 'C2CC', 'chemical'),
            ('U_ADA0000D', 'ADALIMUMAB', None, '4', None, None, 'protein'),
            ('U_TWIN000E', 'TWINOL', None, '5', 'KEY-TWIN', 'C3', 'chemical'),
            ('U_TWIN000F', 'TWINAMIDE', None, '6', 'KEY-TWIN', 'C3', 'chemical'),
            ('U_AMB0000G', 'AMBIGUMAB', None, '7', None, None, 'protein'),
        ],
        schema=RECORD_COLUMNS,
        orient='row',
    )


def names() -> pl.DataFrame:
    return pl.DataFrame(
        [
            ('iparomlimab [INN]', 'cn', 'U_IPA0000A'),
            ('QL-1604', 'cd', 'U_IPA0000A'),
            ('IPABRAND', 'bn', 'U_IPA0000A'),
            ('birelentinib [INN]', 'cn', 'U_BIR0000B'),
            ('daraxonrasib [INN]', 'cn', 'U_DARA000C'),
            ('adalimumab [INN]', 'cn', 'U_ADA0000D'),
            ('ADALIMUMAB', 'of', 'U_ADA0000D'),
            ('twinol [INN]', 'cn', 'U_TWIN000E'),
            ('twinamide [INN]', 'cn', 'U_TWIN000F'),
            ('ambigumab [INN]', 'cn', 'U_AMB0000G'),
            ('XY-12345', 'cd', 'U_AMB0000G'),
        ],
        schema=['NAME', 'TYPE', 'UNII'],
        orient='row',
    )


def molecules(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            'id': pl.String,
            'name': pl.String,
            'parentId': pl.String,
            'inchiKey': pl.String,
            'synonyms': label_source_schema,
        },
    )


CHEMBL = [
    {'id': 'CHEMBL1', 'name': None, 'inchiKey': 'KEY-DARA'},
    {'id': 'CHEMBL2', 'name': 'ADALIMUMAB'},
    {'id': 'CHEMBL3', 'name': 'TWINOL-LIKE', 'inchiKey': 'KEY-TWIN'},
    # a code of ambigumab is also a ChEMBL synonym of two molecules, so no name link either
    {'id': 'CHEMBL4', 'name': 'X', 'synonyms': [{'label': 'XY 12345', 'source': 'ChEMBL'}]},
    {'id': 'CHEMBL5', 'name': 'Y', 'synonyms': [{'label': 'XY-12345', 'source': 'ChEMBL'}]},
]


def created(rows: list[dict] = CHEMBL) -> dict[str, dict]:
    mols = molecules(rows)
    annotations = unii_annotations(records(), names())
    links = name_links(mols, records(), names(), annotations)
    return {r['id']: r for r in new_records(mols, records(), names(), annotations, links).to_dicts()}


class TestNewRecords:
    def test_only_substances_chembl_does_not_have_become_molecules(self) -> None:
        # dara matches by structure, adalimumab by name, the twins' structure is in ChEMBL,
        # and ambigumab's code is a ChEMBL synonym
        assert set(created()) == {'U_IPA0000A', 'U_BIR0000B'}

    def test_a_protein_record(self) -> None:
        row = created()['U_IPA0000A']
        assert (row['name'], row['drugType'], row['inchiKey'], row['canonicalSmiles']) == (
            'IPAROMLIMAB',
            'Antibody',
            None,
            None,
        )
        assert row['synonyms'] == [{'label': 'iparomlimab', 'source': 'UNII'}, {'label': 'QL-1604', 'source': 'UNII'}]
        assert row['tradeNames'] == [{'label': 'IPABRAND', 'source': 'UNII'}]
        assert row['crossReferences'] == [
            {'source': 'UNII', 'ids': ['U_IPA0000A']},
            {'source': 'NCIt', 'ids': ['C184']},
        ]

    def test_a_chemical_takes_its_unii_structure(self) -> None:
        row = created()['U_BIR0000B']
        assert (row['drugType'], row['inchiKey'], row['canonicalSmiles']) == ('Small molecule', 'KEY-BIR', 'C1CC')
        assert row['crossReferences'] == [{'source': 'UNII', 'ids': ['U_BIR0000B']}]

    def test_an_inn_that_is_a_chembl_name_is_not_created(self) -> None:
        rows = [*CHEMBL, {'id': 'CHEMBL9', 'name': 'Iparomlimab', 'inchiKey': 'KEY-OTHER'}]
        assert 'U_IPA0000A' not in created(rows)

    def test_a_substance_chembl_has_only_as_a_salt_is_not_created(self) -> None:
        rows = [*CHEMBL, {'id': 'CHEMBL9', 'name': 'BIRELENTINIB SODIUM', 'inchiKey': 'KEY-SALT'}]
        assert 'U_BIR0000B' not in created(rows)


@pytest.mark.parametrize(
    ('substance_type', 'inn', 'expected'),
    [
        ('chemical', 'birelentinib', 'Small molecule'),
        ('protein', 'iparomlimab', 'Antibody'),
        ('protein', 'pumitamig', 'Antibody'),
        ('protein', 'aletekitug', 'Antibody'),
        ('protein', 'tecotabart vedotin', 'Antibody drug conjugate'),
        ('protein', 'efdelikofusp alfa', 'Protein'),
        ('nucleicAcid', 'zilebesiran', 'Oligonucleotide'),
        ('structurallyDiverse', 'relmacabtagene autoleucel', 'Cell'),
        ('structurallyDiverse', 'onrogadgene parvec', 'Gene'),
        ('structurallyDiverse', 'teserpaturev', 'Unknown'),
        ('mixture', 'something', 'Unknown'),
    ],
)
def test_drug_type(substance_type: str, inn: str, expected: str) -> None:
    frame = pl.DataFrame({'t': [substance_type], 'inn': [inn]})
    assert frame.select(drug_type(pl.col('t'), pl.col('inn')).alias('out'))['out'].item() == expected


def test_the_unii_of_a_chembl_molecule_resolves_to_it() -> None:
    frame = pl.DataFrame(
        {
            'id': ['CHEMBL1', 'U_NEW0000A'],
            'obsoleteIds': [['CHEMBL2'], []],
            'crossReferences': [
                [{'source': 'UNII', 'ids': ['U_OLD0000B']}],
                [{'source': 'UNII', 'ids': ['U_NEW0000A']}],
            ],
        },
    )
    # a record whose id is its own UNII is not an alias of itself
    assert sorted(obsolete_id_map(frame).rows()) == [('CHEMBL2', 'CHEMBL1'), ('U_OLD0000B', 'CHEMBL1')]
