"""Tests for the FDA UNII annotation of ChEMBL molecules."""

import zipfile
from pathlib import Path

import polars as pl
import pytest

from pts.schemas.drug_molecule import cross_reference_schema, label_source_schema
from pts.transformers.utils.unii import (
    NAMES_MEMBER,
    RECORDS_MEMBER,
    annotate_molecules,
    drop_foreign_inn_synonyms,
    inn_substances,
    name_links,
    read_unii,
    unii_annotations,
)

RECORD_COLUMNS = ['UNII', 'DISPLAY_NAME', 'NCIT', 'INN_ID', 'INCHIKEY', 'SUBSTANCE_TYPE']


def records() -> pl.DataFrame:
    return pl.DataFrame(
        [
            ('U_DARA', 'DARAXONRASIB', 'C188048', '12345', 'KEY-DARA', 'chemical'),
            ('U_ADA', 'ADALIMUMAB', 'C65216', '8017', None, 'protein'),
            ('U_TWIN1', 'TWINOL', None, '1', 'KEY-TWIN', 'chemical'),
            ('U_TWIN2', 'TWINAMIDE', None, '2', 'KEY-TWIN', 'chemical'),
            ('U_NOINN', 'SOMETHING', None, None, 'KEY-NOINN', 'chemical'),
        ],
        schema=RECORD_COLUMNS,
        orient='row',
    )


def names() -> pl.DataFrame:
    return pl.DataFrame(
        [
            ('daraxonrasib [INN]', 'cn', 'U_DARA'),
            ('DARAXONRASIB [USAN]', 'cn', 'U_DARA'),
            ('Daraxonrasib', 'of', 'U_DARA'),
            ('RMC-6236', 'cd', 'U_DARA'),
            ('RMC 6236 [WHO-DD]', 'cn', 'U_DARA'),
            ('RM1', 'cd', 'U_DARA'),
            ('(1S,2S)-N-[...]-carboxamide', 'sys', 'U_DARA'),
            ('RASBRAND', 'bn', 'U_DARA'),
            ('adalimumab [INN] [JAN]', 'cn', 'U_ADA'),
            ('ADALIMUMAB', 'of', 'U_ADA'),
            ('HUMIRA', 'bn', 'U_ADA'),
            ('LU-200134', 'cd', 'U_ADA'),
            ('D2E7', 'cd', 'U_ADA'),
            ('twinol [INN]', 'cn', 'U_TWIN1'),
            ('twinamide [INN]', 'cn', 'U_TWIN2'),
            ('something [INN]', 'cn', 'U_NOINN'),
        ],
        schema=['NAME', 'TYPE', 'UNII'],
        orient='row',
    )


def _labels(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{'label': label, 'source': source} for label, source in pairs]


def molecules(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            'id': pl.String,
            'inchiKey': pl.String,
            'name': pl.String,
            'parentId': pl.String,
            'synonyms': label_source_schema,
            'tradeNames': label_source_schema,
            'crossReferences': cross_reference_schema,
        },
    )


def by_id(df: pl.DataFrame) -> dict[str, dict]:
    return {r['id']: r for r in df.to_dicts()}


class TestReadUnii:
    def test_reads_the_list_member_as_strings(self, tmp_path: Path) -> None:
        path = tmp_path / 'UNII_Data.zip'
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('UNII_Records_4Aug2026.txt', 'UNII\tINN_ID\tNOTE\nU1\t0012\t"quoted\n')
            archive.writestr('READ ME UNII Lists.txt', 'ignored')
        out = read_unii(str(path), RECORDS_MEMBER)
        assert out.rows() == [('U1', '0012', '"quoted')]
        assert out.schema == pl.Schema({'UNII': pl.String, 'INN_ID': pl.String, 'NOTE': pl.String})

    def test_a_zip_without_the_list_fails(self, tmp_path: Path) -> None:
        path = tmp_path / 'UNIIs.zip'
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('READ ME UNII Lists.txt', 'ignored')
        with pytest.raises(ValueError, match='expected one UNII_Names_'):
            read_unii(str(path), NAMES_MEMBER)


class TestInnSubstances:
    def test_inn_tagged_names_of_substances_with_an_inn_number(self) -> None:
        out = inn_substances(records(), names())
        assert set(out.rows()) == {
            ('U_DARA', 'daraxonrasib', 'KEY-DARA'),
            ('U_ADA', 'adalimumab', None),
            ('U_TWIN1', 'twinol', 'KEY-TWIN'),
            ('U_TWIN2', 'twinamide', 'KEY-TWIN'),
        }

    def test_an_untagged_inn_is_the_official_name(self) -> None:
        records = pl.DataFrame(
            [
                ('U_REMD', 'REMDESIVIR', None, '1', 'KEY-REMD', 'chemical'),
                ('U_CODE', '47D11', None, '2', None, 'protein'),
                ('U_DARA', 'DARAXONRASIB', None, '3', 'KEY-DARA', 'chemical'),
            ],
            schema=RECORD_COLUMNS,
            orient='row',
        )
        names = pl.DataFrame(
            [
                ('REMDESIVIR', 'of', 'U_REMD'),
                ('REMDESIVIR [USAN]', 'cn', 'U_REMD'),
                ('GS-5734', 'cd', 'U_REMD'),
                # a code alone is no INN
                ('47D11', 'cd', 'U_CODE'),
                # a tagged INN wins over the official name
                ('daraxonrasib [INN]', 'cn', 'U_DARA'),
                ('Daraxonrasib Other', 'of', 'U_DARA'),
            ],
            schema=['NAME', 'TYPE', 'UNII'],
            orient='row',
        )
        assert set(inn_substances(records, names).rows()) == {
            ('U_REMD', 'remdesivir', 'KEY-REMD'),
            ('U_DARA', 'daraxonrasib', 'KEY-DARA'),
        }


class TestUniiAnnotations:
    def test_one_row_per_inn_substance(self) -> None:
        out = unii_annotations(records(), names())
        assert dict(out.select('unii', 'inchiKey').iter_rows()) == {
            'U_ADA': None,
            'U_DARA': 'KEY-DARA',
            'U_TWIN1': 'KEY-TWIN',
            'U_TWIN2': 'KEY-TWIN',
        }

    def test_inn_first_then_official_names_and_codes_without_case_duplicates(self) -> None:
        (row,) = unii_annotations(records(), names()).filter(pl.col('unii') == 'U_DARA').to_dicts()
        assert row['inn'] == 'daraxonrasib'
        # `Daraxonrasib` (of) repeats the INN; `RM1` is too short; sys and cn names are left out
        assert row['synonyms'] == ['daraxonrasib', 'RMC-6236']
        assert row['tradeNames'] == ['RASBRAND']
        assert (row['unii'], row['ncit']) == ('U_DARA', 'C188048')


class TestAnnotateMolecules:
    @staticmethod
    def _annotate(rows: list[dict]) -> dict[str, dict]:
        return by_id(annotate_molecules(molecules(rows), unii_annotations(records(), names())))

    def test_an_unnamed_molecule_takes_the_inn_uppercased(self) -> None:
        out = self._annotate([{'id': 'CHEMBL1', 'inchiKey': 'KEY-DARA'}])
        assert out['CHEMBL1']['name'] == 'DARAXONRASIB'
        assert out['CHEMBL1']['synonyms'] == _labels(('RMC-6236', 'UNII'), ('daraxonrasib', 'UNII'))
        assert out['CHEMBL1']['tradeNames'] == _labels(('RASBRAND', 'UNII'))
        assert out['CHEMBL1']['crossReferences'] == [
            {'source': 'UNII', 'ids': ['U_DARA']},
            {'source': 'NCIt', 'ids': ['C188048']},
        ]

    def test_a_chembl_name_and_labels_stay_and_are_not_repeated(self) -> None:
        out = self._annotate([
            {
                'id': 'CHEMBL1',
                'inchiKey': 'KEY-DARA',
                'name': 'RMC-6236',
                'synonyms': _labels(('DARAXONRASIB', 'ChEMBL'), ('Daraxonrasib', 'ChEMBL')),
                'crossReferences': [{'source': 'drugbank', 'ids': ['DB1']}],
            }
        ])
        assert out['CHEMBL1']['name'] == 'RMC-6236'
        # both ChEMBL spellings stay; the UNII INN repeats one of them and is not added
        assert out['CHEMBL1']['synonyms'] == _labels(
            ('DARAXONRASIB', 'ChEMBL'), ('Daraxonrasib', 'ChEMBL'), ('RMC-6236', 'UNII')
        )
        assert [x['source'] for x in out['CHEMBL1']['crossReferences']] == ['drugbank', 'UNII', 'NCIt']

    def test_a_label_in_the_molecules_other_list_is_still_added(self) -> None:
        out = self._annotate([
            {
                'id': 'CHEMBL1',
                'inchiKey': 'KEY-DARA',
                'tradeNames': _labels(('RMC-6236', 'ChEMBL')),
                'synonyms': _labels(('Rasbrand®', 'ChEMBL')),
            }
        ])
        # each list is compared with itself alone: a ChEMBL synonym can be a UNII brand
        assert out['CHEMBL1']['synonyms'] == _labels(
            ('RMC-6236', 'UNII'), ('Rasbrand®', 'ChEMBL'), ('daraxonrasib', 'UNII')
        )
        assert out['CHEMBL1']['tradeNames'] == _labels(('RASBRAND', 'UNII'), ('RMC-6236', 'ChEMBL'))

    def test_a_label_another_family_carries_is_not_added(self) -> None:
        # CHEMBL9 is the named record of the INN; CHEMBL1 an unnamed record UNII matches by structure
        out = self._annotate([
            {'id': 'CHEMBL9', 'inchiKey': 'KEY-STEREO', 'name': 'DARAXONRASIB'},
            {'id': 'CHEMBL1', 'inchiKey': 'KEY-DARA'},
        ])
        assert out['CHEMBL1']['name'] is None
        assert out['CHEMBL1']['synonyms'] == _labels(('RMC-6236', 'UNII'))
        assert [x['source'] for x in out['CHEMBL1']['crossReferences']] == ['UNII', 'NCIt']
        assert out['CHEMBL9']['synonyms'] is None  # unmatched: unchanged

    def test_a_label_in_the_molecules_own_family_is_still_added(self) -> None:
        out = self._annotate([
            {'id': 'CHEMBL9', 'name': 'DARAXONRASIB'},
            {'id': 'CHEMBL1', 'inchiKey': 'KEY-DARA', 'parentId': 'CHEMBL9'},
        ])
        assert out['CHEMBL1']['name'] == 'DARAXONRASIB'

    def test_a_label_unii_gives_two_families_is_not_added(self) -> None:
        # two ChEMBL records share the structure, in different families
        out = self._annotate([{'id': 'CHEMBL1', 'inchiKey': 'KEY-DARA'}, {'id': 'CHEMBL2', 'inchiKey': 'KEY-DARA'}])
        assert out['CHEMBL1']['name'] is None and out['CHEMBL2']['name'] is None
        assert out['CHEMBL1']['synonyms'] == [] and out['CHEMBL1']['tradeNames'] == []

    def test_a_molecule_without_a_match_is_unchanged(self) -> None:
        out = self._annotate([
            {'id': 'CHEMBL2', 'inchiKey': 'KEY-OTHER', 'synonyms': _labels(('x', 'ChEMBL'))},
            {'id': 'CHEMBL3', 'inchiKey': None},
        ])
        assert out['CHEMBL2']['name'] is None
        assert out['CHEMBL2']['synonyms'] == _labels(('x', 'ChEMBL'))
        assert out['CHEMBL2']['crossReferences'] is None
        assert out['CHEMBL3']['crossReferences'] is None


class TestDropForeignInnSynonyms:
    @staticmethod
    def _drop(rows: list[dict]) -> dict[str, dict]:
        return by_id(drop_foreign_inn_synonyms(molecules(rows), inn_substances(records(), names())))

    def test_another_familys_inn_goes_and_other_synonyms_stay(self) -> None:
        out = self._drop([
            {'id': 'CHEMBL_ADA', 'name': 'ADALIMUMAB'},
            {
                'id': 'CHEMBL_GOLI',
                'name': 'GOLIMUMAB',
                'synonyms': _labels(('adalimumab', 'AACT'), ('cnto-148', 'AACT'), ('Golimumab', 'ChEMBL')),
            },
        ])
        assert out['CHEMBL_GOLI']['synonyms'] == _labels(('Golimumab', 'ChEMBL'), ('cnto-148', 'AACT'))

    def test_an_inn_owned_by_structure_goes(self) -> None:
        # the owner has no name at all: its structure is the INN substance's
        out = self._drop([
            {'id': 'CHEMBL_D', 'inchiKey': 'KEY-DARA'},
            {'id': 'CHEMBL_X', 'name': 'OTHER', 'synonyms': _labels(('daraxonrasib', 'AACT'))},
        ])
        assert out['CHEMBL_X']['synonyms'] == []

    def test_the_parents_inn_on_a_salt_stays(self) -> None:
        out = self._drop([
            {'id': 'CHEMBL_P', 'inchiKey': 'KEY-DARA', 'name': 'DARAXONRASIB'},
            {'id': 'CHEMBL_S', 'parentId': 'CHEMBL_P', 'synonyms': _labels(('daraxonrasib', 'AACT'))},
        ])
        assert out['CHEMBL_S']['synonyms'] == _labels(('daraxonrasib', 'AACT'))

    def test_an_inn_no_family_carries_stays(self) -> None:
        out = self._drop([{'id': 'CHEMBL_C', 'name': 'ABT-1', 'synonyms': _labels(('adalimumab', 'AACT'))}])
        assert out['CHEMBL_C']['synonyms'] == _labels(('adalimumab', 'AACT'))

    def test_a_curated_label_equal_to_another_familys_inn_stays(self) -> None:
        out = self._drop([
            {'id': 'CHEMBL_ADA', 'name': 'ADALIMUMAB'},
            {'id': 'CHEMBL_B', 'name': 'B', 'synonyms': _labels(('adalimumab', 'ChEMBL'))},
        ])
        assert out['CHEMBL_B']['synonyms'] == _labels(('adalimumab', 'ChEMBL'))


class TestNameLinks:
    @staticmethod
    def _links(rows: list[dict]) -> dict[str, str]:
        mols = molecules(rows)
        return dict(name_links(mols, records(), names(), unii_annotations(records(), names())).iter_rows())

    def test_a_chembl_name_links_a_substance_without_a_structure(self) -> None:
        assert self._links([{'id': 'CHEMBL1', 'name': 'ADALIMUMAB'}]) == {'CHEMBL1': 'U_ADA'}

    def test_the_parent_links_when_it_carries_the_name(self) -> None:
        # codes match without case, hyphen or space differences
        out = self._links([
            {'id': 'CHEMBL1', 'name': 'ADALIMUMAB'},
            {'id': 'CHEMBL2', 'parentId': 'CHEMBL1', 'synonyms': _labels(('lu 200134', 'ChEMBL'))},
        ])
        assert out == {'CHEMBL1': 'U_ADA'}

    def test_the_one_child_carrying_the_name_links_not_its_parent(self) -> None:
        # e.g. the Lu-177 form of a peptide, under its unlabelled parent
        out = self._links([
            {'id': 'CHEMBL1', 'name': 'X'},
            {'id': 'CHEMBL2', 'parentId': 'CHEMBL1', 'synonyms': _labels(('lu 200134', 'ChEMBL'))},
        ])
        assert out == {'CHEMBL2': 'U_ADA'}

    def test_two_children_carrying_the_name_link_neither(self) -> None:
        out = self._links([
            {'id': 'CHEMBL1', 'name': 'X'},
            {'id': 'CHEMBL2', 'parentId': 'CHEMBL1', 'name': 'ADALIMUMAB'},
            {'id': 'CHEMBL3', 'parentId': 'CHEMBL1', 'name': 'LU-200134'},
        ])
        assert out == {}

    def test_unii_and_trial_synonyms_and_short_codes_are_not_evidence(self) -> None:
        out = self._links([
            {'id': 'CHEMBL1', 'synonyms': _labels(('ADALIMUMAB', 'UNII'))},
            {'id': 'CHEMBL2', 'synonyms': _labels(('ADALIMUMAB', 'AACT'))},
            {'id': 'CHEMBL3', 'name': 'D2E7'},
        ])
        assert out == {}

    def test_evidence_in_two_families_links_neither(self) -> None:
        assert self._links([{'id': 'CHEMBL1', 'name': 'ADALIMUMAB'}, {'id': 'CHEMBL2', 'name': 'LU-200134'}]) == {}

    def test_a_substance_matched_by_structure_is_not_linked_by_name(self) -> None:
        assert self._links([{'id': 'CHEMBL1', 'inchiKey': 'KEY-DARA'}, {'id': 'CHEMBL2', 'name': 'RMC-6236'}]) == {}

    def test_a_family_matched_by_structure_is_not_linked_by_name(self) -> None:
        out = self._links([
            {'id': 'CHEMBL1', 'inchiKey': 'KEY-DARA'},
            {'id': 'CHEMBL2', 'parentId': 'CHEMBL1', 'name': 'ADALIMUMAB'},
        ])
        assert out == {}

    def test_a_molecule_named_as_another_substance_is_not_linked(self) -> None:
        # `twinol` is U_TWIN1's INN, a name type that is not evidence but still conflicts
        out = self._links([{'id': 'CHEMBL1', 'name': 'TWINOL', 'synonyms': _labels(('ADALIMUMAB', 'ChEMBL'))}])
        assert out == {}

    def test_a_parent_with_another_substances_structure_is_not_linked(self) -> None:
        assert self._links([{'id': 'CHEMBL1', 'name': 'ADALIMUMAB', 'inchiKey': 'KEY-NOINN'}]) == {}

    def test_a_linked_molecule_is_annotated(self) -> None:
        mols = molecules([{'id': 'CHEMBL1', 'synonyms': _labels(('Adalimumab', 'ChEMBL'))}])
        annotations = unii_annotations(records(), names())
        links = name_links(mols, records(), names(), annotations)
        (row,) = annotate_molecules(mols, annotations, links).to_dicts()
        assert row['name'] == 'ADALIMUMAB'
        # D2E7 is long enough for a synonym, too short for evidence
        assert row['synonyms'] == _labels(('Adalimumab', 'ChEMBL'), ('D2E7', 'UNII'), ('LU-200134', 'UNII'))
        assert row['tradeNames'] == _labels(('HUMIRA', 'UNII'))
        assert row['crossReferences'] == [
            {'source': 'UNII', 'ids': ['U_ADA']},
            {'source': 'NCIt', 'ids': ['C65216']},
        ]
