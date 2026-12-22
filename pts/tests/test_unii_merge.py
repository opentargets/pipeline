"""Tests for merging duplicate ChEMBL molecules that are one FDA UNII substance."""

import polars as pl

from pts.schemas.drug_molecule import cross_reference_schema, label_source_schema
from pts.transformers.utils.unii_merge import apply_merges, merge_plan

RECORD_COLUMNS = ['UNII', 'DISPLAY_NAME', 'NCIT', 'INN_ID', 'INCHIKEY', 'SUBSTANCE_TYPE']


def records() -> pl.DataFrame:
    return pl.DataFrame(
        [
            ('U_ERA', 'ERAGIDOMIDE', None, '1', 'KEY-ERA', 'chemical'),
            ('U_PAT', 'PATRITUMAB', None, '2', None, 'protein'),
            ('U_OTHER', 'OTHERINE', None, '3', 'KEY-OTHER', 'chemical'),
            ('U_BRAL', 'BRALLOBARBITAL', None, None, 'KEY-BRAL', 'chemical'),
            ('U_EPO', 'EPOETIN', None, None, None, 'protein'),
            ('U_SITO', 'SITOSTEROLS', None, None, None, 'mixture'),
            ('U_BSITO', 'BETA-SITOSTEROL', None, None, 'KEY-BSITO', 'chemical'),
            ('U_META', 'METAPROTERENOL', None, '4', 'KEY-META', 'chemical'),
        ],
        schema=RECORD_COLUMNS,
        orient='row',
    )


def names() -> pl.DataFrame:
    return pl.DataFrame(
        [
            ('eragidomide [INN]', 'cn', 'U_ERA'),
            ('ERAGIDOMIDE', 'of', 'U_ERA'),
            ('CC-90009', 'cd', 'U_ERA'),
            ('patritumab [INN]', 'cn', 'U_PAT'),
            ('PATRITUMAB', 'of', 'U_PAT'),
            ('AMG-888', 'cd', 'U_PAT'),
            ('U3-1287', 'cd', 'U_PAT'),
            ('OTHERINE', 'of', 'U_OTHER'),
            ('BRALLOBARBITAL', 'of', 'U_BRAL'),
            ('T2G1S', 'cd', 'U_BRAL'),
            ('EPOETIN', 'of', 'U_EPO'),
            ('epoetin alfa [INN]', 'cn', 'U_EPO'),
            ('epoetin beta [INN]', 'cn', 'U_EPO'),
            ('EPOETIN ALFA', 'cd', 'U_EPO'),
            ('EPOETIN BETA', 'cd', 'U_EPO'),
            ('SITOSTEROLS', 'of', 'U_SITO'),
            ('BETA-SITOSTEROL', 'cd', 'U_SITO'),
            ('BETA-SITOSTEROL [JAN]', 'cn', 'U_BSITO'),
            ('metaproterenol [INN]', 'cn', 'U_META'),
            ('METAPROTERENOL', 'of', 'U_META'),
            ('METAPROTERENOL POLISTIREX', 'cd', 'U_META'),
        ],
        schema=['NAME', 'TYPE', 'UNII'],
        orient='row',
    )


def _labels(*labels: str, source: str = 'ChEMBL') -> list[dict[str, str]]:
    return [{'label': label, 'source': source} for label in labels]


def molecules(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            'id': pl.String,
            'name': pl.String,
            'parentId': pl.String,
            'inchiKey': pl.String,
            'drugType': pl.String,
            'synonyms': label_source_schema,
            'tradeNames': label_source_schema,
            'crossReferences': cross_reference_schema,
            'childChemblIds': pl.List(pl.String),
        },
    )


def plan(rows: list[dict]) -> tuple[dict[str, str], dict[str, str]]:
    merges, links = merge_plan(molecules(rows), records(), names())
    return dict(merges.select('id', 'survivor').iter_rows()), dict(links.iter_rows())


ERA_CODE = {'id': 'CHEMBL10', 'name': 'CC-90009', 'inchiKey': 'KEY-ERA', 'drugType': 'Small molecule'}
ERA_INN = {'id': 'CHEMBL20', 'name': 'ERAGIDOMIDE', 'drugType': 'Small molecule'}


class TestMergePlan:
    def test_a_code_record_and_an_inn_record_merge_into_the_one_with_a_structure(self) -> None:
        merges, links = plan([ERA_CODE, ERA_INN])
        assert merges == {'CHEMBL10': 'CHEMBL10', 'CHEMBL20': 'CHEMBL10'}
        assert links == {}

    def test_without_structures_the_inn_record_survives_then_the_lowest_id(self) -> None:
        protein = {'drugType': 'Antibody'}
        merges, _ = plan([
            {'id': 'CHEMBL5', 'name': 'AMG-888', **protein},
            {'id': 'CHEMBL9', 'name': 'PATRITUMAB', **protein},
            {'id': 'CHEMBL3', 'name': 'U3-1287', **protein},
        ])
        assert set(merges.values()) == {'CHEMBL9'}

    def test_the_inn_is_returned_uppercased(self) -> None:
        merges, _ = merge_plan(molecules([ERA_CODE, ERA_INN]), records(), names())
        assert set(merges['inn']) == {'ERAGIDOMIDE'}

    def test_a_chembl_synonym_is_evidence_but_unii_and_trial_synonyms_are_not(self) -> None:
        unnamed = {'id': 'CHEMBL20', 'drugType': 'Small molecule'}
        merges, _ = plan([ERA_CODE, {**unnamed, 'synonyms': _labels('Eragidomide')}])
        assert merges == {'CHEMBL10': 'CHEMBL10', 'CHEMBL20': 'CHEMBL10'}
        for source in ('UNII', 'AACT'):
            merges, _ = plan([ERA_CODE, {**unnamed, 'synonyms': _labels('Eragidomide', source=source)}])
            assert merges == {}

    def test_children_join_through_their_family(self) -> None:
        merges, _ = plan([
            ERA_CODE,
            {'id': 'CHEMBL20', 'drugType': 'Small molecule'},
            {**ERA_INN, 'id': 'CHEMBL21', 'parentId': 'CHEMBL20'},
        ])
        assert merges == {'CHEMBL10': 'CHEMBL10', 'CHEMBL20': 'CHEMBL10'}

    def test_two_structures_do_not_merge(self) -> None:
        assert plan([ERA_CODE, {**ERA_INN, 'inchiKey': 'KEY-ELSE'}]) == ({}, {})

    def test_a_member_with_another_substances_structure_stays_out(self) -> None:
        assert plan([ERA_CODE, {**ERA_INN, 'inchiKey': 'KEY-OTHER'}]) == ({}, {})

    def test_a_member_named_as_another_substance_stays_out(self) -> None:
        # BETA-SITOSTEROL is a code of the sitosterols mixture and a common name of the pure compound
        rows = [
            {'id': 'CHEMBL1', 'name': 'SITOSTEROLS', 'drugType': 'Small molecule'},
            {'id': 'CHEMBL2', 'name': 'BETA-SITOSTEROL', 'drugType': 'Small molecule'},
        ]
        assert plan(rows) == ({}, {})

    def test_a_radiolabelled_member_stays_out(self) -> None:
        rows = [ERA_CODE, {**ERA_INN, 'name': 'LUTETIUM LU 177 ERAGIDOMIDE', 'synonyms': _labels('Eragidomide')}]
        assert plan(rows) == ({}, {})

    def test_a_group_named_by_two_inns_does_not_merge(self) -> None:
        rows = [
            {'id': 'CHEMBL1', 'name': 'EPOETIN ALFA', 'drugType': 'Protein'},
            {'id': 'CHEMBL2', 'name': 'EPOETIN BETA', 'drugType': 'Protein'},
        ]
        assert plan(rows) == ({}, {})

    def test_an_antibody_does_not_join_a_chemical_substance(self) -> None:
        rows = [
            {'id': 'CHEMBL1', 'name': 'BRALLOBARBITAL', 'inchiKey': 'KEY-BRAL', 'drugType': 'Small molecule'},
            {'id': 'CHEMBL2', 'name': 'BICIROMAB', 'drugType': 'Antibody', 'synonyms': _labels('T2G1S')},
        ]
        assert plan(rows) == ({}, {})

    def test_a_salt_form_is_linked_not_merged(self) -> None:
        rows = [
            {'id': 'CHEMBL1', 'name': 'METAPROTERENOL', 'inchiKey': 'KEY-META', 'drugType': 'Small molecule'},
            {'id': 'CHEMBL2', 'name': 'METAPROTERENOL POLISTIREX', 'drugType': 'Small molecule'},
        ]
        assert plan(rows) == ({}, {'CHEMBL2': 'CHEMBL1'})

    def test_a_family_in_two_groups_merges_in_neither(self) -> None:
        rows = [
            ERA_CODE,
            ERA_INN,
            {'id': 'CHEMBL21', 'name': 'AMG-888', 'parentId': 'CHEMBL20', 'drugType': 'Small molecule'},
            {'id': 'CHEMBL30', 'name': 'PATRITUMAB', 'drugType': 'Antibody'},
        ]
        assert plan(rows) == ({}, {})
        assert plan(rows[:2]) != ({}, {})


def merged(rows: list[dict], merges: list[tuple], links: tuple[tuple, ...] = ()) -> dict[str, dict]:
    merge_df = pl.DataFrame(merges, schema=dict.fromkeys(['id', 'survivor', 'unii', 'inn'], pl.String), orient='row')
    link_df = pl.DataFrame(list(links), schema=dict.fromkeys(['id', 'parentId'], pl.String), orient='row')
    return {r['id']: r for r in apply_merges(molecules(rows), merge_df, link_df).to_dicts()}


class TestApplyMerges:
    ROWS = [
        {
            'id': 'CHEMBL10',
            'name': 'CC-90009',
            'inchiKey': 'KEY-ERA',
            'drugType': 'Small molecule',
            'synonyms': _labels('CC 90009'),
            'tradeNames': [],
            'crossReferences': [{'source': 'drugbank', 'ids': ['DB2']}],
            'childChemblIds': ['CHEMBL11'],
        },
        {'id': 'CHEMBL11', 'name': 'CC-90009 HCL', 'parentId': 'CHEMBL10', 'drugType': 'Small molecule'},
        {
            'id': 'CHEMBL20',
            'name': 'ERAGIDOMIDE',
            'drugType': 'Small molecule',
            'synonyms': _labels('BMS-986397'),
            'tradeNames': _labels('ERABRAND'),
            'crossReferences': [{'source': 'drugbank', 'ids': ['DB1']}],
            'childChemblIds': ['CHEMBL21'],
        },
        {'id': 'CHEMBL21', 'name': 'ERAGIDOMIDE MESYLATE', 'parentId': 'CHEMBL20', 'drugType': 'Small molecule'},
        {'id': 'CHEMBL99', 'name': 'UNRELATED', 'drugType': 'Small molecule'},
    ]
    MERGES = [('CHEMBL10', 'CHEMBL10', 'U_ERA', 'ERAGIDOMIDE'), ('CHEMBL20', 'CHEMBL10', 'U_ERA', 'ERAGIDOMIDE')]

    def test_the_retired_parent_goes_and_its_id_is_kept_on_the_survivor(self) -> None:
        out = merged(self.ROWS, self.MERGES)
        assert set(out) == {'CHEMBL10', 'CHEMBL11', 'CHEMBL21', 'CHEMBL99'}
        assert out['CHEMBL10']['obsoleteIds'] == ['CHEMBL20']
        assert out['CHEMBL99']['obsoleteIds'] == []

    def test_the_survivor_takes_the_inn_and_keeps_the_other_names_as_synonyms(self) -> None:
        survivor = merged(self.ROWS, self.MERGES)['CHEMBL10']
        assert survivor['name'] == 'ERAGIDOMIDE'
        assert survivor['inchiKey'] == 'KEY-ERA'
        assert survivor['synonyms'] == _labels('BMS-986397', 'CC 90009', 'CC-90009')
        assert survivor['tradeNames'] == _labels('ERABRAND')
        assert survivor['crossReferences'] == [{'source': 'drugbank', 'ids': ['DB1', 'DB2']}]

    def test_without_an_inn_the_survivor_keeps_its_name(self) -> None:
        merges = [(m[0], m[1], m[2], None) for m in self.MERGES]
        survivor = merged(self.ROWS, merges)['CHEMBL10']
        assert survivor['name'] == 'CC-90009'
        assert survivor['synonyms'] == _labels('BMS-986397', 'CC 90009', 'ERAGIDOMIDE')

    def test_the_retired_parents_children_move_to_the_survivor(self) -> None:
        out = merged(self.ROWS, self.MERGES)
        assert out['CHEMBL21']['parentId'] == 'CHEMBL10'
        assert out['CHEMBL10']['childChemblIds'] == ['CHEMBL11', 'CHEMBL21']
        assert out['CHEMBL99']['childChemblIds'] is None

    def test_a_form_and_its_children_move_to_its_parent(self) -> None:
        rows = [
            {'id': 'CHEMBL1', 'name': 'METAPROTERENOL', 'drugType': 'Small molecule'},
            {
                'id': 'CHEMBL2',
                'name': 'METAPROTERENOL POLISTIREX',
                'drugType': 'Small molecule',
                'childChemblIds': ['CHEMBL3'],
            },
            {'id': 'CHEMBL3', 'name': 'X', 'parentId': 'CHEMBL2', 'drugType': 'Small molecule'},
        ]
        out = merged(rows, [], [('CHEMBL2', 'CHEMBL1')])
        assert (out['CHEMBL2']['parentId'], out['CHEMBL3']['parentId']) == ('CHEMBL1', 'CHEMBL1')
        assert out['CHEMBL1']['childChemblIds'] == ['CHEMBL2', 'CHEMBL3']
        assert out['CHEMBL2']['childChemblIds'] is None

    def test_a_form_whose_parent_is_retired_moves_to_the_survivor(self) -> None:
        rows = [*self.ROWS, {'id': 'CHEMBL30', 'name': 'ERAGIDOMIDE SODIUM', 'drugType': 'Small molecule'}]
        out = merged(rows, self.MERGES, [('CHEMBL30', 'CHEMBL20')])
        assert out['CHEMBL30']['parentId'] == 'CHEMBL10'
        assert out['CHEMBL10']['childChemblIds'] == ['CHEMBL11', 'CHEMBL21', 'CHEMBL30']

    def test_nothing_to_merge_leaves_the_molecules_as_they_are(self) -> None:
        out = merged(self.ROWS, [])
        assert {k: {c: v for c, v in r.items() if c != 'obsoleteIds'} for k, r in out.items()} == {
            r['id']: molecules([r]).to_dicts()[0] for r in self.ROWS
        }
