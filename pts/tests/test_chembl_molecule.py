"""Tests for chembl_molecule, which joins raw ChEMBL tables straight into polars."""

import random
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from pts.schemas.drug_molecule import chembl_molecule_schema, structural_alert_schema
from pts.transformers import chembl_molecule as chembl_molecule_module
from pts.transformers.chembl_molecule import _molecule_preprocess, chembl_molecule, pains_alerts, process_molecules
from pts.transformers.clinical_mira.record_store import publish_snapshot
from pts.transformers.clinical_mira.schemas import ClinicalReportExtractionSchema
from pts.transformers.clinical_mira.staged_outputs import EXTRACTION, EXTRACTION_V2, schema_digest
from tests.clinical_mira.extraction_v2_fixtures import v2_frame, v2_link

# A short but structurally valid MDL molblock (single carbon atom), with no
# terminator newline of its own -- the raw variants below add zero, one, or two
# trailing newlines on top of this.
_BARE_MOLBLOCK = (
    '\n     RDKit          2D\n\n'
    '  1  0  0  0  0  0  0  0  0  0999 V2000\n'
    '    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n'
    'M  END'
)

# PTS always emits exactly one trailing newline after `M  END`, which is how the
# published molblocks are terminated, regardless of how the raw value ended.
SAMPLE_MOLBLOCK = _BARE_MOLBLOCK + '\n'

# ChEMBL ships some `molfile` values as a full SD-file record: the molblock plus
# appended SDF property tags, separated by a single newline. PTS truncates this
# back to the bare molblock.
SAMPLE_MOLFILE_WITH_SDF_TAGS = _BARE_MOLBLOCK + '\n> <chembl_id>\nCHEMBL1\n\n> <chembl_pref_name>\nDRUG A\n\n$$$$\n'

# The raw column is otherwise inconsistent about a trailing newline after the
# terminator: most real values have none, a minority have one, and some are
# malformed with more than one. All must truncate to the same SAMPLE_MOLBLOCK.
MOLBLOCK_ZERO_TRAILING_NEWLINES = _BARE_MOLBLOCK
MOLBLOCK_ONE_TRAILING_NEWLINE = _BARE_MOLBLOCK + '\n'
MOLBLOCK_TWO_TRAILING_NEWLINES = _BARE_MOLBLOCK + '\n\n'

# A molfile-shaped string with no `M  END` terminator. PTS has nothing to truncate
# here, so it must pass through unchanged.
MOLFILE_NO_TERMINATOR = 'malformed molfile content\nwith no terminator line\n'

# Raw drugbank lookup with ChEMBL's source column names -- these aren't valid bare
# DDL-string identifiers, so the schema is declared explicitly.
RAW_DRUGBANK_SCHEMA = {"From src:'1'": pl.Utf8, "To src:'2'": pl.Utf8}


def tables() -> dict[str, pl.DataFrame]:
    """Raw ChEMBL molecule tables covering the structural edge cases under test."""
    molecule_dictionary = pl.DataFrame(
        [
            (1, 'CHEMBL1', 'Drug A', 'Small molecule'),
            (2, 'CHEMBL2', 'Drug B', 'Antibody'),
            (3, 'CHEMBL3', '  lone drug ', 'Small molecule'),
            (4, 'CHEMBL4', 'Drug D', 'Small molecule'),
            (5, 'CHEMBL5', 'Drug E', 'Small molecule'),
            (6, 'CHEMBL6', 'Drug F', 'Small molecule'),
            (7, 'CHEMBL7', 'Drug G', 'Small molecule'),
        ],
        schema=['molregno', 'chembl_id', 'pref_name', 'molecule_type'],
        orient='row',
    )
    compound_structures = pl.DataFrame(
        [
            (1, 'C', 'INCHI1', SAMPLE_MOLFILE_WITH_SDF_TAGS),
            # molregno 2 (CHEMBL2, an antibody) has no structure row at all.
            (3, 'CC', 'INCHI3', None),
            (4, None, None, MOLFILE_NO_TERMINATOR),
            (5, None, None, MOLBLOCK_ZERO_TRAILING_NEWLINES),
            (6, None, None, MOLBLOCK_ONE_TRAILING_NEWLINE),
            (7, None, None, MOLBLOCK_TWO_TRAILING_NEWLINES),
        ],
        schema=['molregno', 'canonical_smiles', 'standard_inchi_key', 'molfile'],
        orient='row',
    )
    # Every molecule is its own parent: _molecule_preprocess must null that out
    # rather than treat it as a real parent.
    molecule_hierarchy = pl.DataFrame(
        [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7)],
        schema=['molregno', 'parent_molregno'],
        orient='row',
    )
    molecule_synonyms = pl.DataFrame(
        schema={'molsyn_id': pl.Int64, 'molregno': pl.Int64, 'synonyms': pl.Utf8, 'syn_type': pl.Utf8}
    )
    drugbank_lookup = pl.DataFrame(schema=RAW_DRUGBANK_SCHEMA)
    return {
        'molecule_dictionary': molecule_dictionary,
        'compound_structures': compound_structures,
        'molecule_hierarchy': molecule_hierarchy,
        'molecule_synonyms': molecule_synonyms,
        'drugbank_lookup': drugbank_lookup,
    }


def drugbank() -> pl.DataFrame:
    """Renamed drugbank lookup as consumed by _molecule_preprocess (empty by default)."""
    return pl.DataFrame(schema={'id': pl.Utf8, 'drugbank_id': pl.Utf8})


def rows_by_id(df: pl.DataFrame) -> dict:
    return {r['id']: r for r in df.to_dicts()}


NO_ALERTS = pl.DataFrame(schema={'molregno': pl.Int64, 'structuralAlerts': structural_alert_schema})
"""`pains_alerts` output for a dump in which no molecule has a PAINS alert."""


def _preprocess(t: dict, db: pl.DataFrame) -> pl.DataFrame:
    return _molecule_preprocess(
        t['molecule_dictionary'],
        t['compound_structures'],
        t['molecule_hierarchy'],
        t['molecule_synonyms'],
        db,
    )


def _process(t: dict, aact_batch: pl.DataFrame | None = None) -> pl.DataFrame:
    return process_molecules(
        t['molecule_dictionary'],
        t['compound_structures'],
        t['molecule_hierarchy'],
        t['molecule_synonyms'],
        t['drugbank_lookup'],
        t.get('structural_alerts', NO_ALERTS),
        aact_batch,
    )


# --- Tests for _molecule_preprocess ---


class TestMoleculePreprocess:
    def test_molblock_truncated_and_sdf_tags_stripped(self):
        """molblock is the source molfile truncated at `M  END`, SDF tags dropped."""
        t = tables()
        result = _preprocess(t, drugbank())
        molblock = rows_by_id(result)['CHEMBL1']['molblock']
        assert molblock == SAMPLE_MOLBLOCK
        assert '> <chembl_id>' not in molblock
        assert '$$$$' not in molblock

    def test_molblock_null_when_no_compound_structure(self):
        """molblock is null when the molecule has no compound_structures row."""
        t = tables()
        result = _preprocess(t, drugbank())
        assert rows_by_id(result)['CHEMBL2']['molblock'] is None

    def test_molfile_without_terminator_passed_through(self):
        """A source molfile with no `M  END` terminator is left unchanged."""
        t = tables()
        result = _preprocess(t, drugbank())
        assert rows_by_id(result)['CHEMBL4']['molblock'] == MOLFILE_NO_TERMINATOR

    def test_molblock_is_string_column(self):
        """molblock is exposed as a string column."""
        t = tables()
        result = _preprocess(t, drugbank())
        assert result.schema['molblock'] == pl.Utf8

    def test_pref_name_is_trimmed(self):
        """Leading and trailing whitespace on pref_name is stripped from name."""
        # A handful of pref_name values carry a trailing space; left untrimmed
        # they would reach the Platform as the drug name.
        t = tables()
        result = _preprocess(t, drugbank())
        assert rows_by_id(result)['CHEMBL3']['name'] == 'lone drug'

    def test_molblock_terminator_variants_all_truncate(self):
        """Zero, one, or two trailing newlines after `M  END` all truncate to exactly one."""
        # The published molblock ends "M  END\n" -- dropping that newline would
        # change the column, so this must be exact rather than lenient.
        t = tables()
        result = _preprocess(t, drugbank())
        rows = rows_by_id(result)
        for chembl_id in ('CHEMBL5', 'CHEMBL6', 'CHEMBL7'):
            molblock = rows[chembl_id]['molblock']
            assert molblock == SAMPLE_MOLBLOCK
            assert molblock.endswith('M  END\n')
            assert '> <chembl_id>' not in molblock


# --- Tests for process_molecules ---


class TestProcessMolecules:
    def test_molblock_preserved(self):
        """The truncated molblock survives process_molecules into the output."""
        t = tables()
        rows = rows_by_id(_process(t))
        assert rows['CHEMBL1']['molblock'] == SAMPLE_MOLBLOCK
        assert rows['CHEMBL2']['molblock'] is None

    def test_row_count_unchanged(self):
        """Adding molblock does not change the row count."""
        t = tables()
        result = _process(t)
        assert result.height == t['molecule_dictionary'].height

    def test_childless_molecule_has_null_childchemblids_not_empty_list(self):
        """A molecule with no children gets a null childChemblIds, not []."""
        # synonyms/tradeNames are coalesced to [] but childChemblIds is deliberately
        # left null: most molecules have no children, so filling it would rewrite
        # the column on nearly every row.
        t = tables()
        row = rows_by_id(_process(t))['CHEMBL1']
        assert row['childChemblIds'] is None

    def test_parent_with_children_gets_populated_childchemblids(self):
        """A molecule with children still gets the real childChemblIds list."""
        molecule_dictionary = pl.DataFrame(
            [(30, 'CHEMBLPARENT', 'Parent', 'Small molecule'), (31, 'CHEMBLCHILD', 'Child', 'Small molecule')],
            schema=['molregno', 'chembl_id', 'pref_name', 'molecule_type'],
            orient='row',
        )
        compound_structures = pl.DataFrame(schema=tables()['compound_structures'].schema)
        molecule_hierarchy = pl.DataFrame([(30, 30), (31, 30)], schema=['molregno', 'parent_molregno'], orient='row')
        molecule_synonyms = pl.DataFrame(
            schema={'molsyn_id': pl.Int64, 'molregno': pl.Int64, 'synonyms': pl.Utf8, 'syn_type': pl.Utf8}
        )
        result = process_molecules(
            molecule_dictionary,
            compound_structures,
            molecule_hierarchy,
            molecule_synonyms,
            tables()['drugbank_lookup'],
            NO_ALERTS,
        )
        rows = rows_by_id(result)
        assert rows['CHEMBLPARENT']['childChemblIds'] == ['CHEMBLCHILD']
        assert rows['CHEMBLCHILD']['childChemblIds'] is None


class TestCrossReferences:
    def test_drugbank_survives_while_chembl_cross_references_are_gone(self):
        """DrugBank cross references are unaffected by the removal of ChEMBL's own."""
        t = tables()
        t = {**t, 'drugbank_lookup': pl.DataFrame([('CHEMBL1', 'DB00001')], schema=RAW_DRUGBANK_SCHEMA, orient='row')}
        row = rows_by_id(_process(t))['CHEMBL1']
        assert {x['source'] for x in row['crossReferences']} == {'drugbank'}
        assert row['crossReferences'] == [{'source': 'drugbank', 'ids': ['DB00001']}]

    def test_two_drugbank_ids_give_one_molecule_through_the_unii_merge(self):
        """A ChEMBL id DrugBank maps to two ids stays one row, which the UNII merge requires.

        CHEMBL3 is a salt form of CHEMBL1's substance, so the merge links a form and checks ids are unique.
        """
        t = tables()
        molecule_dictionary = t['molecule_dictionary'].with_columns(
            pref_name=pl.when(pl.col('chembl_id') == 'CHEMBL1')
            .then(pl.lit('FOOMAB'))
            .when(pl.col('chembl_id') == 'CHEMBL3')
            .then(pl.lit('FOOMAB HYDROCHLORIDE'))
            .otherwise('pref_name')
        )
        drugbank_lookup = pl.DataFrame(
            [('CHEMBL1', 'DB00002'), ('CHEMBL1', 'DB00001')], schema=RAW_DRUGBANK_SCHEMA, orient='row'
        )
        records = pl.DataFrame(
            [('U_FOO', None, '1', None, None, 'chemical')],
            schema=dict.fromkeys(['UNII', 'NCIT', 'INN_ID', 'INCHIKEY', 'SMILES', 'SUBSTANCE_TYPE'], pl.String),
            orient='row',
        )
        names = pl.DataFrame(
            [('foomab [INN]', 'of', 'U_FOO'), ('foomab hydrochloride', 'of', 'U_FOO')],
            schema=['NAME', 'TYPE', 'UNII'],
            orient='row',
        )
        result = process_molecules(
            molecule_dictionary,
            t['compound_structures'],
            t['molecule_hierarchy'],
            t['molecule_synonyms'],
            drugbank_lookup,
            NO_ALERTS,
            None,
            (records, names),
        )
        rows = rows_by_id(result)
        assert result['id'].is_unique().all()
        assert rows['CHEMBL3']['parentId'] == 'CHEMBL1'
        assert {'source': 'drugbank', 'ids': ['DB00001', 'DB00002']} in rows['CHEMBL1']['crossReferences']

    def test_no_drugbank_id_means_no_cross_references(self):
        """With no ChEMBL source left, a molecule with no DrugBank id has none at all."""
        t = tables()
        row = rows_by_id(_process(t))['CHEMBL1']
        assert not row.get('crossReferences')


class TestSynonymStructs:
    def test_synonyms_are_label_source_structs(self):
        """ChEMBL synonyms become {label, source:'ChEMBL'} structs, sorted."""
        molecule_dictionary = pl.DataFrame(
            [(10, 'CHEMBL10', 'Aspirin', 'Small molecule')],
            schema=['molregno', 'chembl_id', 'pref_name', 'molecule_type'],
            orient='row',
        )
        compound_structures = pl.DataFrame(schema=tables()['compound_structures'].schema)
        molecule_hierarchy = pl.DataFrame([(10, 10)], schema=['molregno', 'parent_molregno'], orient='row')
        molecule_synonyms = pl.DataFrame(
            [(1, 10, 'ASA', 'OTHER'), (2, 10, 'Bayer', 'TRADE_NAME')],
            schema=['molsyn_id', 'molregno', 'synonyms', 'syn_type'],
            orient='row',
        )
        result = process_molecules(
            molecule_dictionary,
            compound_structures,
            molecule_hierarchy,
            molecule_synonyms,
            tables()['drugbank_lookup'],
            NO_ALERTS,
        )
        row = rows_by_id(result)['CHEMBL10']
        assert [(s['label'], s['source']) for s in row['synonyms']] == [('ASA', 'ChEMBL')]
        assert [(t['label'], t['source']) for t in row['tradeNames']] == [('Bayer', 'ChEMBL')]

    def test_empty_synonyms_are_empty_struct_array(self):
        """Molecules with no synonyms get an empty (not null) struct array."""
        t = tables()
        row = rows_by_id(_process(t))['CHEMBL1']
        assert row['synonyms'] == []
        assert row['tradeNames'] == []

    def test_synonyms_schema_is_struct(self):
        """Synonyms column type is list[struct[label,source]]."""
        t = tables()
        result = _process(t)
        field = result.schema['synonyms']
        assert isinstance(field, pl.List)
        element_type = field.inner
        assert isinstance(element_type, pl.Struct)
        assert {sub.name for sub in element_type.fields} == {'label', 'source'}

    def test_null_synonym_text_does_not_survive_inside_the_synonyms_list(self):
        """A molecule_synonyms row with a null label is dropped, not shipped as `None`."""
        # a bare polars list aggregation keeps nulls,
        # so this must be exercised explicitly -- Task 7 shipped this exact defect
        # for a different aggregation and it reached a Critical.
        molecule_dictionary = pl.DataFrame(
            [(20, 'CHEMBL20', 'Nullosyn', 'Small molecule')],
            schema=['molregno', 'chembl_id', 'pref_name', 'molecule_type'],
            orient='row',
        )
        compound_structures = pl.DataFrame(schema=tables()['compound_structures'].schema)
        molecule_hierarchy = pl.DataFrame([(20, 20)], schema=['molregno', 'parent_molregno'], orient='row')
        molecule_synonyms = pl.DataFrame(
            [(1, 20, None, 'OTHER'), (2, 20, 'Realonym', 'OTHER'), (3, 20, None, 'TRADE_NAME')],
            schema=['molsyn_id', 'molregno', 'synonyms', 'syn_type'],
            orient='row',
        )
        result = process_molecules(
            molecule_dictionary,
            compound_structures,
            molecule_hierarchy,
            molecule_synonyms,
            tables()['drugbank_lookup'],
            NO_ALERTS,
        )
        row = rows_by_id(result)['CHEMBL20']
        assert row['synonyms'] == [{'label': 'Realonym', 'source': 'ChEMBL'}]
        assert row['tradeNames'] == []
        assert None not in [s['label'] for s in row['synonyms']]


class TestMergeAndTwoSource:
    def test_two_source_molecule(self):
        molecule_dictionary = pl.DataFrame(
            [(1, 'CHEMBL1', 'Filgrastim', 'Protein')],
            schema=['molregno', 'chembl_id', 'pref_name', 'molecule_type'],
            orient='row',
        )
        compound_structures = pl.DataFrame(schema=tables()['compound_structures'].schema)
        molecule_hierarchy = pl.DataFrame([(1, 1)], schema=['molregno', 'parent_molregno'], orient='row')
        molecule_synonyms = pl.DataFrame(
            [(1, 1, 'Neupogen', 'TRADE_NAME')],
            schema=['molsyn_id', 'molregno', 'synonyms', 'syn_type'],
            orient='row',
        )

        batch = v2_frame({
            'NCT1': {'links': [v2_link('Filgrastim', 'neutropenia', synonyms=['G-CSF'])]},
            'NCT2': {'links': [v2_link('Filgrastim', 'neutropenia', synonyms=['G-CSF'])]},
        })

        result = process_molecules(
            molecule_dictionary,
            compound_structures,
            molecule_hierarchy,
            molecule_synonyms,
            tables()['drugbank_lookup'],
            NO_ALERTS,
            batch,
        )
        row = rows_by_id(result)['CHEMBL1']
        sources = {s['source'] for s in row['synonyms']}
        labels = {s['label'] for s in row['synonyms']}
        assert 'AACT' in sources
        assert 'g-csf' in labels
        assert row['name'] == 'Filgrastim'  # AACT label never becomes name

    def test_unii_names_anchor_trials_and_foreign_inns_are_dropped(self):
        molecule_dictionary = pl.DataFrame(
            [(1, 'CHEMBL1', None, 'Small molecule'), (2, 'CHEMBL2', 'Otherol', 'Small molecule')],
            schema=tables()['molecule_dictionary'].schema,
            orient='row',
        )
        compound_structures = pl.DataFrame(
            [(1, 'C', 'KEY-DARA', None), (2, 'CC', 'KEY-OTHER', None)],
            schema=tables()['compound_structures'].schema,
            orient='row',
        )
        molecule_hierarchy = pl.DataFrame([(1, 1), (2, 2)], schema=['molregno', 'parent_molregno'], orient='row')
        # ChEMBL has a code for CHEMBL1 but no name: the INN must win over it
        molecule_synonyms = pl.DataFrame(
            [(1, 1, 'RMC-6236', 'RESEARCH_CODE')],
            schema=['molsyn_id', 'molregno', 'synonyms', 'syn_type'],
            orient='row',
        )
        records = pl.DataFrame(
            [('U_DARA', 'C188048', '12345', 'KEY-DARA', 'C1CC', 'chemical')],
            schema=['UNII', 'NCIT', 'INN_ID', 'INCHIKEY', 'SMILES', 'SUBSTANCE_TYPE'],
            orient='row',
        )
        names = pl.DataFrame(
            [('daraxonrasib [INN]', 'cn', 'U_DARA'), ('RMC-6236', 'cd', 'U_DARA')],
            schema=['NAME', 'TYPE', 'UNII'],
            orient='row',
        )
        trial = {'links': [v2_link('daraxonrasib', 'pdac', synonyms=['rmx-9'])]}
        comparator = {'links': [v2_link('Otherol', 'pdac', synonyms=['daraxonrasib'])]}
        batch = v2_frame({'NCT1': trial, 'NCT2': trial, 'NCT3': comparator, 'NCT4': comparator})

        result = rows_by_id(
            process_molecules(
                molecule_dictionary,
                compound_structures,
                molecule_hierarchy,
                molecule_synonyms,
                tables()['drugbank_lookup'],
                NO_ALERTS,
                batch,
                (records, names),
            )
        )
        dara, other = result['CHEMBL1'], result['CHEMBL2']
        assert dara['name'] == 'DARAXONRASIB'
        assert {'label': 'rmx-9', 'source': 'AACT'} in dara['synonyms']
        assert {'label': 'daraxonrasib', 'source': 'UNII'} in dara['synonyms']
        assert dara['crossReferences'] == [
            {'source': 'UNII', 'ids': ['U_DARA']},
            {'source': 'NCIt', 'ids': ['C188048']},
        ]
        assert 'daraxonrasib' not in {s['label'] for s in other['synonyms']}

    def test_an_inn_substance_chembl_does_not_have_becomes_a_molecule(self):
        molecule_dictionary = pl.DataFrame(
            [(1, 'CHEMBL1', 'Otherol', 'Small molecule')], schema=tables()['molecule_dictionary'].schema, orient='row'
        )
        compound_structures = pl.DataFrame(
            [(1, 'C', 'KEY-OTHER', None)], schema=tables()['compound_structures'].schema, orient='row'
        )
        molecule_hierarchy = pl.DataFrame([(1, 1)], schema=['molregno', 'parent_molregno'], orient='row')
        molecule_synonyms = pl.DataFrame(
            schema={'molsyn_id': pl.Int64, 'molregno': pl.Int64, 'synonyms': pl.String, 'syn_type': pl.String}
        )
        records = pl.DataFrame(
            [('FN3VWV28BC', 'C184', '1', None, None, 'protein')],
            schema=dict.fromkeys(['UNII', 'NCIT', 'INN_ID', 'INCHIKEY', 'SMILES', 'SUBSTANCE_TYPE'], pl.String),
            orient='row',
        )
        names = pl.DataFrame([('iparomlimab [INN]', 'cn', 'FN3VWV28BC')], schema=['NAME', 'TYPE', 'UNII'], orient='row')
        trial = {'links': [v2_link('iparomlimab', 'nsclc', synonyms=['ql1604x'])]}
        batch = v2_frame({'NCT1': trial, 'NCT2': trial})

        result = process_molecules(
            molecule_dictionary,
            compound_structures,
            molecule_hierarchy,
            molecule_synonyms,
            tables()['drugbank_lookup'],
            NO_ALERTS,
            batch,
            (records, names),
        )
        assert dict(result.schema) == dict(chembl_molecule_schema)
        row = rows_by_id(result)['FN3VWV28BC']
        assert (row['name'], row['drugType'], row['parentId'], row['obsoleteIds']) == (
            'IPAROMLIMAB',
            'Antibody',
            None,
            [],
        )
        # trial names anchor on the new molecule like on any other
        assert {'label': 'ql1604x', 'source': 'AACT'} in row['synonyms']
        assert row['crossReferences'] == [
            {'source': 'UNII', 'ids': ['FN3VWV28BC']},
            {'source': 'NCIt', 'ids': ['C184']},
        ]

    def test_process_molecules_without_aact_batch_still_works(self):
        """process_molecules without a batch arg behaves as before (no AACT)."""
        t = tables()
        result = _process(t)
        assert result.height == t['molecule_dictionary'].height


class TestOrderIsDeterministic:
    """`childChemblIds` is published, and nothing upstream pins the order it is built in.

    The rows feeding the aggregation come from a `SELECT DISTINCT` against a restored
    dump, which promises no order, and polars' `group_by`/`unique` promise none either.
    The aggregation therefore has to impose one itself.

    Both tests need a parent with many children: with only a handful, `unique` happens
    to return them in a stable order and the tests pass whether or not the code sorts,
    which would make them decoration rather than a guard.
    """

    CHILDREN = 200

    @classmethod
    def _tables(cls, order: list[int]) -> dict:
        """One parent (molregno 1) with `CHILDREN` children, rows in `order`.

        `order` permutes BOTH tables. The molecule_dictionary order is the one that
        actually reaches the aggregation -- `_molecule_preprocess` joins the hierarchy
        onto it, so the join output follows the dictionary, not the hierarchy read.
        Permuting only the hierarchy leaves the result stable and proves nothing.
        """
        molecule_dictionary = pl.DataFrame(
            [(m, f'CHEMBL{m:04d}', f'Drug {m}', 'Small molecule') for m in [1, *order]],
            schema=['molregno', 'chembl_id', 'pref_name', 'molecule_type'],
            orient='row',
        )
        return {
            'molecule_dictionary': molecule_dictionary,
            'compound_structures': pl.DataFrame(
                schema={
                    'molregno': pl.Int64,
                    'canonical_smiles': pl.Utf8,
                    'standard_inchi_key': pl.Utf8,
                    'molfile': pl.Utf8,
                }
            ),
            'molecule_hierarchy': pl.DataFrame(
                [(1, 1), *[(child, 1) for child in order]],
                schema=['molregno', 'parent_molregno'],
                orient='row',
            ),
            'molecule_synonyms': pl.DataFrame(
                schema={'molsyn_id': pl.Int64, 'molregno': pl.Int64, 'synonyms': pl.Utf8, 'syn_type': pl.Utf8}
            ),
            'drugbank_lookup': pl.DataFrame(schema=RAW_DRUGBANK_SCHEMA),
        }

    @classmethod
    def _permutations(cls) -> list[list[int]]:
        children = list(range(2, cls.CHILDREN + 2))
        rng = random.Random(0)
        shuffled = []
        for _ in range(3):
            p = children[:]
            rng.shuffle(p)
            shuffled.append(p)
        return [children, children[::-1], *shuffled]

    def test_child_order_does_not_depend_on_row_order(self):
        """Element order inside the published `childChemblIds` array."""
        results = [rows_by_id(_process(self._tables(p)))['CHEMBL0001']['childChemblIds'] for p in self._permutations()]
        assert results[0] == sorted(results[0])
        assert all(r == results[0] for r in results), 'childChemblIds varied with input row order'

    def test_the_same_input_gives_the_same_output(self):
        """`unique(subset=...)` keeps one row per id and may pick any of them.

        Output row order deliberately follows the input's -- that is what
        `maintain_order` preserves -- so this asserts reproducibility, not
        independence: the same frame in must give the same frame out. Pinning the
        input order itself is a separate matter, and this module's reads are not
        ordered.
        """
        t = self._tables(list(range(2, self.CHILDREN + 2)))
        runs = [_process(t) for _ in range(3)]
        assert all(r.equals(runs[0]) for r in runs), 'repeated runs on one input differed'


class TestStepExtraction:
    """The step reads its optional AACT extraction through `EXTRACTION_V2.read`."""

    @staticmethod
    def _source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
        t = tables() | alert_tables()
        monkeypatch.setattr(chembl_molecule_module, 'read_dump_tables', lambda *args, **kwargs: t)
        drugbank_file = tmp_path / 'drugbank.tsv'
        drugbank_file.write_text("From src:'1'\tTo src:'2'\n")
        return {'chembl': tmp_path / 'dump', 'drugbank': drugbank_file}

    @staticmethod
    def _publish(directory: Path, metadata: dict) -> Path:
        publish_snapshot(v2_frame({}), str(directory), metadata, None)
        return directory

    def test_a_matching_extraction_is_read(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = self._source(tmp_path, monkeypatch)
        metadata = {**EXTRACTION_V2.metadata('0' * 64, None), 'tag': EXTRACTION_V2.release_tag()}
        source['aact_trial_extraction'] = self._publish(tmp_path / 'extraction', metadata)
        chembl_molecule(source, tmp_path / 'out', {}, SimpleNamespace(work_path=tmp_path))
        assert pl.read_parquet(tmp_path / 'out').height == tables()['molecule_dictionary'].height

    def test_an_extraction_of_another_tag_fails(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = self._source(tmp_path, monkeypatch)
        source['aact_trial_extraction'] = self._publish(tmp_path / 'extraction', EXTRACTION_V2.metadata('f' * 64, None))
        with pytest.raises(ValueError, match='this code expects'):
            chembl_molecule(source, tmp_path / 'out', {}, SimpleNamespace(work_path=tmp_path))

    def test_the_step_works_without_an_extraction(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = self._source(tmp_path, monkeypatch)
        chembl_molecule(source, tmp_path / 'out', {}, SimpleNamespace(work_path=tmp_path))
        assert pl.read_parquet(tmp_path / 'out').height == tables()['molecule_dictionary'].height

    @pytest.mark.parametrize('key', ['unii_records', 'unii_names'])
    def test_one_unii_list_alone_fails(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str) -> None:
        source = self._source(tmp_path, monkeypatch)
        source[key] = tmp_path / 'unii.zip'
        with pytest.raises(ValueError, match='must be given together'):
            chembl_molecule(source, tmp_path / 'out', {}, SimpleNamespace(work_path=tmp_path))


def test_chembl_molecule_refuses_a_v1_extraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = TestStepExtraction._source(tmp_path, monkeypatch)
    v1 = EXTRACTION.metadata(schema_digest(ClinicalReportExtractionSchema), None)
    source['aact_trial_extraction'] = TestStepExtraction._publish(tmp_path / 'extraction', v1)
    with pytest.raises(ValueError, match=r"kind 'extraction', not 'extraction_v2'"):
        chembl_molecule(source, tmp_path / 'out', {}, SimpleNamespace(work_path=tmp_path))


# --- Tests for pains_alerts ---


def alert_tables() -> dict[str, pl.DataFrame]:
    """Raw ChEMBL alert tables, typed as `read_dump_tables` returns them."""
    return {
        # molregno 1: two PAINS alerts, one listed twice, plus a Glaxo one; 2: Glaxo only
        'compound_structural_alerts': pl.DataFrame({'molregno': [1, 1, 1, 1, 2], 'alert_id': [40, 9, 7, 9, 12]}),
        'structural_alerts': pl.DataFrame({
            'alert_id': [7, 9, 12, 40],
            'alert_set_id': [4, 4, 1, 4],
            'alert_name': ['quinone_A(370)', 'ene_rhod_A(235)', 'Michael acceptor', 'catechol_A(92)'],
        }),
        'structural_alert_sets': pl.DataFrame({'alert_set_id': [1, 4], 'set_name': ['Glaxo', 'PAINS']}),
    }


def _pains(**overrides: pl.DataFrame) -> pl.DataFrame:
    t = alert_tables() | overrides
    return pains_alerts(t['compound_structural_alerts'], t['structural_alerts'], t['structural_alert_sets'])


class TestPainsAlerts:
    def test_several_pains_alerts_sorted_by_id_without_duplicates(self):
        assert _pains().rows() == [
            (
                1,
                [
                    {'alertId': 7, 'alertName': 'quinone_A(370)'},
                    {'alertId': 9, 'alertName': 'ene_rhod_A(235)'},
                    {'alertId': 40, 'alertName': 'catechol_A(92)'},
                ],
            )
        ]

    @pytest.mark.parametrize('set_names', [['Glaxo', 'PAINS_v2'], ['PAINS', 'PAINS']], ids=['renamed', 'duplicated'])
    def test_pains_set_must_exist_exactly_once(self, set_names):
        sets = pl.DataFrame({'alert_set_id': [1, 4], 'set_name': set_names})
        with pytest.raises(ValueError, match='one alert set named PAINS'):
            _pains(structural_alert_sets=sets)

    @staticmethod
    def _alerts(compound_structural_alerts: pl.DataFrame) -> dict:
        result = _process(
            tables() | {'structural_alerts': _pains(compound_structural_alerts=compound_structural_alerts)}
        )
        assert dict(result.schema) == dict(chembl_molecule_schema)
        return {
            r['id']: None if r['structuralAlerts'] is None else [a['alertId'] for a in r['structuralAlerts']]
            for r in result.iter_rows(named=True)
        }

    def test_process_molecules_joins_alerts_on_molregno_and_keeps_every_molecule(self):
        # CHEMBL1 has two PAINS alerts and CHEMBL3 only a Glaxo one; CHEMBL4 has a molfile but no SMILES
        alerts = self._alerts(pl.DataFrame({'molregno': [1, 1, 3], 'alert_id': [9, 7, 12]}))
        assert alerts['CHEMBL1'] == [7, 9]
        assert [alerts[i] for i in ('CHEMBL3', 'CHEMBL4', 'CHEMBL5', 'CHEMBL6', 'CHEMBL7')] == [[]] * 5

    def test_a_molecule_without_a_structure_has_no_alert_list(self):
        # CHEMBL2, an antibody, has no structure: not checked, rather than clean
        assert self._alerts(pl.DataFrame({'molregno': [1], 'alert_id': [7]}))['CHEMBL2'] is None

    def test_alerts_on_a_molecule_without_a_published_structure_are_kept(self):
        assert self._alerts(pl.DataFrame({'molregno': [2], 'alert_id': [9]}))['CHEMBL2'] == [9]
