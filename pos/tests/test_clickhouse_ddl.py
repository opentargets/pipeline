"""pos.clickhouse_ddl: ClickHouse landing DDL generated from the dataset models."""

import datetime as dt
import json
import re
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Literal, get_args

import polars as pl
import pytest
from ot_datamodels import Serving
from ot_datamodels.base import DatasetModel, PolarsDtype, PrimaryKey, StructModel
from ot_datamodels.discovery import VIEWS_PACKAGE, discover_datasets
from ot_datamodels.outputs.study import Study
from ot_datamodels.outputs.target import Target
from ot_datamodels.outputs.variant import Variant
from ot_datamodels.spec import dataset_spec
from ot_datamodels.views.association_otf_disease_view import AssociationOtfDiseaseView
from ot_datamodels.views.association_otf_target_view import AssociationOtfTargetView
from ot_datamodels.views.coding_variant_by_target_view import CodingVariantByTargetView
from ot_datamodels.views.coding_variant_by_variant_view import CodingVariantByVariantView
from ot_datamodels.views.colocalisation_by_credible_set_view import ColocalisationByCredibleSetView
from ot_datamodels.views.credible_set_locus_view import CredibleSetLocusView
from ot_datamodels.views.credible_set_view import CredibleSetView
from ot_datamodels.views.disease_phenotype_by_disease_view import DiseasePhenotypeByDiseaseView
from ot_datamodels.views.disease_view import DiseaseView
from ot_datamodels.views.drug_mechanism_of_action_by_drug_view import DrugMechanismOfActionByDrugView
from ot_datamodels.views.drug_warning_by_drug_view import DrugWarningByDrugView
from ot_datamodels.views.interaction_by_target_view import InteractionByTargetView
from ot_datamodels.views.l2g_prediction_by_credible_set_view import L2gPredictionByCredibleSetView
from ot_datamodels.views.mouse_phenotype_by_target_view import MousePhenotypeByTargetView
from ot_datamodels.views.pharmacovigilance_by_drug_view import PharmacovigilanceByDrugView
from ot_datamodels.views.study_credible_set_view import StudyCredibleSetView
from ot_datamodels.views.study_view import StudyView
from ot_datamodels.views.target_by_region_view import TargetByRegionView
from ot_datamodels.views.target_credible_set_view import TargetCredibleSetView
from ot_datamodels.views.target_prioritisation_view import TargetPrioritisationView
from ot_datamodels.views.target_view import TargetView
from ot_datamodels.views.transcript_consequence_by_variant_view import TranscriptConsequenceByVariantView
from ot_datamodels.views.transcript_view import TranscriptView
from ot_datamodels.views.variant_credible_set_view import VariantCredibleSetView
from ot_datamodels.views.variant_view import VariantView
from ot_datamodels.vocabularies import (
    ChemblActionType,
    ChemblTargetType,
    ChemblWarningType,
    Chromosome,
    CredibleSetQualityControl,
    Datasource,
    Datatype,
    FineMappingMethod,
    HpoAspect,
    HpoEvidenceCode,
    HpoResource,
    HpoSex,
    InteractionSource,
    MechanismCuration,
    StudyType,
    TranscriptBiotype,
    VariantQualityControl,
)
from pydantic import Field

from pos import clickhouse_ddl
from pos.clickhouse_ddl import (
    ROCKSDB_BUCKETS,
    CHType,
    LoadSql,
    columns,
    create_sql,
    fixture_sql,
    input_dir,
    landing_ddl,
    load_sql,
    render,
    served_views,
)

ROOT = Path(__file__).parents[1]


class Foo(StructModel):
    a: str
    b: int


class Bar(StructModel):
    a: str


class Toy(DatasetModel):
    dataset_name = 'toy'
    dataset_title = 'Toy'
    dataset_description = 'Toy.'
    example = {}
    clickhouse = Serving(
        engine='mergetree',
        order_by=('marked',),
        low_cardinality=frozenset({'low_cardinality'}),
    )

    marked: int = Field(ge=0, le=2**32 - 1)
    marked_nullable: int | None = Field(ge=0, le=2**32 - 1)
    literal: Literal['a', 'b']
    enum: Annotated[Literal['x', 'y'], PolarsDtype(pl.Enum)]
    integer_enum: Annotated[Literal[-1, 0, 1], PolarsDtype(pl.Int32)]
    flag: bool
    day: dt.date
    score: float | None
    tags: list[str]
    maybe_tags: list[str | None]
    nested: list[list[int]]
    struct: Foo
    nullable_struct: Foo | None
    low_cardinality: str | None
    bars: list[Bar | None]


def _bare(t: CHType) -> str:
    """The rendered type with its Tuple field names bare, as the served column strings below spell them."""
    return render(t).replace('`', '')


def _rendered(name: str) -> str:
    return render(dict(columns(Toy))[name])


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('marked', 'UInt32'),
        ('marked_nullable', 'Nullable(UInt32)'),
        ('literal', 'String'),
        ('enum', "Enum8('x' = 1, 'y' = 2)"),
        ('integer_enum', "Enum8('-1' = -1, '0' = 0, '1' = 1)"),
        ('flag', 'Bool'),
        ('day', 'Date'),
        ('score', 'Nullable(Float64)'),
        ('tags', 'Array(String)'),
        ('maybe_tags', 'Array(Nullable(String))'),
        ('nested', 'Array(Array(Int64))'),
        ('struct', 'Tuple(`a` String, `b` Int64)'),
        ('nullable_struct', 'Tuple(`a` Nullable(String), `b` Nullable(Int64))'),
    ],
)
def test_column_type(name, expected):
    assert _rendered(name) == expected


def test_low_cardinality_nullable_order():
    assert _rendered('low_cardinality') == 'LowCardinality(Nullable(String))'


def test_list_of_nullable_structs():
    assert _rendered('bars') == 'Array(Tuple(`a` Nullable(String)))'


def test_columns_in_model_order():
    assert [name for name, _ in columns(Toy)] == [f.name for f in dataset_spec(Toy).fields]


class MemberA(DatasetModel):
    dataset_name = 'member_a'
    dataset_title = 'A'
    dataset_description = 'A.'
    example = {}

    id: str
    s: Bar
    l: list[str]  # noqa: E741
    only_a: int


class Quoted(DatasetModel):
    dataset_name = 'quoted'
    dataset_title = 'Q'
    dataset_description = 'Q.'
    example = {}

    label: Annotated[Literal["it's", 'back\\slash'], PolarsDtype(pl.Enum)]


def test_enum_labels_are_escaped():
    assert render(columns(Quoted)[0][1]) == r"Enum8('it\'s' = 1, 'back\\slash' = 2)"


BigLiteral = Literal[tuple(f'v{i}' for i in range(128))]  # ty: ignore[invalid-type-form]


class BigEnum(StructModel):
    a: Annotated[BigLiteral, PolarsDtype(pl.Enum)]


class BigEnumDataset(DatasetModel):
    dataset_name = 'big_enum'
    dataset_title = 'B'
    dataset_description = 'B.'
    example = {}

    s: BigEnum


def test_enum_too_large_names_the_path():
    with pytest.raises(ValueError, match=r'^s/a: 128 Enum categories'):
        columns(BigEnumDataset)


class WideIntegerEnum(DatasetModel):
    dataset_name = 'wide_integer_enum'
    dataset_title = 'W'
    dataset_description = 'W.'
    example = {}

    s: Annotated[Literal[0, 128], PolarsDtype(pl.Int32)]


def test_an_integer_literal_beyond_enum8_names_the_path():
    with pytest.raises(ValueError, match=r'^s: Literal values \(0, 128\) do not fit Enum8'):
        columns(WideIntegerEnum)


def test_pos_ddl_prints_one_dataset(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr('sys.argv', ['pos-ddl', 'disease_view'])
    clickhouse_ddl.main()
    out = capsys.readouterr().out
    assert out.startswith('CREATE TABLE IF NOT EXISTS `disease_view_log` (')


def test_pos_ddl_all_prints_every_served_view_of_the_product(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr('sys.argv', ['pos-ddl', '--all'])
    clickhouse_ddl.main()
    platform = capsys.readouterr().out
    monkeypatch.setattr('sys.argv', ['pos-ddl', '--all', '--product', 'ppp'])
    clickhouse_ddl.main()
    ppp = capsys.readouterr().out
    assert platform.splitlines() == [f'{landing_ddl(m)};' for m in served_views('platform').values()]
    assert ppp.splitlines() == [f'{landing_ddl(m)};' for m in served_views('ppp').values()]
    assert '`evidence_eva_view_log`' in platform
    assert '`evidence_encore_view_log`' not in platform
    assert '`evidence_encore_view_log`' in ppp


def test_landing_ddl_quotes_identifiers():
    assert landing_ddl(MemberA).startswith('CREATE TABLE IF NOT EXISTS `member_a_log` (`id` String, `s` Tuple(`a`')


def test_every_view_is_served():
    assert set(served_views()) == set(discover_datasets(VIEWS_PACKAGE))


def test_a_served_view_lands_from_its_folder_and_builds_its_table():
    sql = load_sql(DiseaseView)
    assert (sql.landing, input_dir(DiseaseView)) == ('disease_view_log', 'view/disease_view')
    statements = sql.build
    assert statements[0] == 'DROP DICTIONARY IF EXISTS `disease_names` SYNC'
    assert statements[2].endswith('ENGINE = EmbeddedRocksDB() PRIMARY KEY `id`')
    assert statements[-1] == 'DROP TABLE `disease_view_log` SYNC'
    assert load_sql(TargetView).build[0] == 'DROP DICTIONARY IF EXISTS `target_symbols` SYNC'
    by_region = load_sql(TargetByRegionView).build
    assert by_region[1].endswith('ENGINE = MergeTree() ORDER BY (`chromosome`, `start`, `end`)')
    assert by_region[3] == 'OPTIMIZE TABLE `target_by_region_view` FINAL'


class Typed(DatasetModel):
    dataset_name = 'typed_view'
    dataset_title = 'Typed'
    dataset_description = 'Typed.'
    example = {}
    clickhouse = Serving(
        engine='mergetree',
        order_by=('count',),
        low_cardinality=frozenset({'names[]', 'bars[]/a'}),
    )

    count: int = Field(ge=0, le=2**32 - 1)
    names: list[str]
    nested: Foo | None
    bars: list[Bar | None]


def test_low_cardinality_sets_the_view_s_strings():
    assert [(name, render(t)) for name, t in columns(Typed)] == [
        ('count', 'UInt32'),
        ('names', 'Array(LowCardinality(String))'),
        ('nested', 'Tuple(`a` Nullable(String), `b` Nullable(Int64))'),
        ('bars', 'Array(Tuple(`a` LowCardinality(Nullable(String))))'),
    ]


@pytest.mark.parametrize('path', ['missing', 'names', 'nested', 'bars[]', 'nested/c', 'count', 'nested/b'])
def test_a_low_cardinality_path_that_is_no_string_primitive_fails(monkeypatch, path):
    monkeypatch.setattr(Typed, 'clickhouse', Serving(engine='rocksdb', low_cardinality=frozenset({path})))
    match = rf"typed_view: low_cardinality paths \['{re.escape(path)}'\] are not string primitives"
    with pytest.raises(ValueError, match=match):
        columns(Typed)


@pytest.mark.parametrize(
    ('dtype', 'bounds', 'expected'),
    [
        (pl.Int64(), {}, 'Int64'),
        (pl.Int32(), {}, 'Int32'),
        (pl.Int32(), {'le': 10}, 'Int32'),
        (pl.Int64(), {'ge': 0}, 'UInt64'),
        (pl.Int32(), {'ge': 0}, 'UInt32'),
        (pl.Int8(), {'ge': 1}, 'UInt8'),
        (pl.UInt32(), {}, 'UInt32'),
        (pl.UInt8(), {'le': 1}, 'UInt8'),
        (pl.Int64(), {'ge': 0, 'le': 255}, 'UInt8'),
        (pl.Int64(), {'ge': 0, 'le': 256}, 'UInt16'),
        (pl.Int64(), {'ge': 0, 'le': 2**32 - 1}, 'UInt32'),
        (pl.Int64(), {'ge': 0, 'le': 2**32}, 'UInt64'),
        (pl.Int8(), {'ge': 0, 'le': 1000}, 'UInt16'),
        (pl.Int64(), {'gt': -1, 'lt': 256}, 'UInt8'),
        (pl.Int64(), {'ge': -1, 'le': 1}, 'Int8'),
        (pl.Int64(), {'ge': -129, 'le': 0}, 'Int16'),
        (pl.Int64(), {'ge': -(2**31), 'le': 2**31 - 1}, 'Int32'),
        (pl.Int64(), {'ge': -(2**31), 'le': 2**31}, 'Int64'),
    ],
)
def test_an_integer_s_type_comes_from_its_bounds(dtype, bounds, expected):
    value = Annotated[int, PolarsDtype(dtype), Field(**bounds)]
    model = _one_column(value)
    assert render(columns(model)[0][1]) == expected
    assert render(columns(_one_column(value | None))[0][1]) == f'Nullable({expected})'


@pytest.mark.parametrize('bounds', [{'ge': 0, 'le': 2**64}, {'ge': -(2**63) - 1, 'le': 0}])
def test_bounds_no_integer_holds_fail(bounds):
    with pytest.raises(ValueError, match='fit no 64-bit integer'):
        columns(_one_column(Annotated[int, Field(**bounds)]))


def _one_column(annotation) -> type[DatasetModel]:
    """A model of one column `value`."""
    namespace = {
        '__annotations__': {'value': annotation},
        'dataset_name': 'one_column',
        'dataset_title': 'One',
        'dataset_description': 'One.',
        'example': {},
    }
    return type('OneColumn', (DatasetModel,), namespace)


def test_an_output_declaring_clickhouse_fails_the_served_views(monkeypatch):
    served = SimpleNamespace(clickhouse=DiseaseView.clickhouse)
    monkeypatch.setattr(clickhouse_ddl, 'discover_datasets', lambda: {'disease': served, 'target': Target})
    with pytest.raises(ValueError, match=r"output models \['disease'\] declare clickhouse"):
        served_views()


def test_served_views_follow_the_product():
    assert set(served_views()) - set(served_views('platform')) == {
        'association_timeseries_view',
        'otar_view',
        *(f'evidence_{s}_view' for s in ('encore', 'ot_crispr', 'ot_crispr_validation')),
    }
    assert set(served_views('ppp')) == set(served_views())


def _type_at(cols: Sequence[tuple[str, CHType]], path: str) -> CHType | None:
    """The type at `a`, `a/b` or `a[]/b` (`a[]` is the element); a Tuple of `cols` for ''; None if absent."""
    t: CHType | None = CHType('Tuple', fields=tuple(cols))
    for part in path.split('/') if path else []:
        name, lists = part, 0
        while name.endswith('[]'):
            name, lists = name[:-2], lists + 1
        t = dict(t.fields).get(name) if t is not None else None
        for _ in range(lists):
            t = t.element if t is not None else None
    return t


#: The `targets` landing types the markers on the `target` model keep.
TARGET_VIEW_TYPES = {
    'genomicLocation/start': 'UInt32',
    'genomicLocation/end': 'UInt32',
    'genomicLocation/strand': "Enum8('-1' = -1, '0' = 0, '1' = 1)",
    'constraint[]/exp': 'Nullable(Float32)',
    'constraint[]/oe': 'Nullable(Float32)',
    'constraint[]/oeLower': 'Nullable(Float32)',
    'constraint[]/oeUpper': 'Nullable(Float32)',
    'constraint[]/score': 'Nullable(Float32)',
    'constraint[]/obs': 'Nullable(UInt32)',
    'constraint[]/upperBin': 'Nullable(UInt32)',
    'constraint[]/upperBin6': 'Nullable(UInt32)',
    'constraint[]/upperRank': 'Nullable(UInt32)',
    'hallmarks/attributes[]/pmid': 'Nullable(UInt32)',
    'hallmarks/cancerHallmarks[]/pmid': 'UInt32',
    'targetClass[]/id': 'UInt32',
}


@pytest.mark.parametrize(('path', 'expected'), TARGET_VIEW_TYPES.items())
def test_target_view_keeps_landing_types(path, expected):
    t = _type_at(columns(TargetView), path)
    assert t is not None
    assert render(t) == expected


def test_disease_view_landing_is_the_served_disease():
    assert ', '.join(f'{n} {_bare(t)}' for n, t in columns(DiseaseView)) == (
        'id String, name String, therapeuticAreas Array(LowCardinality(String)), description Nullable(String), '
        'dbXRefs Array(String), obsoleteTerms Array(String), '
        'synonyms Array(Tuple(relation String, terms Array(Nullable(String)))), '
        'parents Array(LowCardinality(String)), children Array(String), ancestors Array(LowCardinality(String)), '
        'descendants Array(String), isTherapeuticArea Bool, studyIds Array(String), indirectStudyIds Array(String)'
    )


def _enum8(vocabulary) -> str:
    """The Enum8 pos generates for a vocabulary: its values numbered from 1 in order."""
    return f'Enum8({", ".join(f"'{v}' = {i}" for i, v in enumerate(get_args(vocabulary), 1))})'


#: the columns of the served associations_otf_* tables as aotf.sql built them (read off system.columns), but
#: for target isMeasurement, UInt8 there
AOTF_SERVED = {
    'rowId': 'String',
    'A': 'LowCardinality(String)',
    'B': 'LowCardinality(String)',
    'datatypeId': _enum8(Datatype),
    'datasourceId': _enum8(Datasource),
    'rowScore': 'Float64',
    'searchA': 'Nullable(String)',
    'searchB': 'Nullable(String)',
    'noveltyDirect': 'Nullable(Float64)',
    'noveltyIndirect': 'Nullable(Float64)',
}


@pytest.mark.parametrize(
    ('model', 'extra'),
    [
        (AssociationOtfDiseaseView, {'indirect': 'Array(String)'}),
        (AssociationOtfTargetView, {'isMeasurement': 'Bool', 'indirect': 'Array(LowCardinality(String))'}),
    ],
    ids=['disease', 'target'],
)
def test_aotf_views_land_the_served_columns(model, extra):
    served = {**AOTF_SERVED, **extra}
    order = ['rowId', 'A', 'B', 'datatypeId', 'datasourceId', 'rowScore', 'searchA', 'searchB']
    if 'isMeasurement' in extra:
        order.append('isMeasurement')
    order += ['noveltyDirect', 'noveltyIndirect', 'indirect']
    landed = {n: _bare(t) for n, t in columns(model)}
    assert list(landed) == order
    assert landed == served


_DETECTION = 'Array(Tuple(miIdentifier Nullable(String), shortName Nullable(String)))'
#: the served interaction table as interaction.sql built it (read off system.columns): no LowCardinality survives
#: groupArray, the speciesA names and interactionResources.sourceDatabase are String, taxon ids UInt32
INTERACTION_SERVED = (
    'targetA String, idx UInt32, intA String, targetB Nullable(String), intB String, '
    'intABiologicalRole String, intBBiologicalRole String, scoring Nullable(Float64), count UInt8, '
    f'sourceDatabase {_enum8(InteractionSource)}, '
    'speciesA Tuple(mnemonic String, scientificName String, taxonId UInt32), '
    'speciesB Tuple(mnemonic String, scientificName Nullable(String), taxonId Nullable(UInt32)), '
    'evidences Array(Tuple('
    'evidenceScore Nullable(Float64), expansionMethodMiIdentifier Nullable(String), '
    'expansionMethodShortName Nullable(String), hostOrganismScientificName Nullable(String), '
    'hostOrganismTaxId Nullable(UInt32), interactionDetectionMethodMiIdentifier String, '
    'interactionDetectionMethodShortName String, interactionIdentifier Nullable(String), '
    'interactionResources Tuple(databaseVersion String, sourceDatabase String), '
    'interactionTypeMiIdentifier Nullable(String), interactionTypeShortName Nullable(String), '
    f'participantDetectionMethodA {_DETECTION}, participantDetectionMethodB {_DETECTION}, '
    'pubmedId Nullable(String)))'
)


def test_interaction_by_target_view_lands_the_served_interaction():
    assert ', '.join(f'{n} {_bare(t)}' for n, t in columns(InteractionByTargetView)) == INTERACTION_SERVED


#: a transcript consequence as variant_transcript_consequences.sql unnested it, plus its position, appris, maneSelect,
#: approvedSymbol and biotype
TRANSCRIPT_CONSEQUENCE_SERVED = (
    'variantId String, idx UInt32, variantFunctionalConsequenceIds Array(String), aminoAcidChange Nullable(String), '
    'uniprotAccessions Array(String), isEnsemblCanonical Bool, codons Nullable(String), distanceFromFootprint UInt32, '
    "distanceFromTss Int32, appris Nullable(Enum8('P1' = 1, 'P2' = 2, 'P3' = 3, 'P4' = 4, 'P5' = 5, 'PM' = 6, "
    "'A1' = 7, 'A2' = 8, 'AM' = 9)), maneSelect Nullable(String), targetId String, impact String, "
    "lofteePrediction Nullable(Enum8('HC' = 1, 'LC' = 2)), consequenceScore Float32, transcriptIndex UInt32, "
    'approvedSymbol Nullable(String), biotype String, transcriptId String, '
    'variantFunctionalConsequenceLabels Array(LowCardinality(Nullable(String))), '
    'targetApprovedSymbol LowCardinality(Nullable(String))'
)


def test_transcript_consequence_by_variant_view_lands_one_consequence_per_row():
    landed = ', '.join(f'{n} {_bare(t)}' for n, t in columns(TranscriptConsequenceByVariantView))
    assert landed == TRANSCRIPT_CONSEQUENCE_SERVED


#: `proteinCodingCoords` as protein_coding_coords.sql served it (read off system.columns): groupArray strips
#: LowCardinality, and the CAST turned the landing Enum8 datasourceId back into a String
PROTEIN_CODING_COORDS = (
    'Array(Tuple(targetId String, uniprotAccessions Array(String), aminoAcidPosition Int32, '
    'alternateAminoAcid String, referenceAminoAcid String, variantFunctionalConsequenceIds Array(String), '
    'variantEffect Nullable(Float32), variantId String, diseases Array(String), '
    'datasources Array(Tuple(datasourceCount UInt32, datasourceId String, datasourceNiceName String)), '
    'therapeuticAreas Array(String)))'
)


@pytest.mark.parametrize(
    ('model', 'key'),
    [(CodingVariantByVariantView, 'variantId'), (CodingVariantByTargetView, 'targetId')],
    ids=['variant', 'target'],
)
def test_coding_variant_views_land_the_served_columns(model, key):
    landed = {n: _bare(t) for n, t in columns(model)}
    assert landed == {key: 'String', 'proteinCodingCoords': PROTEIN_CODING_COORDS}
    assert list(landed) == [key, 'proteinCodingCoords']


#: The small compute tables as their declarations serve them: the top-level columns as before, each item the output
#: row (or the fields served) in output order and types (David, 2026-11-24, decision 4). Against the scripts'
#: tables (system.columns): disease_hpo evidence keeps `qualifier`, aspect/evidenceType/resource are Enum8 (were
#: Nullable(String)/String), sex Nullable(Enum8) (Nullable(String)), bioCuration String (Nullable); mouse phenotypes
#: in output order (alphabetical), targetInModelEnsemblId String (Nullable); drug warnings with chemblIds first,
#: country String and id UInt32 (Nullable), warningType Enum8 (String); mechanism rows (mechanismOfAction, actionType,
#: references, targetName, targets, curation) (references last), actionType Enum8 and targetName String (Nullable),
#: curation Enum8 (String), references (source, ids, urls) ((ids, source, urls)); adverse events (name, count, logLR,
#: critval, meddraCode) ((count, critval, name, logLR, meddraCode)).
SMALL_COMPUTE_SERVED = {
    DiseasePhenotypeByDiseaseView: (
        'disease String, phenotypes Array(Tuple(disease String, phenotype String, evidence Array(Tuple('
        f'aspect {_enum8(HpoAspect)}, bioCuration String, diseaseFromSourceId String, diseaseFromSource String, '
        f'diseaseName String, evidenceType {_enum8(HpoEvidenceCode)}, frequency Nullable(String), '
        'modifiers Array(String), onset Array(String), qualifier Nullable(String), qualifierNot Bool, '
        f'references Array(String), sex Nullable({_enum8(HpoSex)}), resource {_enum8(HpoResource)}))))'
    ),
    MousePhenotypeByTargetView: (
        'targetFromSourceId String, mouse_phenotypes Array(Tuple(targetInModel String, targetInModelMgiId String, '
        'targetInModelEnsemblId String, targetFromSourceId String, modelPhenotypeId String, '
        'modelPhenotypeLabel String, biologicalModels Array(Tuple(allelicComposition String, '
        'geneticBackground String, id Nullable(String), literature Array(String))), '
        'modelPhenotypeClasses Array(Tuple(id String, label String))))'
    ),
    DrugWarningByDrugView: (
        'chemblId String, drugWarnings Array(Tuple(chemblIds Array(String), toxicityClass Nullable(String), '
        'country String, description Nullable(String), id UInt32, '
        'references Array(Tuple(id String, source String, url String)), '
        f'warningType {_enum8(ChemblWarningType)}, year Nullable(UInt16), efoTerm Nullable(String), '
        'efoId Nullable(String), efoIdForWarningClass Nullable(String)))'
    ),
    DrugMechanismOfActionByDrugView: (
        f'chemblId String, rows Array(Tuple(mechanismOfAction String, actionType {_enum8(ChemblActionType)}, '
        'references Array(Tuple(source String, ids Array(String), urls Array(String))), targetName String, '
        f'targets Array(String), curation {_enum8(MechanismCuration)}, '
        'targetSymbols Array(LowCardinality(Nullable(String))))), '
        f'uniqueTargetTypes Array({_enum8(ChemblTargetType)}), uniqueActionTypes Array({_enum8(ChemblActionType)}), '
        'uniqueTargetIds Array(String)'
    ),
    PharmacovigilanceByDrugView: (
        'chembl_id String, adverse_events Array(Tuple(name String, count UInt32, logLR Float64, critval Float64, '
        'meddraCode String)), criticalValue Float64'
    ),
}


@pytest.mark.parametrize('model', list(SMALL_COMPUTE_SERVED), ids=lambda m: m.dataset_name)
def test_small_compute_views_land_the_served_columns(model):
    landed = ', '.join(f'{n} {_bare(t)}' for n, t in columns(model))
    assert landed == SMALL_COMPUTE_SERVED[model]


_STRAND = "Enum8('-1' = -1, '0' = 0, '1' = 1)"
#: the served tables of the target group as targets.sql, transcript.sql and target_prioritisation.sql built them
#: (read off system.columns): no LowCardinality survives groupArray, transcript flags are Nullable(String);
#: targets_by_region.target is Tuple(id String) (David, 2026-11-24); biotype is the transcript's Enum8
TARGET_GROUP_SERVED = {
    TargetByRegionView: (f'chromosome {_enum8(Chromosome)}, start UInt32, end UInt32, target Tuple(id String)'),
    TranscriptView: (
        f'targetId String, transcripts Array(Tuple(transcriptId String, biotype {_enum8(TranscriptBiotype)}, '
        'proteinId Nullable(String), uniprotSwissprotIds Array(String), uniprotTremblIds Array(String), '
        'uniprotIsoformIds Array(String), '
        'alphafoldIds Array(String), dbXrefs Array(Tuple(id String, source String)), isEnsemblCanonical Bool, '
        f'chromosome {_enum8(Chromosome)}, start UInt32, end UInt32, strand {_STRAND}, '
        'transcriptionStartSite UInt32, flags Array(Tuple(label Nullable(String), value Nullable(String))), '
        f'exons Array(Tuple(exonId String, chromosome {_enum8(Chromosome)}, start UInt32, end UInt32, '
        f'strand {_STRAND}))))'
    ),
    TargetPrioritisationView: 'targetId String, items Array(Tuple(key String, value String))',
}


@pytest.mark.parametrize('model', list(TARGET_GROUP_SERVED), ids=lambda m: m.dataset_name)
def test_target_group_views_land_the_served_columns(model):
    assert ', '.join(f'{n} {_bare(t)}' for n, t in columns(model)) == TARGET_GROUP_SERVED[model]


def test_target_view_lands_target_then_the_id_lists():
    """`targets`: the target columns as before, then the two lists targets.sql joined on."""
    landed = [(n, _bare(t)) for n, t in columns(TargetView)]
    assert landed[-2:] == [('credibleSetIds', 'Array(String)'), ('pharmacogenomicsIds', 'Array(UInt64)')]
    assert [n for n, _ in landed[: len(dataset_spec(Target).fields)]] == [f.name for f in dataset_spec(Target).fields]
    assert len(landed) == 31


@pytest.mark.parametrize(
    ('view', 'output', 'lists'),
    [
        (
            StudyView,
            Study,
            [
                ('credibleSetIds', 'Array(String)'),
                ('targetApprovedSymbol', 'LowCardinality(Nullable(String))'),
                ('biosampleName', 'LowCardinality(Nullable(String))'),
                ('biosampleDescription', 'LowCardinality(Nullable(String))'),
                ('diseaseNames', 'Array(LowCardinality(Nullable(String)))'),
            ],
        ),
        (
            VariantView,
            Variant,
            [
                ('credibleSetIds', 'Array(String)'),
                ('pharmacogenomicsIds', 'Array(UInt64)'),
                ('mostSevereConsequenceLabel', 'LowCardinality(Nullable(String))'),
            ],
        ),
    ],
    ids=['studies', 'variants'],
)
def test_genetics_b_views_land_the_output_then_the_id_lists(view, output, lists):
    """`studies` and `variants`: the output's landing columns, then the lists studies.sql and variants.sql joined
    on, then their labels; `studies` without `credible_sets_by_study.studyId` (David,
    2026-11-25), `variants` without its transcript consequences. The output's columns take the view's
    `low_cardinality`."""
    landed = [(n, _bare(t)) for n, t in columns(view)]
    low = view.clickhouse.low_cardinality
    fields = [f for f in dataset_spec(output).fields if f.name in view.model_fields]
    base = [(f.name, _bare(clickhouse_ddl._type(f.node, False, f.name, low))) for f in fields]
    assert landed == [*base, *lists]
    if view is VariantView:
        assert [f.name for f in dataset_spec(output).fields if f.name not in view.model_fields] == [
            'transcriptConsequences'
        ]


#: the served l2g_predictions as l2g_predictions.sql built it (design "Served DDL", read off system.columns): groupArray
#: stripped LowCardinality from features.name, which stays String
GENETICS_A_SERVED = {
    L2gPredictionByCredibleSetView: (
        'credibleSetId String, l2g_predictions Array(Tuple(credibleSetId String, geneId String, score Float64, '
        'features Array(Tuple(name String, value Float32, shapValue Float32)), shapBaseValue Float32))'
    ),
}


@pytest.mark.parametrize('model', list(GENETICS_A_SERVED), ids=lambda m: m.dataset_name)
def test_genetics_a_views_land_the_served_columns(model):
    assert ', '.join(f'{n} {_bare(t)}' for n, t in columns(model)) == GENETICS_A_SERVED[model]


_LC = 'LowCardinality(Nullable(String))'
#: one colocalisation per row; the other credible set's labels nullable, rightStudyType and chromosome Enum8
COLOCALISATION_SERVED = (
    'credibleSetId String, idx UInt32, otherCredibleSetId String, '
    f'rightStudyType {_enum8(StudyType)}, chromosome {_enum8(Chromosome)}, '
    'colocalisationMethod LowCardinality(String), numberColocalisingVariants UInt32, h3 Float64, h4 Float64, '
    'clpp Float64, betaRatioSignAverage Nullable(Float64), studyId Nullable(String), isTransQtl Nullable(UInt8), '
    f'leadVariantId Nullable(String), leadChromosome Nullable({_enum8(Chromosome)}), leadPosition Nullable(UInt32), '
    'pValueMantissa Nullable(Float32), pValueExponent Nullable(Int32), '
    + ', '.join(
        f'{c} {_LC}'
        for c in (
            'projectId',
            'traitFromSource',
            'publicationFirstAuthor',
            'condition',
            'targetId',
            'biosampleId',
            'targetApprovedSymbol',
            'biosampleName',
            'biosampleDescription',
            'leadReferenceAllele',
            'leadAlternateAllele',
        )
    )
)


def test_colocalisation_lands_one_colocalisation_per_row():
    assert ', '.join(f'{n} {_bare(t)}' for n, t in columns(ColocalisationByCredibleSetView)) == COLOCALISATION_SERVED


def test_the_zstd_columns_take_the_codec_in_the_table_only():
    """The landing Log table keeps the default codec; the served MergeTree compresses the `zstd` columns."""
    model = ColocalisationByCredibleSetView
    assert model.clickhouse is not None
    sql = load_sql(model)
    create = next(s for s in sql.build if s.startswith('CREATE TABLE'))
    coded = {name for name, t in columns(model) if f'`{name}` {render(t)} {clickhouse_ddl.ZSTD_CODEC}' in create}
    assert coded == model.clickhouse.zstd
    assert 'CODEC' not in sql.create[1]


def test_zstd_needs_columns_of_the_view(monkeypatch):
    model = ColocalisationByCredibleSetView
    monkeypatch.setattr(model, 'clickhouse', Serving(engine='mergetree', order_by=('idx',), zstd=frozenset({'nope'})))

    with pytest.raises(ValueError, match=r"zstd columns \['nope'\]"):
        columns(model)


_CHR, _ST, _FMM = _enum8(Chromosome), _enum8(StudyType), _enum8(FineMappingMethod)
_LEAD_STATS = 'pValueMantissa Nullable(Float32), pValueExponent Nullable(Int32), beta Nullable(Float64)'
_TOP_L2G = (
    'topL2GGeneId Nullable(String), topL2GApprovedSymbol LowCardinality(Nullable(String)), '
    'topL2GScore Nullable(Float64)'
)
_DISEASES = 'Array(Tuple(id LowCardinality(String), name LowCardinality(String)))'
#: the served credible_sets, credible_sets_locus and read models as credible_sets.sql and the three read-model
#: scripts built them (design "Served DDL", read off system.columns): isTransQtl UInt8 (has()); any() stripped
#: LowCardinality from variant_credible_sets.condition; the LEFT JOIN defaults keep target_credible_sets.biosampleName
#: non-null and variant_credible_sets.biosampleName nullable. Both qualityControls are their outputs' Enum8s.
GENETICS_C_SERVED = {
    CredibleSetView: (
        f'credibleSetId String, studyId String, studyType {_ST}, chromosome {_CHR}, leadVariantId String, '
        'leadPosition UInt32, leadPValueMantissa Nullable(Float32), leadPValueExponent Nullable(Int32), '
        'leadBeta Nullable(Float64), leadStandardError Nullable(Float64), '
        'leadEffectAlleleFrequency Nullable(Float32), leadSampleSize Nullable(UInt32), locusStart UInt32, '
        f'locusEnd UInt32, locusSize UInt32, fineMappingMethod {_FMM}, logBayesFactor Nullable(Float64), '
        'confidence UInt8, purityMeanR2 Nullable(Float64), purityMinR2 Nullable(Float64), '
        f'qualityControls Array({_enum8(CredibleSetQualityControl)}), isTransQtl UInt8'
    ),
    CredibleSetLocusView: (
        'credibleSetId String, locus Array(Tuple(variantId String, posteriorProbability Float32, '
        'logBayesFactor Nullable(Float32), pValueMantissa Nullable(Float32), pValueExponent Nullable(Int32), '
        'effectAlleleFrequency Nullable(Float32), sampleSize Nullable(UInt32), reportedBeta Nullable(Float64), '
        'reportedStandardError Nullable(Float64), r2Overall Nullable(Float32), conditionalBeta Nullable(Float32), '
        'conditionalStandardError Nullable(Float32), rescaledAbsBeta Nullable(Float32), '
        'rescaledStandardError Nullable(Float32), rescaledDirection Nullable(Int8), '
        f'qualityControls Array({_enum8(VariantQualityControl)})))'
    ),
    StudyCredibleSetView: (
        f'studyId String, credibleSetId String, leadVariantId String, leadChromosome {_CHR}, leadPosition UInt32, '
        f'leadReferenceAllele String, leadAlternateAllele String, {_LEAD_STATS}, fineMappingMethod {_FMM}, '
        f'confidence UInt8, locusSize UInt32, {_TOP_L2G}'
    ),
    TargetCredibleSetView: (
        f'targetId String, credibleSetId String, {_LEAD_STATS}, fineMappingMethod {_FMM}, confidence UInt8, '
        f'isTransQtl UInt8, leadVariantId String, leadChromosome {_CHR}, leadPosition UInt32, '
        f'leadReferenceAllele String, leadAlternateAllele String, studyId String, studyType {_ST}, '
        'condition LowCardinality(Nullable(String)), biosampleId Nullable(String), '
        'biosampleName LowCardinality(String), locusSize UInt32'
    ),
    VariantCredibleSetView: (
        f'studyType {_ST}, variantId String, credibleSetId String, posteriorProbability Float32, locusSize UInt32, '
        f'{_LEAD_STATS}, fineMappingMethod {_FMM}, confidence UInt8, isTransQtl UInt8, leadVariantId String, '
        f'leadChromosome {_CHR}, leadPosition UInt32, leadReferenceAllele String, leadAlternateAllele String, '
        'studyId String, condition Nullable(String), studyTargetId Nullable(String), '
        'studyTargetApprovedSymbol LowCardinality(Nullable(String)), biosampleId Nullable(String), '
        'biosampleName LowCardinality(Nullable(String)), traitFromSource LowCardinality(String), '
        f'diseases {_DISEASES}, diseaseTherapeuticAreas {_DISEASES}, {_TOP_L2G}'
    ),
}


@pytest.mark.parametrize('model', list(GENETICS_C_SERVED), ids=lambda m: m.dataset_name)
def test_genetics_c_views_land_the_served_columns(model):
    assert ', '.join(f'{n} {_bare(t)}' for n, t in columns(model)) == GENETICS_C_SERVED[model]


# served tables

class Keyed(DatasetModel):
    dataset_name = 'keyed_view'
    dataset_title = 'Keyed'
    dataset_description = 'Keyed.'
    example = {}
    clickhouse = Serving(engine='rocksdb')

    id: Annotated[str, PrimaryKey()]
    name: str


class Ordered(DatasetModel):
    dataset_name = 'ordered_view'
    dataset_title = 'Ordered'
    dataset_description = 'Ordered.'
    example = {}
    clickhouse = Serving(engine='mergetree', order_by=('target', 'id'))

    id: str
    target: str | None
    score: float


class TwoKeys(DatasetModel):
    dataset_name = 'two_keys_view'
    dataset_title = 'Two keys'
    dataset_description = 'Two keys.'
    example = {}
    clickhouse = Serving(engine='rocksdb')

    a: Annotated[str, PrimaryKey()]
    b: Annotated[str, PrimaryKey()]


def test_rocksdb_table_keys_on_the_primary_key_and_fills_it_by_hash_bucket():
    assert ROCKSDB_BUCKETS == 16
    assert load_sql(Keyed).build[:-1] == (
        'DROP TABLE IF EXISTS `keyed_view` SYNC',
        'CREATE TABLE `keyed_view` (`id` String, `name` String) ENGINE = EmbeddedRocksDB() PRIMARY KEY `id`',
        *(
            f'INSERT INTO `keyed_view` SELECT `id`, `name` FROM `keyed_view_log` WHERE cityHash64(`id`) % 16 = {i}'  # noqa: S608
            for i in range(16)
        ),
    )


def test_rocksdb_needs_one_primary_key_column():
    with pytest.raises(ValueError, match=r"two_keys_view: rocksdb needs one PrimaryKey column, found \('a', 'b'\)"):
        load_sql(TwoKeys)


def test_mergetree_nullable_order_by_allows_nullable_key_and_is_optimised():
    assert load_sql(Ordered).build[:-1] == (
        'DROP TABLE IF EXISTS `ordered_view` SYNC',
        (
            'CREATE TABLE `ordered_view` (`id` String, `target` Nullable(String), `score` Float64) '
            'ENGINE = MergeTree() ORDER BY (`target`, `id`) SETTINGS allow_nullable_key = 1'
        ),
        'INSERT INTO `ordered_view` SELECT `id`, `target`, `score` FROM `ordered_view_log`',
        'OPTIMIZE TABLE `ordered_view` FINAL',
    )


def test_a_projection_is_added_before_the_insert_and_its_nullable_key_allowed(monkeypatch):
    serving = Serving(engine='mergetree', order_by=('score', 'id'), projections=(('by_target', ('target', 'score')),))
    monkeypatch.setattr(Ordered, 'clickhouse', serving)
    assert load_sql(Ordered).build[1:4] == (
        (
            'CREATE TABLE `ordered_view` (`id` String, `target` Nullable(String), `score` Float64) '
            'ENGINE = MergeTree() ORDER BY (`score`, `id`) SETTINGS allow_nullable_key = 1'
        ),
        'ALTER TABLE `ordered_view` ADD PROJECTION `by_target` (SELECT * ORDER BY (`target`, `score`))',
        'INSERT INTO `ordered_view` SELECT `id`, `target`, `score` FROM `ordered_view_log`',
    )


def test_mergetree_without_a_nullable_order_by_has_no_settings(monkeypatch):
    monkeypatch.setattr(Ordered, 'clickhouse', Serving(engine='mergetree', order_by=('score', 'id')))
    assert load_sql(Ordered).build[1].endswith('ENGINE = MergeTree() ORDER BY (`score`, `id`)')


def test_a_model_without_serving_has_no_load():
    with pytest.raises(ValueError, match='quoted is not a served view'):
        load_sql(Quoted)


def test_a_rocksdb_load_checks_its_key_and_counts_nothing():
    sql = load_sql(Keyed)
    assert sql == LoadSql(
        landing='keyed_view_log',
        create=('DROP TABLE IF EXISTS `keyed_view_log` SYNC', landing_ddl(Keyed)),
        checks=(
            "SELECT throwIf(count() != uniqExact(tuple(`id`)), 'duplicate id in keyed_view') FROM `keyed_view_log`",
        ),
        build=sql.build,
        count=None,
    )
    assert sql.build[-1] == 'DROP TABLE `keyed_view_log` SYNC'
    assert not any('DICTIONARY' in statement for statement in sql.build)


def test_a_mergetree_load_checks_nothing_and_counts_the_table():
    sql = load_sql(Ordered)
    assert (sql.checks, sql.count) == ((), 'SELECT count() FROM `ordered_view`')
    assert sql.build[-1] == 'DROP TABLE `ordered_view_log` SYNC'


class KeyedOrdered(DatasetModel):
    dataset_name = 'keyed_ordered_view'
    dataset_title = 'Keyed ordered'
    dataset_description = 'Keyed ordered.'
    example = {}
    clickhouse = Serving(engine='mergetree', order_by=('score',))

    id: Annotated[str, PrimaryKey()]
    score: float


def test_a_mergetree_load_with_a_primary_key_checks_it_repeats_nowhere():
    """MergeTree keeps every copy of a repeated key, so the landing table is checked as for RocksDB."""
    check = (
        "SELECT throwIf(count() != uniqExact(tuple(`id`)), 'duplicate id in keyed_ordered_view') "
        'FROM `keyed_ordered_view_log`'
    )
    assert load_sql(KeyedOrdered).checks == (check,)


def test_landing_ddl_is_a_log_table_of_the_columns():
    assert landing_ddl(Ordered) == (
        'CREATE TABLE IF NOT EXISTS `ordered_view_log` (`id` String, `target` Nullable(String), `score` Float64) '
        'ENGINE = Log'
    )


def _run(client, statements) -> None:
    for statement in statements:
        client.command(statement)


def test_a_rebuild_keeps_one_copy_of_the_rows(clickhouse_database):
    client = clickhouse_database
    sql = load_sql(Ordered)
    for _ in range(2):
        _run(client, sql.create)
        client.command("INSERT INTO ordered_view_log VALUES ('a', 't1', 1), ('b', NULL, 2)")
        _run(client, sql.build)
    assert client.command(sql.count) == 2


def test_a_rebuild_reads_the_rebuilt_table(clickhouse_database):
    client = clickhouse_database
    sql = load_sql(Keyed)
    for name in ('nx', 'ny'):
        _run(client, sql.create)
        client.insert('keyed_view_log', [['x', name]])
        _run(client, sql.build)
        assert client.command("SELECT name FROM keyed_view WHERE id = 'x'") == name
    assert client.command('EXISTS TABLE keyed_view_log') == 0


def test_fixture_rows_give_keys_unique_ids_and_other_ids_the_first_few(clickhouse_database):
    """A RocksDB key takes id-0, id-1, ...; an `id` column that is not the key cycles through id-0 to id-2."""
    client = clickhouse_database
    for model in (Keyed, Ordered):
        sql = load_sql(model)
        _run(client, [*sql.create, fixture_sql(model, 5), *sql.build])
    assert client.query('SELECT id FROM keyed_view ORDER BY id').result_rows == [(f'id-{i}',) for i in range(5)]
    assert client.query('SELECT DISTINCT id FROM ordered_view ORDER BY id').result_rows == [
        ('id-0',),
        ('id-1',),
        ('id-2',),
    ]
    assert client.command("SELECT name != '' FROM keyed_view WHERE id = 'id-0'") == 1


@pytest.mark.parametrize('product', ['platform', 'ppp'])
def test_create_sql_builds_every_served_view(clickhouse_database, product):
    """The test bed the API's contract tests load: every served view of the product, with rows, and id-0 in each
    keyed one."""
    client = clickhouse_database
    _run(client, create_sql(product, 3))
    views = served_views(product)
    names = client.query('SELECT name FROM system.tables WHERE database = currentDatabase()').result_rows
    tables = {name for (name,) in names}
    assert tables == set(views)
    assert client.command("SELECT count() FROM target_view WHERE id = 'id-0'") == 1


def test_pos_ddl_indices_prints_each_index_mappings(monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['pos-ddl', '--indices', '--product', 'platform'])
    clickhouse_ddl.main()
    indices = json.loads(capsys.readouterr().out)
    assert 'downloads' in indices
    assert all('mappings' in body or 'settings' in body for body in indices.values())
