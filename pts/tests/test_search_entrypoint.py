"""End-to-end test for the search transformer against a miniature release on disk."""

from pathlib import Path

import polars as pl
from ot_datamodels.search.documents import SearchDisease, SearchDrug, SearchStudy, SearchTarget, SearchVariant

import pts.transformers.search as search_module
from pts.schemas.dataset.validate import validate_dataset
from pts.task_outputs import OutputValidation
from pts.transformers.search import search
from pts.transformers.search.helpers import LIST_STR
from tests.credible_set_fixtures import published_credible_set

LABELLED = pl.List(pl.Struct({'label': pl.String, 'source': pl.String}))
IDENTIFIED = pl.List(pl.Struct({'id': pl.String, 'source': pl.String}))
XREFS = pl.List(pl.Struct({'source': pl.String, 'ids': LIST_STR}))
CONSEQUENCES = pl.List(
    pl.Struct({'targetId': pl.String, 'consequenceScore': pl.Float32, 'distanceFromFootprint': pl.Int64})
)
SYNONYM_STRUCT = pl.Struct({
    'hasExactSynonym': LIST_STR,
    'hasRelatedSynonym': LIST_STR,
    'hasNarrowSynonym': LIST_STR,
    'hasBroadSynonym': LIST_STR,
})

RELEASE_COLUMNS = [
    'id',
    'name',
    'description',
    'entity',
    'category',
    'keywords',
    'prefixes',
    'ngrams',
    'terms',
    'terms25',
    'terms5',
    'multiplier',
]


def _write(root: Path, name: str, frame: pl.DataFrame) -> str:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(directory / '00000000.parquet')
    return str(directory)


def _build_release(root: Path) -> dict[str, str]:
    paths = {}
    paths['disease'] = _write(
        root,
        'disease',
        pl.DataFrame(
            [{'id': 'D1', 'name': 'asthma', 'description': 'd', 'synonyms': None, 'therapeuticAreas': []}],
            schema={
                'id': pl.String,
                'name': pl.String,
                'description': pl.String,
                'synonyms': SYNONYM_STRUCT,
                'therapeuticAreas': LIST_STR,
            },
        ),
    )
    paths['target'] = _write(
        root,
        'target',
        pl.DataFrame(
            [
                {
                    'id': 'T1',
                    'approvedSymbol': 'EGFR',
                    'approvedName': 'receptor',
                    'biotype': 'protein_coding',
                    'synonyms': [],
                    'proteinIds': [],
                    'dbXrefs': [],
                }
            ],
            schema={
                'id': pl.String,
                'approvedSymbol': pl.String,
                'approvedName': pl.String,
                'biotype': pl.String,
                'synonyms': LABELLED,
                'proteinIds': IDENTIFIED,
                'dbXrefs': IDENTIFIED,
            },
        ),
    )
    paths['drug'] = _write(
        root,
        'drug_molecule',
        pl.DataFrame(
            [
                {
                    'id': 'CH1',
                    'name': 'aspirin',
                    'description': 'x',
                    'drugType': 'Small molecule',
                    'synonyms': [],
                    'tradeNames': [],
                    'crossReferences': [],
                    'childChemblIds': [],
                }
            ],
            schema={
                'id': pl.String,
                'name': pl.String,
                'description': pl.String,
                'drugType': pl.String,
                'synonyms': LABELLED,
                'tradeNames': LABELLED,
                'crossReferences': XREFS,
                'childChemblIds': LIST_STR,
            },
        ),
    )
    paths['mechanism'] = _write(
        root,
        'drug_mechanism_of_action',
        pl.DataFrame(
            [
                {
                    'chemblIds': ['CH1'],
                    'mechanismOfAction': 'COX',
                    'references': None,
                    'targetName': 'n',
                    'targets': [],
                    'actionType': 'INHIBITOR',
                    'targetType': 'protein',
                }
            ],
            schema={
                'chemblIds': LIST_STR,
                'mechanismOfAction': pl.String,
                'references': LIST_STR,
                'targetName': pl.String,
                'targets': LIST_STR,
                'actionType': pl.String,
                'targetType': pl.String,
            },
        ),
    )
    paths['indication'] = _write(
        root,
        'clinical_indication',
        pl.DataFrame(
            [{'clinicalReportIds': ['nct01'], 'drugId': 'CH1', 'diseaseId': 'D1'}],
            schema={'clinicalReportIds': LIST_STR, 'drugId': pl.String, 'diseaseId': pl.String},
        ),
    )
    paths['association'] = _write(
        root,
        'association_overall_indirect',
        pl.DataFrame([{'diseaseId': 'D1', 'targetId': 'T1', 'associationScore': 0.8}]),
    )
    paths['evidence'] = str(root / 'evidence_*')
    _write(root, 'evidence_a', pl.DataFrame([{'drugId': 'CH1', 'targetId': 'T1', 'diseaseId': 'D1'}]))
    _write(root, 'evidence_b', pl.DataFrame([{'targetId': 'T1', 'diseaseId': 'D1'}]))
    paths['disease_hpo'] = _write(root, 'disease_phenotype', pl.DataFrame([{'disease': 'D1', 'phenotype': 'HP1'}]))
    paths['hpo'] = _write(root, 'disease_hpo', pl.DataFrame([{'id': 'HP1', 'name': 'wheeze'}]))
    paths['studies'] = _write(
        root,
        'study',
        pl.DataFrame(
            [
                {
                    'studyId': 'S1',
                    'traitFromSource': 't',
                    'pubmedId': 'PM1',
                    'publicationFirstAuthor': 'Smith',
                    'diseaseIds': ['D1'],
                    'nSamples': 10,
                    'geneId': 'T1',
                }
            ],
            schema={
                'studyId': pl.String,
                'traitFromSource': pl.String,
                'pubmedId': pl.String,
                'publicationFirstAuthor': pl.String,
                'diseaseIds': LIST_STR,
                'nSamples': pl.Int32,
                'geneId': pl.String,
            },
        ),
    )
    paths['variants'] = _write(
        root,
        'variant',
        pl.DataFrame(
            [
                {
                    'variantId': '1_100_A_G',
                    'rsIds': ['rs1'],
                    'hgvsId': 'h',
                    'dbXrefs': [],
                    'chromosome': '1',
                    'position': 100,
                    'transcriptConsequences': [{'targetId': 'T1', 'consequenceScore': 1.0, 'distanceFromFootprint': 5}],
                }
            ],
            schema={
                'variantId': pl.String,
                'rsIds': LIST_STR,
                'hgvsId': pl.String,
                'dbXrefs': IDENTIFIED,
                'chromosome': pl.String,
                'position': pl.Int32,
                'transcriptConsequences': CONSEQUENCES,
            },
        ),
    )
    paths['credible_sets'] = _write(root, 'credible_set', published_credible_set({'id': 'cs1', 'studyId': 'S1'}))
    return paths


def test_search_writes_all_five_views_with_the_release_schema(tmp_path: Path) -> None:
    source = _build_release(tmp_path / 'output')
    destination = {
        name: str(tmp_path / 'view' / f'search_{name}')
        for name in ('diseases', 'targets', 'drugs', 'variants', 'studies')
    }

    search(source, destination, None, None)

    for path in destination.values():
        frame = pl.read_ndjson(Path(path) / '*.json')
        assert [c for c in RELEASE_COLUMNS if c in frame.columns] == frame.columns  # nulls are dropped
        assert frame.schema.get('multiplier', pl.Float64) == pl.Float64
        assert frame.height == 1


def test_search_declares_and_satisfies_the_search_models(tmp_path: Path) -> None:
    destination = {
        name: str(tmp_path / 'search' / f'search_{name}')
        for name in ('diseases', 'targets', 'drugs', 'variants', 'studies')
    }
    models = {
        'diseases': SearchDisease,
        'targets': SearchTarget,
        'drugs': SearchDrug,
        'variants': SearchVariant,
        'studies': SearchStudy,
    }

    search(_build_release(tmp_path / 'output'), destination, None, None)

    assert OutputValidation.of(search, search_module).outputs == models
    for name, model in models.items():
        validate_dataset(model, destination[name])


def test_search_completes_when_no_evidence_dataset_carries_a_drug_id(tmp_path: Path) -> None:
    """`scan_datasets` unions the evidence datasets with `how='diagonal_relaxed'`, so `drugId`
    survives only if at least one of them carries it. A future release whose evidence datasets
    carry no drug evidence at all must not raise `ColumnNotFoundError` -- it should still
    complete and yield empty drug associations."""
    root = tmp_path / 'output'
    source = _build_release(root)
    for name in ('evidence_a', 'evidence_b'):
        pl.DataFrame([{'targetId': 'T1', 'diseaseId': 'D1'}]).write_parquet(root / name / '00000000.parquet')

    destination = {
        name: str(tmp_path / 'view' / f'search_{name}')
        for name in ('diseases', 'targets', 'drugs', 'variants', 'studies')
    }

    search(source, destination, None, None)

    for path in destination.values():
        frame = pl.read_ndjson(Path(path) / '*.json')
        assert [c for c in RELEASE_COLUMNS if c in frame.columns] == frame.columns  # nulls are dropped
        assert frame.height == 1


def test_search_writes_no_empty_string_for_a_target_with_no_name_or_biotype(tmp_path: Path) -> None:
    """The target dataset writes `''` for a missing approved name or biotype (1,357 and 1,019 targets on 26.12)."""
    root = tmp_path / 'output'
    source = _build_release(root)
    target = pl.read_parquet(root / 'target' / '00000000.parquet')
    target.with_columns(pl.lit('').alias('approvedName'), pl.lit('').alias('biotype')).write_parquet(
        root / 'target' / '00000000.parquet'
    )
    destination = {
        name: str(tmp_path / 'search' / f'search_{name}')
        for name in ('diseases', 'targets', 'drugs', 'variants', 'studies')
    }

    search(source, destination, None, None)

    targets = pl.read_ndjson(Path(destination['targets']) / '*.json')
    assert 'description' not in targets.columns  # null, dropped by the writer
    assert targets['category'].to_list() == [[]]
    assert targets['keywords'].to_list() == [['EGFR', 'T1']]
    diseases = pl.read_ndjson(Path(destination['diseases']) / '*.json')
    assert '' not in diseases['terms'][0].to_list()
    validate_dataset(SearchTarget, destination['targets'])
    validate_dataset(SearchDisease, destination['diseases'])


def test_search_emits_one_document_per_source_entity(tmp_path: Path) -> None:
    """The invariant that holds on the real release: 45,896 / 78,733 / 19,170 / 8,173,485 /
    4,074,292 documents for the same number of source rows."""
    source = _build_release(tmp_path / 'output')
    destination = {
        name: str(tmp_path / 'view' / f'search_{name}')
        for name in ('diseases', 'targets', 'drugs', 'variants', 'studies')
    }

    search(source, destination, None, None)

    expected = {'diseases': 'D1', 'targets': 'T1', 'drugs': 'CH1', 'variants': '1_100_A_G', 'studies': 'S1'}
    for name, identifier in expected.items():
        frame = pl.read_ndjson(Path(destination[name]) / '*.json')
        assert frame['id'].to_list() == [identifier]


def test_search_indexes_the_mechanism_of_a_drug_with_only_an_electronic_one(tmp_path: Path) -> None:
    """CH2 has no ChEMBL mechanism; its electronic mechanism text is indexed like a manual one."""
    root = tmp_path / 'output'
    source = _build_release(root)
    drug = pl.read_parquet(Path(source['drug']) / '00000000.parquet')
    both = pl.concat([drug, drug.with_columns(id=pl.lit('CH2'), name=pl.lit('newdrug'))])
    both.write_parquet(Path(source['drug']) / '00000000.parquet')
    mechanism = pl.DataFrame(
        [
            {
                'chemblIds': ['CH1'],
                'mechanismOfAction': 'COX',
                'references': None,
                'targetName': 'n',
                'targets': [],
                'actionType': 'INHIBITOR',
                'targetType': 'protein',
                'curation': 'manual',
            },
            {
                'chemblIds': ['CH2'],
                'mechanismOfAction': 'Zorbase inhibitor',
                'references': None,
                'targetName': 'n',
                'targets': [],
                'actionType': 'INHIBITOR',
                'targetType': 'protein',
                'curation': 'electronic',
            },
        ],
        schema={
            'chemblIds': LIST_STR,
            'mechanismOfAction': pl.String,
            'references': LIST_STR,
            'targetName': pl.String,
            'targets': LIST_STR,
            'actionType': pl.String,
            'targetType': pl.String,
            'curation': pl.String,
        },
    )
    mechanism.write_parquet(Path(source['mechanism']) / '00000000.parquet')
    destination = {
        name: str(tmp_path / 'view' / f'search_{name}')
        for name in ('diseases', 'targets', 'drugs', 'variants', 'studies')
    }

    search(source, destination, None, None)

    drugs = pl.read_ndjson(Path(destination['drugs']) / '*.json')
    assert sorted(drugs['id'].to_list()) == ['CH1', 'CH2']
    prefixes = dict(zip(drugs['id'].to_list(), drugs['prefixes'].to_list(), strict=True))
    assert any('zorbase' in p.lower() for p in prefixes['CH2'])
    assert not any('zorbase' in p.lower() for p in prefixes['CH1'])
