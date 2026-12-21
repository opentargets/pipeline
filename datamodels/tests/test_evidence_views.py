"""The per-source evidence views and the clinical splits: names, products, columns, nullability and serving."""

import dataclasses

import pytest

from ot_datamodels import DatasetModel
from ot_datamodels.base import Label
from ot_datamodels.discovery import VIEWS_PACKAGE, discover_datasets
from ot_datamodels.outputs.disease import Disease
from ot_datamodels.outputs.drug_molecule import DrugMolecule
from ot_datamodels.outputs.go import Go
from ot_datamodels.outputs.so import So
from ot_datamodels.outputs.study import Study
from ot_datamodels.outputs.target import Target
from ot_datamodels.outputs.variant import Variant
from ot_datamodels.spec import dataset_spec, walk
from ot_datamodels.views import evidence_views
from ot_datamodels.views.clinical_indication_by_disease_view import ClinicalIndicationByDiseaseView
from ot_datamodels.views.clinical_indication_by_drug_view import ClinicalIndicationByDrugView
from ot_datamodels.views.clinical_target_by_target_view import ClinicalTargetByTargetView
from ot_datamodels.views.credible_set_view import CredibleSetView
from ot_datamodels.views.drug_mechanism_of_action_by_drug_view import DrugMechanismOfActionByDrugView
from ot_datamodels.views.evidence_views import EVIDENCE_VIEWS

OUTPUTS = discover_datasets()
EVIDENCE = {name: model for name, model in OUTPUTS.items() if name.startswith('evidence_')}
BY_NAME = {m.dataset_name: m for m in EVIDENCE_VIEWS}

#: the clinical splits: view -> (output, its columns, the column its rows are non-null in, sort key, the labels)
SPLITS = {
    'clinical_indication_by_drug_view': (
        'clinical_indication',
        ['id', 'drugId', 'diseaseId', 'maxClinicalStage', 'clinicalReportIds'],
        'drugId',
        ('drugId', 'id'),
        ['drugName', 'diseaseName'],
    ),
    'clinical_indication_by_disease_view': (
        'clinical_indication',
        ['id', 'drugId', 'diseaseId', 'maxClinicalStage', 'clinicalReportIds'],
        'diseaseId',
        ('diseaseId', 'id'),
        ['drugName', 'diseaseName'],
    ),
    'clinical_target_by_target_view': (
        'clinical_target',
        ['id', 'drugId', 'targetId', 'diseases', 'maxClinicalStage', 'clinicalReportIds'],
        'targetId',
        ('targetId', 'id'),
        ['drugName'],
    ),
}
SPLIT_VIEWS: dict[str, type[DatasetModel]] = {
    'clinical_indication_by_drug_view': ClinicalIndicationByDrugView,
    'clinical_indication_by_disease_view': ClinicalIndicationByDiseaseView,
    'clinical_target_by_target_view': ClinicalTargetByTargetView,
}

SOURCES = (
    'cancer_biomarkers', 'cancer_gene_census', 'clingen', 'clinical_precedence', 'crispr', 'crispr_screen', 'encore',
    'europepmc', 'eva', 'eva_somatic', 'expression_atlas', 'gene2phenotype', 'gene_burden', 'genomics_england',
    'gwas_credible_sets', 'impc', 'intogen', 'orphanet', 'ot_crispr', 'ot_crispr_validation', 'reactome',
    'uniprot_literature', 'uniprot_variants',
)  # fmt: skip
VARIANT_SOURCES = ('eva', 'eva_somatic', 'uniprot_variants')
PPP_ONLY = ('encore', 'ot_crispr', 'ot_crispr_validation')

#: the labels after every view's output columns: column -> (output, field)
LABELS = {'diseaseName': (Disease, 'name'), 'targetApprovedSymbol': (Target, 'approvedSymbol')}
#: the sources with a drug, labelled after LABELS
DRUG_SOURCES = ('cancer_biomarkers', 'clinical_precedence')
DRUG_LABELS = {'drugName': (DrugMolecule, 'name')}
#: the sources with a variant consequence, labelled after LABELS and the drug
CONSEQUENCE_SOURCES = ('eva', 'eva_somatic', 'gene2phenotype', 'orphanet')
CONSEQUENCE_LABELS = {'variantFunctionalConsequenceLabel': (So, 'label')}
#: the drug response labels of cancer_biomarkers, after LABELS
DRUG_RESPONSE_LABELS = {'drugResponseDiseaseName': (Disease, 'name'), 'drugResponseGoLabel': (Go, 'label')}
#: labels inside list elements, by path
LIST_LABELS = {
    'cancer_gene_census': {'mutatedSamples[]/functionalConsequenceLabel': (So, 'label')},
    'intogen': {'mutatedSamples[]/functionalConsequenceLabel': (So, 'label')},
    'cancer_biomarkers': {
        'biomarkers/geneticVariation[]/functionalConsequenceLabel': (So, 'label'),
        'biomarkers/geneExpression[]/label': (Go, 'label'),
    },
}


#: the variant labels of eva and eva_somatic
VARIANT_LABELS = {
    'variantChromosome': (Variant, 'chromosome'),
    'variantPosition': (Variant, 'position'),
    'variantReferenceAllele': (Variant, 'referenceAllele'),
    'variantAlternateAllele': (Variant, 'alternateAllele'),
    'variantIndexHgvsId': (Variant, 'hgvsId'),
}
#: the labels of one source, last: the drug's mechanism targets; the variant; the credible set and its study
SOURCE_LABELS = {
    'orphanet': {'targetApprovedName': (Target, 'approvedName')},
    'clinical_precedence': {
        'drugTargetIds': (DrugMechanismOfActionByDrugView, 'uniqueTargetIds'),
        # one per target id
        'drugTargetSymbols[]': (Target, 'approvedSymbol'),
    },
    'eva': VARIANT_LABELS,
    'eva_somatic': VARIANT_LABELS,
    'uniprot_variants': {
        'variantHgvsId': (Variant, 'hgvsId'),
        'variantConsequenceId': (Variant, 'mostSevereConsequenceId'),
        'variantConsequenceLabel': (So, 'label'),
    },
    'gwas_credible_sets': {
        'leadVariantId': (CredibleSetView, 'leadVariantId'),
        'leadChromosome': (CredibleSetView, 'chromosome'),
        'leadPosition': (CredibleSetView, 'leadPosition'),
        'leadPValueMantissa': (CredibleSetView, 'leadPValueMantissa'),
        'leadPValueExponent': (CredibleSetView, 'leadPValueExponent'),
        'leadBeta': (CredibleSetView, 'leadBeta'),
        'fineMappingMethod': (CredibleSetView, 'fineMappingMethod'),
        'credibleSetConfidence': (CredibleSetView, 'confidence'),
        'studyId': (CredibleSetView, 'studyId'),
        'studyProjectId': (Study, 'projectId'),
        'studyTraitFromSource': (Study, 'traitFromSource'),
        'studyPublicationFirstAuthor': (Study, 'publicationFirstAuthor'),
        'studyPublicationDate': (Study, 'publicationDate'),
        'studyPubmedId': (Study, 'pubmedId'),
        'studyNSamples': (Study, 'nSamples'),
    },
}
#: the source labels served as their field, not LowCardinality
PLAIN_LABELS = {
    'clinical_precedence': {'drugTargetIds'},
    'eva': set(VARIANT_LABELS),
    'eva_somatic': set(VARIANT_LABELS),
    'uniprot_variants': {'variantHgvsId'},
    'gwas_credible_sets': set(SOURCE_LABELS['gwas_credible_sets']) - {'studyProjectId'},
}


def _labels(source: str) -> dict:
    return (
        LABELS
        | (DRUG_LABELS if source in DRUG_SOURCES else {})
        | (CONSEQUENCE_LABELS if source in CONSEQUENCE_SOURCES else {})
        | (DRUG_RESPONSE_LABELS if source == 'cancer_biomarkers' else {})
        | LIST_LABELS.get(source, {})
        | SOURCE_LABELS.get(source, {})
    )


def _holds(path: str, label: str) -> bool:
    """Whether the node at `path` holds the nested `label`, so gains it."""
    return label.startswith((path + '/', path + '[]/'))


def _columns(model: type[DatasetModel]) -> list[str]:
    return [f.name for f in dataset_spec(model).fields]


def _nodes(model: type[DatasetModel]):
    return dict(walk(dataset_spec(model)))


def test_one_view_per_source():
    assert sorted(BY_NAME) == sorted(f'evidence_{s}_view' for s in SOURCES)
    assert sorted(EVIDENCE) == [f'evidence_{s}' for s in SOURCES]


def test_every_generated_view_is_discovered_under_its_own_class_name():
    views = discover_datasets(VIEWS_PACKAGE)
    for model in EVIDENCE_VIEWS:
        assert views[model.dataset_name] is model
        assert getattr(evidence_views, model.__name__) is model
        assert model.__module__ == f'{VIEWS_PACKAGE}.evidence_views'
    assert len({m.__name__ for m in EVIDENCE_VIEWS}) == len(EVIDENCE_VIEWS)
    assert BY_NAME['evidence_eva_view'].__name__ == 'EvidenceEvaView'


@pytest.mark.parametrize('source', SOURCES)
def test_a_view_loads_for_its_outputs_products(source):
    assert BY_NAME[f'evidence_{source}_view'].products == EVIDENCE[f'evidence_{source}'].products


def test_the_ppp_only_views():
    assert sorted(n for n, m in BY_NAME.items() if m.products == ('ppp',)) == sorted(
        f'evidence_{s}_view' for s in PPP_ONLY
    )
    assert all(m.products == ('platform', 'ppp') for n, m in BY_NAME.items() if not n.startswith(PPP_ONLY, 9))


@pytest.mark.parametrize('source', SOURCES)
def test_a_view_is_its_output_then_the_labels(source):
    model, output = BY_NAME[f'evidence_{source}_view'], EVIDENCE[f'evidence_{source}']
    assert issubclass(model, output)
    labels = _labels(source)
    assert _columns(model) == _columns(output) + [label.removesuffix('[]') for label in labels if '/' not in label]
    assert ('drugId' in output.model_fields) == (source in DRUG_SOURCES)
    assert ('variantFunctionalConsequenceId' in output.model_fields) == (source in CONSEQUENCE_SOURCES)
    nodes, source_nodes = _nodes(model), _nodes(output)
    bases = [label.removesuffix('[]') for label in labels]
    added = {path for path in nodes if any(path == base or path.startswith(base + '[]') for base in bases)}
    assert set(nodes) == set(source_nodes) | added
    for path, node in source_nodes.items():
        if not any(_holds(path, label) for label in labels):
            assert nodes[path] == node, path
    for label, (labelled, field) in labels.items():
        assert nodes[label] == dataclasses.replace(_nodes(labelled)[field], nullable=True), label
    assert dataset_spec(model).primary_key == ('id',)
    model.model_validate(model.example)


@pytest.mark.parametrize('source', SOURCES)
def test_a_view_is_sorted_by_disease_target_and_score_with_low_cardinality_ids_and_labels(source):
    serving = BY_NAME[f'evidence_{source}_view'].clickhouse
    assert serving is not None
    assert (serving.engine, serving.order_by) == ('mergetree', ('diseaseId', 'targetId', 'score'))
    plain = PLAIN_LABELS.get(source, set())
    assert serving.low_cardinality == {'diseaseId', 'targetId', *(c for c in _labels(source) if c not in plain)}
    output = EVIDENCE[f'evidence_{source}']
    assert all(not _nodes(output)[key].nullable for key in serving.order_by)


@pytest.mark.parametrize('source', SOURCES)
def test_a_view_with_a_variant_has_a_by_variant_projection(source):
    serving = BY_NAME[f'evidence_{source}_view'].clickhouse
    assert serving is not None
    expected = ((('by_variant', ('variantId', 'score')),) if source in VARIANT_SOURCES else ())
    assert serving.projections == expected
    assert ('variantId' in EVIDENCE[f'evidence_{source}'].model_fields) == (source in VARIANT_SOURCES)


@pytest.mark.parametrize('name', sorted(SPLITS))
def test_a_clinical_split_is_its_columns_with_a_non_null_key(name):
    output_name, columns, key, order_by, labels = SPLITS[name]
    model, output = SPLIT_VIEWS[name], OUTPUTS[output_name]
    assert model.dataset_name == name
    assert _columns(model) == columns + labels
    assert list(model.labels) == labels
    nodes, source = _nodes(model), _nodes(output)
    assert {p: n for p, n in nodes.items() if p not in (key, *labels)} == {
        p: source[p] for p in nodes if p not in (key, *labels)
    }
    assert nodes[key] == dataclasses.replace(source[key], nullable=False)
    assert dataset_spec(model).primary_key == ('id',)
    assert model.products == output.products
    serving = model.clickhouse
    assert serving is not None
    assert (serving.engine, serving.order_by) == ('mergetree', order_by)
    assert serving.low_cardinality == {c for c in ('drugId', 'diseaseId', 'targetId') if c in nodes} | set(labels)
    model.model_validate(model.example)


def test_a_label_cannot_shadow_an_output_column(monkeypatch):
    output = EVIDENCE['evidence_eva']
    labels = {'evidence_eva': {'variantHgvsId': Label(Variant, 'hgvsId', 'variantId')}}
    monkeypatch.setattr(evidence_views, 'SOURCE_LABELS', labels)
    with pytest.raises(ValueError, match='variantHgvsId'):
        evidence_views._view(output)
