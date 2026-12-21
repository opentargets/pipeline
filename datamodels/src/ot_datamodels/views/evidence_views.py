"""The evidence views, one per source, generated from the `evidence_*` outputs (pts `copy_view`).

For each output `evidence_<source>`, `evidence_<source>_view` is the whole output (a subclass of it) followed by
its `labels`: `LABELS`, the disease name and target symbol of each row, then each of `OPTIONAL_LABELS` whose key
the output has, then its `SOURCE_LABELS`. A label keyed inside a list is a field of the list's elements, beside
its key (`derive.with_labels`); the others are columns, last. MergeTree on `(diseaseId, targetId, score)`. An
output with a `variantId` column also has the projection `by_variant`, its rows by `(variantId, score)`.

A query filtering, sorting and paging on the sort key reads the other columns for the page's rows only, so one
table serves both the paging and the rows. Each table holds one source, so `datasourceId` is in no sort key. Each
class is bound to a module global of its own name, which discovery finds; the classes are listed in
`EVIDENCE_VIEWS`.
"""

from collections.abc import Mapping
from typing import Any

from ot_datamodels.base import DatasetModel, Label
from ot_datamodels.derive import from_output, label_annotation, label_depth, labelled_example, with_labels
from ot_datamodels.discovery import discover_datasets
from ot_datamodels.outputs.disease import Disease
from ot_datamodels.outputs.drug_molecule import DrugMolecule
from ot_datamodels.outputs.go import Go
from ot_datamodels.outputs.so import So
from ot_datamodels.outputs.study import Study
from ot_datamodels.outputs.target import Target
from ot_datamodels.outputs.variant import Variant
from ot_datamodels.serving import Serving
from ot_datamodels.spec import dataset_spec, walk
from ot_datamodels.views.credible_set_view import CredibleSetView
from ot_datamodels.views.drug_mechanism_of_action_by_drug_view import DrugMechanismOfActionByDrugView

#: the labels of every evidence view
LABELS: Mapping[str, Label] = {
    'diseaseName': Label(Disease, 'name', 'diseaseId'),
    'targetApprovedSymbol': Label(Target, 'approvedSymbol', 'targetId'),
}

#: the labels of an output with their key column, after `LABELS`
OPTIONAL_LABELS: Mapping[str, Label] = {
    'drugName': Label(DrugMolecule, 'name', 'drugId'),
    'variantFunctionalConsequenceLabel': Label(So, 'label', 'variantFunctionalConsequenceId'),
    # a drug response is a disease or phenotype term, or a GO term
    'drugResponseDiseaseName': Label(Disease, 'name', 'drugResponse'),
    'drugResponseGoLabel': Label(Go, 'label', 'drugResponse'),
    'mutatedSamples[]/functionalConsequenceLabel': Label(So, 'label', 'mutatedSamples[]/functionalConsequenceId'),
    'biomarkers/geneticVariation[]/functionalConsequenceLabel': Label(
        So, 'label', 'biomarkers/geneticVariation[]/functionalConsequenceId'
    ),
    'biomarkers/geneExpression[]/label': Label(Go, 'label', 'biomarkers/geneExpression[]/id'),
}

#: the variant labels of the ClinVar sources; the output's variantHgvsId is ClinVar's own
_VARIANT_LABELS: Mapping[str, Label] = {
    column: Label(Variant, field, 'variantId', low_cardinality=False)
    for column, field in (
        ('variantChromosome', 'chromosome'),
        ('variantPosition', 'position'),
        ('variantReferenceAllele', 'referenceAllele'),
        ('variantAlternateAllele', 'alternateAllele'),
        ('variantIndexHgvsId', 'hgvsId'),
    )
}

#: the labels of one source, last
SOURCE_LABELS: Mapping[str, Mapping[str, Label]] = {
    'evidence_orphanet': {'targetApprovedName': Label(Target, 'approvedName', 'targetId')},
    # the distinct targets of the drug's mechanisms, then their symbols
    'evidence_clinical_precedence': {
        'drugTargetIds': Label(DrugMechanismOfActionByDrugView, 'uniqueTargetIds', 'drugId', low_cardinality=False),
        'drugTargetSymbols': Label(Target, 'approvedSymbol', 'drugTargetIds[]'),
    },
    # the variant's location, alleles and HGVS id
    'evidence_eva': _VARIANT_LABELS,
    'evidence_eva_somatic': _VARIANT_LABELS,
    # the variant's HGVS id and most severe consequence
    'evidence_uniprot_variants': {
        'variantHgvsId': Label(Variant, 'hgvsId', 'variantId', low_cardinality=False),
        'variantConsequenceId': Label(Variant, 'mostSevereConsequenceId', 'variantId'),
        'variantConsequenceLabel': Label(So, 'label', 'variantConsequenceId'),
    },
    # the credible set's lead variant and fine-mapping, then its study
    'evidence_gwas_credible_sets': {
        **{
            column: Label(CredibleSetView, field, 'studyLocusId', low_cardinality=False)
            for column, field in (
                ('leadVariantId', 'leadVariantId'),
                ('leadChromosome', 'chromosome'),
                ('leadPosition', 'leadPosition'),
                ('leadPValueMantissa', 'leadPValueMantissa'),
                ('leadPValueExponent', 'leadPValueExponent'),
                ('leadBeta', 'leadBeta'),
                ('fineMappingMethod', 'fineMappingMethod'),
                ('credibleSetConfidence', 'confidence'),
                ('studyId', 'studyId'),
            )
        },
        'studyProjectId': Label(Study, 'projectId', 'studyId'),
        **{
            column: Label(Study, field, 'studyId', low_cardinality=False)
            for column, field in (
                ('studyTraitFromSource', 'traitFromSource'),
                ('studyPublicationFirstAuthor', 'publicationFirstAuthor'),
                ('studyPublicationDate', 'publicationDate'),
                ('studyPubmedId', 'pubmedId'),
                ('studyNSamples', 'nSamples'),
            )
        },
    },
}

#: the sort order of every evidence view
ORDER_BY = ('diseaseId', 'targetId', 'score')

#: the projection of an output with a `variantId` column
BY_VARIANT = ('by_variant', ('variantId', 'score'))

#: the ids served as LowCardinality, with every label
LOW_CARDINALITY_IDS = frozenset({'diseaseId', 'targetId'})


def label_paths(labels: Mapping[str, Label]) -> frozenset[str]:
    """The path of each LowCardinality label's values: the label, or its innermost list element."""
    return frozenset(
        path + '[]' * label_depth(path, label) for path, label in labels.items() if label.low_cardinality
    )


def _class_name(dataset_name: str) -> str:
    return ''.join(part.capitalize() for part in dataset_name.split('_'))


def _view(output: type[DatasetModel]) -> type[DatasetModel]:
    name = f'{output.dataset_name}_view'
    paths = {path for path, _ in walk(dataset_spec(output))}
    labels = {
        **LABELS,
        **{c: label for c, label in OPTIONAL_LABELS.items() if label.key in paths},
        **SOURCE_LABELS.get(output.dataset_name, {}),
    }
    shadowed = sorted(path for path in labels if '/' not in path and path in output.model_fields)
    if shadowed:
        raise ValueError(f'{output.dataset_name}: the labels {shadowed} are columns of the output')
    annotations: dict[str, Any] = {
        path: label_annotation(label, path) for path, label in labels.items() if '/' not in path
    }
    for column in sorted({path.split('/')[0].removesuffix('[]') for path in labels if '/' in path}):
        annotations[column] = with_labels(from_output(output, column), column, labels)
    projections = (BY_VARIANT,) if 'variantId' in output.model_fields else ()
    cls = type(output)(
        _class_name(name),
        (output,),
        {
            '__module__': __name__,
            '__doc__': f'{output.dataset_title} view.',
            '__annotations__': annotations,
            'dataset_name': name,
            'dataset_title': f'{output.dataset_title} view',
            'dataset_description': output.dataset_description,
            'example': labelled_example(output.example, labels),
            'labels': labels,
            'clickhouse': Serving(
                engine='mergetree',
                order_by=ORDER_BY,
                projections=projections,
                low_cardinality=LOW_CARDINALITY_IDS | label_paths(labels),
            ),
        },
    )
    assert issubclass(cls, DatasetModel)
    globals()[cls.__name__] = cls
    return cls


#: every evidence view, by source
EVIDENCE_VIEWS: tuple[type[DatasetModel], ...] = tuple(
    _view(output) for name, output in sorted(discover_datasets().items()) if name.startswith('evidence_')
)
