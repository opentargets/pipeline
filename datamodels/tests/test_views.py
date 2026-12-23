"""Tests for the view models: their shape against pts's schemas, and the columns derived from outputs."""

import dataclasses
from typing import get_args

import polars as pl
import pytest
from pts_view_schemas import ASSOCIATION_TIMESERIES, TARGET_VIEW
from test_copy_views import COPY_VIEWS
from test_evidence_views import SPLIT_VIEWS

from ot_datamodels import DatasetModel, to_polars_schema
from ot_datamodels import vocabularies as v
from ot_datamodels.discovery import SEARCH_PACKAGE, VIEWS_PACKAGE, discover_datasets, discover_models
from ot_datamodels.outputs.association_by_datasource_direct import AssociationByDatasourceDirect
from ot_datamodels.outputs.association_by_datasource_indirect import AssociationByDatasourceIndirect
from ot_datamodels.outputs.association_overall_direct import AssociationOverallDirect
from ot_datamodels.outputs.association_overall_indirect import AssociationOverallIndirect
from ot_datamodels.outputs.chemical_probe import ChemicalProbe
from ot_datamodels.outputs.colocalisation import Colocalisation
from ot_datamodels.outputs.credible_set import CredibleSet
from ot_datamodels.outputs.credible_set_variant import CredibleSetVariant
from ot_datamodels.outputs.disease import Disease
from ot_datamodels.outputs.disease_phenotype import DiseasePhenotype
from ot_datamodels.outputs.drug_mechanism_of_action import DrugMechanismOfAction
from ot_datamodels.outputs.drug_molecule import DrugMolecule
from ot_datamodels.outputs.drug_warning import DrugWarning
from ot_datamodels.outputs.evidence_eva import EvidenceEva
from ot_datamodels.outputs.homology import Homology
from ot_datamodels.outputs.interaction import Interaction
from ot_datamodels.outputs.interaction_evidence import InteractionEvidence
from ot_datamodels.outputs.l2g_prediction import L2gPrediction
from ot_datamodels.outputs.mouse_phenotype import MousePhenotype
from ot_datamodels.outputs.pharmacogenomics import Pharmacogenomics
from ot_datamodels.outputs.pharmacovigilance import Pharmacovigilance
from ot_datamodels.outputs.study import Study
from ot_datamodels.outputs.target import Target
from ot_datamodels.outputs.target_prioritisation import TargetPrioritisation
from ot_datamodels.outputs.target_safety_event import TargetSafetyEvent
from ot_datamodels.outputs.target_tractability import TargetTractability
from ot_datamodels.outputs.transcript import Transcript
from ot_datamodels.outputs.variant import TranscriptConsequences, Variant
from ot_datamodels.spec import Constraints, Node, dataset_spec, walk
from ot_datamodels.views.association_otf_disease_view import AssociationOtfDiseaseView
from ot_datamodels.views.association_otf_target_view import AssociationOtfTargetView
from ot_datamodels.views.association_timeseries_view import AssociationTimeseriesView
from ot_datamodels.views.coding_variant_by_target_view import CodingVariantByTargetView
from ot_datamodels.views.coding_variant_by_variant_view import CodingVariantByVariantView
from ot_datamodels.views.colocalisation_by_credible_set_view import ColocalisationByCredibleSetView
from ot_datamodels.views.credible_set_locus_view import LOCUS_FIELDS, CredibleSetLocusView
from ot_datamodels.views.credible_set_view import CredibleSetView
from ot_datamodels.views.disease_name_view import DiseaseNameView
from ot_datamodels.views.disease_phenotype_by_disease_view import DiseasePhenotypeByDiseaseView
from ot_datamodels.views.disease_view import DiseaseView
from ot_datamodels.views.drug_mechanism_of_action_by_drug_view import MECHANISM_FIELDS, DrugMechanismOfActionByDrugView
from ot_datamodels.views.drug_view import DrugView
from ot_datamodels.views.drug_warning_by_drug_view import DrugWarningByDrugView
from ot_datamodels.views.evidence_views import EVIDENCE_VIEWS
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

VIEWS: dict[str, type[DatasetModel]] = {
    'association_otf_disease_view': AssociationOtfDiseaseView,
    'association_otf_target_view': AssociationOtfTargetView,
    'association_timeseries_view': AssociationTimeseriesView,
    'coding_variant_by_target_view': CodingVariantByTargetView,
    'coding_variant_by_variant_view': CodingVariantByVariantView,
    'colocalisation_by_credible_set_view': ColocalisationByCredibleSetView,
    'credible_set_locus_view': CredibleSetLocusView,
    'credible_set_view': CredibleSetView,
    'disease_phenotype_by_disease_view': DiseasePhenotypeByDiseaseView,
    'disease_name_view': DiseaseNameView,
    'disease_view': DiseaseView,
    'drug_mechanism_of_action_by_drug_view': DrugMechanismOfActionByDrugView,
    'drug_view': DrugView,
    'drug_warning_by_drug_view': DrugWarningByDrugView,
    'interaction_by_target_view': InteractionByTargetView,
    'l2g_prediction_by_credible_set_view': L2gPredictionByCredibleSetView,
    'mouse_phenotype_by_target_view': MousePhenotypeByTargetView,
    'pharmacovigilance_by_drug_view': PharmacovigilanceByDrugView,
    'study_credible_set_view': StudyCredibleSetView,
    'study_view': StudyView,
    'target_by_region_view': TargetByRegionView,
    'target_credible_set_view': TargetCredibleSetView,
    'target_prioritisation_view': TargetPrioritisationView,
    'target_view': TargetView,
    'transcript_consequence_by_variant_view': TranscriptConsequenceByVariantView,
    'transcript_view': TranscriptView,
    'variant_credible_set_view': VariantCredibleSetView,
    'variant_view': VariantView,
}

#: the frozen pre-piece-3 pts schema of each view (`pts_view_schemas`)
PTS_SCHEMAS = {
    'association_timeseries_view': ASSOCIATION_TIMESERIES,
    'target_view': TARGET_VIEW,
}

#: columns appended after the frozen pre-piece-3 baseline's
ADDED: dict[str, list[str]] = {'target_view': ['credibleSetIds', 'pharmacogenomicsIds']}

#: columns of the frozen pre-piece-3 baseline the view no longer has
REMOVED: dict[str, list[str]] = {'association_timeseries_view': ['partitionKey']}

#: columns whose dtype differs from the frozen pre-piece-3 baseline: Enums the baseline holds as strings, and
#: the bool `homologues[].isHighConfidence` it holds as '1'/'0'
CHANGED: dict[str, set[str]] = {
    'association_timeseries_view': {'aggregationType'},
    'target_view': {
        'genomicLocation',
        'go',
        'constraint',
        'homologues',
        'tractability',
        'safetyLiabilities',
        'canonicalTranscript',
        'transcripts',
    },
}

#: the primary key of each view
PRIMARY_KEYS = {
    'association_otf_disease_view': ('rowId',),
    'association_otf_target_view': ('rowId',),
    'association_timeseries_view': (),
    'coding_variant_by_target_view': ('targetId',),
    'coding_variant_by_variant_view': ('variantId',),
    'colocalisation_by_credible_set_view': ('credibleSetId', 'idx'),
    'credible_set_locus_view': ('credibleSetId',),
    'credible_set_view': ('credibleSetId',),
    'disease_phenotype_by_disease_view': ('disease',),
    'disease_name_view': ('id',),
    'disease_view': ('id',),
    'drug_mechanism_of_action_by_drug_view': ('chemblId',),
    'drug_view': ('id',),
    'drug_warning_by_drug_view': ('chemblId',),
    'interaction_by_target_view': ('targetA', 'idx'),
    'l2g_prediction_by_credible_set_view': ('credibleSetId',),
    'mouse_phenotype_by_target_view': ('targetFromSourceId',),
    'pharmacovigilance_by_drug_view': ('chembl_id',),
    'study_credible_set_view': (),
    'study_view': ('studyId',),
    'target_by_region_view': (),
    'target_credible_set_view': (),
    'target_prioritisation_view': ('targetId',),
    'target_view': ('id',),
    'transcript_consequence_by_variant_view': ('variantId', 'idx'),
    'transcript_view': ('targetId',),
    'variant_credible_set_view': (),
    'variant_view': ('variantId',),
}

ASSOCIATION_INPUTS = [
    AssociationOverallDirect,
    AssociationOverallIndirect,
    AssociationByDatasourceDirect,
    AssociationByDatasourceIndirect,
]
EVIDENCE = sorted(
    (m for n, m in discover_datasets().items() if n.startswith('evidence_')), key=lambda m: m.dataset_name
)


def _nodes(model: type[DatasetModel]) -> dict[str, Node]:
    return dict(walk(dataset_spec(model)))


def _is_label(model: type[DatasetModel], path: str) -> bool:
    """Whether `path` is one of the view's labels or in one, which tests/test_labels.py checks."""
    return any(path == label or path.startswith((label + '[]', label + '/')) for label in model.labels)


def _holds_label(model: type[DatasetModel], path: str) -> bool:
    """Whether the value at `path` holds a label of the view, so has an extra struct field."""
    return any(label.startswith((path + '/', path + '[]/')) for label in model.labels)


def _shell(node: Node) -> Node:
    """`node` without its type and children, for a value that gained a label inside."""
    return dataclasses.replace(node, dtype=pl.Null(), element=None, fields=())


def _low_cardinality(model: type[DatasetModel]) -> frozenset[str]:
    """The view's LowCardinality paths."""
    assert model.clickhouse is not None
    return model.clickhouse.low_cardinality


#: the credible-set views' copies of credible_set columns: (view, column)
CREDIBLE_SET_COLUMNS = [
    *(
        ('credible_set_view', c)
        for c in (
            'studyId',
            'studyType',
            'chromosome',
            'leadVariantId',
            'locusStart',
            'locusEnd',
            'fineMappingMethod',
            'logBayesFactor',
            'confidence',
            'purityMeanR2',
            'purityMinR2',
            'qualityControls',
        )
    ),
    *(('study_credible_set_view', c) for c in ('studyId', 'leadVariantId', 'fineMappingMethod', 'confidence')),
    *(
        ('target_credible_set_view', c)
        for c in ('fineMappingMethod', 'confidence', 'leadVariantId', 'studyId', 'studyType')
    ),
    *(
        ('variant_credible_set_view', c)
        for c in ('studyType', 'fineMappingMethod', 'confidence', 'leadVariantId', 'studyId')
    ),
]
#: (view, column, credible_set column) copied under another name
CREDIBLE_SET_RENAMED = [
    ('credible_set_view', 'credibleSetId', 'id'),
    *(
        (view, c, p)
        for view in ('study_credible_set_view', 'target_credible_set_view', 'variant_credible_set_view')
        for c, p in (('credibleSetId', 'id'), ('leadChromosome', 'chromosome'))
    ),
]
#: (view, column, credible_set_variant column): the lead variant's statistics
LEAD_COLUMNS = [
    *(
        ('credible_set_view', c, p)
        for c, p in (
            ('leadPValueMantissa', 'pValueMantissa'),
            ('leadPValueExponent', 'pValueExponent'),
            ('leadBeta', 'reportedBeta'),
            ('leadStandardError', 'reportedStandardError'),
            ('leadEffectAlleleFrequency', 'effectAlleleFrequency'),
            ('leadSampleSize', 'sampleSize'),
        )
    ),
    *(
        (view, c, p)
        for view in ('study_credible_set_view', 'target_credible_set_view', 'variant_credible_set_view')
        for c, p in (
            ('pValueMantissa', 'pValueMantissa'),
            ('pValueExponent', 'pValueExponent'),
            ('beta', 'reportedBeta'),
        )
    ),
]
#: (view, column) the read models copy from credible_set_view, which computes them
COMPUTED_COLUMNS = [
    ('study_credible_set_view', 'leadPosition'),
    ('study_credible_set_view', 'locusSize'),
    *(
        (view, c)
        for view in ('target_credible_set_view', 'variant_credible_set_view')
        for c in ('isTransQtl', 'leadPosition', 'locusSize')
    ),
]
TOP_L2G_VIEWS = ('study_credible_set_view', 'variant_credible_set_view')
#: the declared struct of the diseases and therapeutic areas of variant_credible_set_view
DISEASE_NAMES = {f'{c}{s}' for c in ('diseases', 'diseaseTherapeuticAreas') for s in ('', '[]', '[]/id', '[]/name')}


#: every derived value of a view: (view, path) -> (output, path, nullability the view sets, or None)
DERIVED: dict[tuple[str, str], tuple[type[DatasetModel], str, bool | None]] = {
    ('association_otf_disease_view', 'rowId'): (EvidenceEva, 'id', None),
    ('association_otf_disease_view', 'A'): (EvidenceEva, 'diseaseId', None),
    ('association_otf_disease_view', 'B'): (EvidenceEva, 'targetId', None),
    ('association_otf_disease_view', 'rowScore'): (EvidenceEva, 'score', None),
    ('association_otf_disease_view', 'noveltyDirect'): (AssociationOverallDirect, 'currentNovelty', True),
    ('association_otf_disease_view', 'noveltyIndirect'): (AssociationOverallIndirect, 'currentNovelty', True),
    ('association_otf_target_view', 'rowId'): (EvidenceEva, 'id', None),
    ('association_otf_target_view', 'A'): (EvidenceEva, 'targetId', None),
    ('association_otf_target_view', 'B'): (EvidenceEva, 'diseaseId', None),
    ('association_otf_target_view', 'rowScore'): (EvidenceEva, 'score', None),
    ('association_otf_target_view', 'noveltyDirect'): (AssociationOverallDirect, 'currentNovelty', True),
    ('association_otf_target_view', 'noveltyIndirect'): (AssociationOverallIndirect, 'currentNovelty', True),
    ('association_otf_target_view', 'indirect'): (Disease, 'ancestors', None),
    ('association_timeseries_view', 'diseaseId'): (AssociationOverallDirect, 'diseaseId', None),
    ('association_timeseries_view', 'targetId'): (AssociationOverallDirect, 'targetId', None),
    **{
        ('association_timeseries_view', c): (AssociationOverallDirect, f'timeseries[]/{c}', None)
        for c in ('year', 'associationScore', 'novelty', 'yearlyEvidenceCount')
    },
    ('coding_variant_by_variant_view', 'variantId'): (Variant, 'variantId', None),
    ('coding_variant_by_target_view', 'targetId'): (Variant, 'transcriptConsequences[]/targetId', None),
    **{
        (view, f'proteinCodingCoords[]/{c}'): (Variant, p, n)
        for view in ('coding_variant_by_variant_view', 'coding_variant_by_target_view')
        for c, p, n in (
            ('targetId', 'transcriptConsequences[]/targetId', None),
            ('variantId', 'variantId', None),
            ('variantEffect', 'variantEffect[]/score', True),
            ('variantFunctionalConsequenceIds', 'transcriptConsequences[]/variantFunctionalConsequenceIds', None),
        )
    },
    **{
        ('disease_view', c): (Disease, c, None)
        for c in (
            'id',
            'name',
            'therapeuticAreas',
            'description',
            'dbXRefs',
            'obsoleteTerms',
            'parents',
            'children',
            'ancestors',
            'descendants',
        )
    },
    ('disease_view', 'isTherapeuticArea'): (Disease, 'ontology/isTherapeuticArea', None),
    ('disease_view', 'studyIds[]'): (Study, 'studyId', None),
    ('disease_view', 'indirectStudyIds[]'): (Study, 'studyId', None),
    **{('drug_view', f.name): (DrugMolecule, f.name, None) for f in dataset_spec(DrugMolecule).fields},
    ('drug_view', 'pharmacogenomicsIds[]'): (Pharmacogenomics, 'pharmacogenomicsId', None),
    ('interaction_by_target_view', 'targetA'): (Interaction, 'targetA', None),
    **{
        ('interaction_by_target_view', f'{c}'): (Interaction, c, None)
        for c in ('intA', 'targetB', 'intB', 'scoring', 'count', 'sourceDatabase')
    },
    ('interaction_by_target_view', 'speciesA/taxonId'): (Interaction, 'speciesA/taxonId', None),
    **{
        ('interaction_by_target_view', f'evidences[]/{c}'): (InteractionEvidence, c, None)
        for c in (
            'evidenceScore',
            'expansionMethodMiIdentifier',
            'expansionMethodShortName',
            'hostOrganismScientificName',
            'interactionDetectionMethodMiIdentifier',
            'interactionDetectionMethodShortName',
            'interactionIdentifier',
            'interactionTypeMiIdentifier',
            'interactionTypeShortName',
            'participantDetectionMethodA',
            'participantDetectionMethodB',
            'pubmedId',
        )
    },
    ('disease_phenotype_by_disease_view', 'disease'): (DiseasePhenotype, 'disease', None),
    **{
        ('disease_phenotype_by_disease_view', f'phenotypes[]/{c}'): (DiseasePhenotype, c, None)
        for c in ('disease', 'phenotype', 'evidence')
    },
    ('mouse_phenotype_by_target_view', 'targetFromSourceId'): (MousePhenotype, 'targetFromSourceId', None),
    **{
        ('mouse_phenotype_by_target_view', f'mouse_phenotypes[]/{f.name}'): (MousePhenotype, f.name, None)
        for f in dataset_spec(MousePhenotype).fields
    },
    ('drug_warning_by_drug_view', 'chemblId'): (DrugWarning, 'chemblIds[]', None),
    **{
        ('drug_warning_by_drug_view', f'drugWarnings[]/{f.name}'): (DrugWarning, f.name, None)
        for f in dataset_spec(DrugWarning).fields
    },
    ('drug_mechanism_of_action_by_drug_view', 'chemblId'): (DrugMechanismOfAction, 'chemblIds[]', None),
    **{
        ('drug_mechanism_of_action_by_drug_view', f'rows[]/{c}'): (DrugMechanismOfAction, c, None)
        for c in MECHANISM_FIELDS
    },
    ('drug_mechanism_of_action_by_drug_view', 'uniqueTargetTypes[]'): (DrugMechanismOfAction, 'targetType', None),
    ('drug_mechanism_of_action_by_drug_view', 'uniqueActionTypes[]'): (DrugMechanismOfAction, 'actionType', None),
    ('drug_mechanism_of_action_by_drug_view', 'uniqueTargetIds[]'): (DrugMechanismOfAction, 'targets[]', None),
    ('colocalisation_by_credible_set_view', 'credibleSetId'): (Colocalisation, 'leftLocusId', None),
    ('colocalisation_by_credible_set_view', 'otherCredibleSetId'): (Colocalisation, 'rightLocusId', None),
    **{
        ('colocalisation_by_credible_set_view', c): (Colocalisation, c, None)
        for c in (
            'rightStudyType',
            'chromosome',
            'numberColocalisingVariants',
            'h3',
            'h4',
            'clpp',
            'betaRatioSignAverage',
        )
    },
    ('l2g_prediction_by_credible_set_view', 'credibleSetId'): (L2gPrediction, 'credibleSetId', None),
    **{
        ('l2g_prediction_by_credible_set_view', f'l2g_predictions[]/{c}'): (L2gPrediction, c, None)
        for c in ('credibleSetId', 'geneId', 'score', 'shapBaseValue')
    },
    **{
        ('l2g_prediction_by_credible_set_view', f'l2g_predictions[]/features[]/{c}'): (
            L2gPrediction,
            f'features[]/{c}',
            None,
        )
        for c in ('value', 'shapValue')
    },
    ('pharmacovigilance_by_drug_view', 'chembl_id'): (Pharmacovigilance, 'chembl_id', None),
    ('pharmacovigilance_by_drug_view', 'adverse_events[]/count'): (Pharmacovigilance, 'count', None),
    ('pharmacovigilance_by_drug_view', 'adverse_events[]/logLR'): (Pharmacovigilance, 'llr', None),
    ('pharmacovigilance_by_drug_view', 'adverse_events[]/critval'): (Pharmacovigilance, 'critval', None),
    ('pharmacovigilance_by_drug_view', 'criticalValue'): (Pharmacovigilance, 'critval', None),
    **{('target_view', f.name): (Target, f.name, None) for f in dataset_spec(Target).fields},
    **{
        ('target_view', f'homologues[]/{c}'): (Homology, c, None)
        for c in (
            'speciesId',
            'speciesName',
            'homologyType',
            'targetGeneId',
            'isHighConfidence',
            'targetGeneSymbol',
            'queryPercentageIdentity',
            'targetPercentageIdentity',
            'priority',
        )
    },
    ('target_view', 'tractability[]/modality'): (TargetTractability, 'modality', None),
    ('target_view', 'tractability[]/id'): (TargetTractability, 'category', None),
    ('target_view', 'tractability[]/value'): (TargetTractability, 'value', None),
    **{
        ('target_view', f'safetyLiabilities[]/{c}'): (TargetSafetyEvent, c, None)
        for c in ('event', 'eventId', 'effects', 'biosamples', 'datasource', 'literature', 'url', 'studies')
    },
    **{
        ('target_view', f'chemicalProbes[]/{c}'): (ChemicalProbe, c, None)
        for c in (
            'targetFromSourceId',
            'drugFromSourceId',
            'drugId',
            'mechanismOfAction',
            'origin',
            'control',
            'isHighQuality',
            'probesDrugsScore',
            'scoreInCells',
            'scoreInOrganisms',
            'urls',
        )
    },
    ('target_view', 'chemicalProbes[]/id'): (ChemicalProbe, 'drugFromSource', None),
    ('target_view', 'transcriptIds[]'): (Transcript, 'transcriptId', None),
    ('target_view', 'transcripts[]/transcriptId'): (Transcript, 'transcriptId', None),
    ('target_view', 'transcripts[]/biotype'): (Transcript, 'biotype', None),
    ('target_view', 'transcripts[]/translationId'): (Transcript, 'proteinId', None),
    ('target_view', 'transcripts[]/isEnsemblCanonical'): (Transcript, 'isEnsemblCanonical', None),
    ('target_view', 'canonicalTranscript/id'): (Transcript, 'transcriptId', None),
    **{
        ('target_view', f'canonicalTranscript/{c}'): (Transcript, c, None)
        for c in ('chromosome', 'start', 'end', 'strand')
    },
    ('target_view', 'credibleSetIds[]'): (CredibleSet, 'id', None),
    ('target_view', 'pharmacogenomicsIds[]'): (Pharmacogenomics, 'pharmacogenomicsId', None),
    **{('target_by_region_view', c): (Target, f'genomicLocation/{c}', None) for c in ('chromosome', 'start', 'end')},
    ('target_by_region_view', 'target/id'): (Target, 'id', None),
    ('transcript_view', 'targetId'): (Transcript, 'targetId', None),
    ('disease_name_view', 'id'): (Disease, 'id', None),
    **{
        ('transcript_view', f'transcripts[]/{c}'): (Transcript, c, None)
        for c in (
            'transcriptId',
            'biotype',
            'proteinId',
            'uniprotSwissprotIds',
            'uniprotTremblIds',
            'uniprotIsoformIds',
            'alphafoldIds',
            'dbXrefs',
            'isEnsemblCanonical',
            'chromosome',
            'start',
            'end',
            'strand',
            'transcriptionStartSite',
            'exons',
        )
    },
    ('target_prioritisation_view', 'targetId'): (TargetPrioritisation, 'targetId', None),
    **{('study_view', f.name): (Study, f.name, None) for f in dataset_spec(Study).fields},
    ('study_view', 'credibleSetIds[]'): (CredibleSet, 'id', None),
    **{
        ('variant_view', f.name): (Variant, f.name, None)
        for f in dataset_spec(Variant).fields
        if f.name != 'transcriptConsequences'
    },
    ('transcript_consequence_by_variant_view', 'variantId'): (Variant, 'variantId', None),
    **{
        ('transcript_consequence_by_variant_view', c): (Variant, f'transcriptConsequences[]/{c}', None)
        for c in TranscriptConsequences.model_fields
    },
    ('variant_view', 'credibleSetIds[]'): (CredibleSet, 'id', None),
    ('variant_view', 'pharmacogenomicsIds[]'): (Pharmacogenomics, 'pharmacogenomicsId', None),
    **{(view, c): (CredibleSet, c, None) for view, c in CREDIBLE_SET_COLUMNS},
    **{(view, c): (CredibleSet, p, None) for view, c, p in CREDIBLE_SET_RENAMED},
    **{(view, c): (CredibleSetVariant, p, None) for view, c, p in LEAD_COLUMNS},
    **{(view, c): (CredibleSetView, c, None) for view, c in COMPUTED_COLUMNS},
    ('credible_set_locus_view', 'credibleSetId'): (CredibleSetVariant, 'credibleSetId', None),
    **{('credible_set_locus_view', f'locus[]/{c}'): (CredibleSetVariant, c, None) for c in LOCUS_FIELDS},
    **{(view, 'topL2GGeneId'): (L2gPrediction, 'geneId', True) for view in TOP_L2G_VIEWS},
    **{(view, 'topL2GScore'): (L2gPrediction, 'score', True) for view in TOP_L2G_VIEWS},
    ('target_credible_set_view', 'targetId'): (Target, 'id', None),
    ('target_credible_set_view', 'condition'): (Study, 'condition', None),
    ('target_credible_set_view', 'biosampleId'): (Study, 'biosampleFromSourceId', None),
    ('variant_credible_set_view', 'variantId'): (CredibleSetVariant, 'variantId', None),
    ('variant_credible_set_view', 'posteriorProbability'): (CredibleSetVariant, 'posteriorProbability', None),
    ('variant_credible_set_view', 'studyTargetId'): (Study, 'geneId', None),
    ('variant_credible_set_view', 'biosampleId'): (Study, 'biosampleFromSourceId', None),
}


def _as_pts_writes(
    dtype: pl.DataType | pl.datatypes.DataTypeClass, path: str = ''
) -> pl.DataType | pl.datatypes.DataTypeClass:
    """`dtype` as the frozen pre-piece-3 baseline holds it: every Enum a string, `isHighConfidence` a string."""
    if isinstance(dtype, pl.Enum) or path.endswith('/isHighConfidence'):
        return pl.String()
    if isinstance(dtype, pl.List):
        return pl.List(_as_pts_writes(dtype.inner, f'{path}[]'))
    if isinstance(dtype, pl.Struct):
        return pl.Struct([pl.Field(f.name, _as_pts_writes(f.dtype, f'{path}/{f.name}')) for f in dtype.fields])
    return dtype


@pytest.mark.parametrize('name', sorted(PTS_SCHEMAS))
def test_view_matches_the_pre_piece_3_pts_schema(name: str) -> None:
    schema, pts = to_polars_schema(VIEWS[name]), PTS_SCHEMAS[name]

    added, removed = ADDED.get(name, []), REMOVED.get(name, [])
    kept = [c for c in pts if c not in removed]
    assert list(schema) == [*kept, *added]
    assert {c for c in kept if schema[c] != pts[c]} == CHANGED[name]
    assert all(_as_pts_writes(schema[c], c) == pts[c] for c in CHANGED[name])


@pytest.mark.parametrize('name', sorted(VIEWS))
def test_primary_key(name: str) -> None:
    assert dataset_spec(VIEWS[name]).primary_key == PRIMARY_KEYS[name]


@pytest.mark.parametrize('name', sorted(VIEWS))
def test_dataset_name_and_example(name: str) -> None:
    model = VIEWS[name]
    assert model.dataset_name == name
    assert model.__module__ == f'{VIEWS_PACKAGE}.{name}'
    model.model_validate(model.example)


@pytest.mark.parametrize(('view', 'path'), sorted(DERIVED), ids=[f'{v}:{p}' for v, p in sorted(DERIVED)])
def test_derived_value_is_its_output_s(view: str, path: str) -> None:
    output, output_path, nullable = DERIVED[view, path]
    source = _nodes(output)[output_path]
    expected = source if nullable is None else dataclasses.replace(source, nullable=nullable)
    model, nodes = VIEWS[view], _nodes(VIEWS[view])

    if not _holds_label(model, path):
        assert nodes[path] == expected
        return
    # a value holding labels: its own markers, then every output value inside it
    assert _shell(nodes[path]) == _shell(expected)
    for sub, node in _nodes(output).items():
        if sub.startswith((output_path + '/', output_path + '[]')):
            inner = path + sub.removeprefix(output_path)
            got, want = (_shell(nodes[inner]), _shell(node)) if _holds_label(model, inner) else (nodes[inner], node)
            assert got == want, inner


def test_target_view_extends_target() -> None:
    assert issubclass(TargetView, Target)
    target = dataset_spec(Target).fields
    assert dataset_spec(TargetView).fields[: len(target)] == target


def test_homologue_high_confidence_is_homology_s_bool() -> None:
    assert _nodes(TargetView)['homologues[]/isHighConfidence'].dtype == pl.Boolean()


@pytest.mark.parametrize('evidence', EVIDENCE, ids=lambda m: m.dataset_name)
def test_otf_columns_are_every_evidence_s(evidence: type[DatasetModel]) -> None:
    """The views derive from one evidence model; every other has the same columns, each its own datasource."""
    nodes = _nodes(evidence)
    sides = ((AssociationOtfDiseaseView, 'diseaseId', 'targetId'), (AssociationOtfTargetView, 'targetId', 'diseaseId'))
    for model, a, b in sides:
        otf = _nodes(model)
        assert [otf[c] for c in ('rowId', 'A', 'B', 'rowScore')] == [nodes[c] for c in ('id', a, b, 'score')]
        assert otf['datasourceId'].dtype == nodes['datasourceId'].dtype
        assert otf['datatypeId'].dtype == nodes['datatypeId'].dtype


@pytest.mark.parametrize('association', ASSOCIATION_INPUTS, ids=lambda m: m.dataset_name)
def test_timeseries_columns_are_every_input_s(association: type[DatasetModel]) -> None:
    """The view derives from one association; the others agree but for by-datasource's Int32 yearlyEvidenceCount."""
    view, nodes = _nodes(AssociationTimeseriesView), _nodes(association)
    assert [view[c] for c in ('diseaseId', 'targetId')] == [nodes[c] for c in ('diseaseId', 'targetId')]
    for c in ('year', 'associationScore', 'novelty'):
        assert view[c] == nodes[f'timeseries[]/{c}'], c
    count = nodes['timeseries[]/yearlyEvidenceCount']
    if count.dtype == pl.Int32():
        # Int32 caps it below UInt32's max, so it needs no `le`
        count = dataclasses.replace(count, dtype=pl.Int64(), constraints=view['yearlyEvidenceCount'].constraints)
    assert view['yearlyEvidenceCount'] == count
    assert view['aggregationType'].dtype == nodes['aggregationType'].dtype
    assert set(nodes['aggregationType'].constraints.allowed or ()) <= set(
        view['aggregationType'].constraints.allowed or ()
    )


def test_association_timeseries_is_ppp_only() -> None:
    assert AssociationTimeseriesView.products == ('ppp',)
    nodes = _nodes(AssociationTimeseriesView)
    assert nodes['aggregationValue'].dtype == pl.String()


def test_coding_variant_datasource_holds_every_source_the_view_reads() -> None:
    datasets = discover_datasets()
    evidence = ('evidence_eva', 'evidence_eva_somatic', 'evidence_uniprot_variants', 'evidence_gwas_credible_sets')
    sources = {value for name in evidence for value in _nodes(datasets[name])['datasourceId'].constraints.allowed or ()}
    sources |= {*get_args(v.PharmacogenomicsDatasource), 'mol_qtl'}

    assert sources <= set(get_args(v.CodingVariantDatasource))


#: the LowCardinality view values the view declares, from the hand-written landing SQL before piece 3
MARKERS = {
    ('colocalisation_by_credible_set_view', 'colocalisationMethod'),
    ('study_credible_set_view', 'topL2GApprovedSymbol'),
    ('target_credible_set_view', 'biosampleName'),
    *{
        ('variant_credible_set_view', p)
        for p in (
            'studyTargetApprovedSymbol',
            'biosampleName',
            'traitFromSource',
            'diseases[]/id',
            'diseases[]/name',
            'diseaseTherapeuticAreas[]/id',
            'diseaseTherapeuticAreas[]/name',
            'topL2GApprovedSymbol',
        )
    },
}

#: the values of a protein coding coordinate a view declares
COORD_DECLARED = {
    f'proteinCodingCoords[]/{p}'
    for p in (
        'uniprotAccessions',
        'uniprotAccessions[]',
        'aminoAcidPosition',
        'alternateAminoAcid',
        'referenceAminoAcid',
        'diseases',
        'diseases[]',
        'datasources',
        'datasources[]',
        'datasources[]/datasourceCount',
        'datasources[]/datasourceId',
        'datasources[]/datasourceNiceName',
        'therapeuticAreas',
        'therapeuticAreas[]',
    )
} | {'proteinCodingCoords', 'proteinCodingCoords[]'}


#: every value a view declares rather than derives
DECLARED: dict[str, set[str]] = {
    'association_otf_disease_view': {'datasourceId', 'datatypeId', 'searchA', 'searchB', 'indirect', 'indirect[]'},
    'association_otf_target_view': {'datasourceId', 'datatypeId', 'searchA', 'searchB', 'isMeasurement'},
    'association_timeseries_view': {'aggregationType', 'aggregationValue', 'isDirect'},
    'coding_variant_by_target_view': COORD_DECLARED,
    'coding_variant_by_variant_view': COORD_DECLARED,
    'disease_name_view': {'search'},
    'disease_view': {
        'synonyms',
        'synonyms[]',
        'synonyms[]/relation',
        'synonyms[]/terms',
        'synonyms[]/terms[]',
        'studyIds',
        'indirectStudyIds',
    },
    'colocalisation_by_credible_set_view': {'idx', 'colocalisationMethod'},
    'l2g_prediction_by_credible_set_view': {
        'l2g_predictions',
        'l2g_predictions[]',
        'l2g_predictions[]/features',
        'l2g_predictions[]/features[]',
        'l2g_predictions[]/features[]/name',
    },
    'drug_view': {'pharmacogenomicsIds'},
    'disease_phenotype_by_disease_view': {'phenotypes', 'phenotypes[]'},
    'drug_mechanism_of_action_by_drug_view': {
        'rows',
        'rows[]',
        'uniqueTargetTypes',
        'uniqueActionTypes',
        'uniqueTargetIds',
    },
    'drug_warning_by_drug_view': {'drugWarnings', 'drugWarnings[]'},
    'mouse_phenotype_by_target_view': {'mouse_phenotypes', 'mouse_phenotypes[]'},
    'pharmacovigilance_by_drug_view': {
        'adverse_events',
        'adverse_events[]',
        'adverse_events[]/name',
        'adverse_events[]/meddraCode',
    },
    'interaction_by_target_view': {
        'idx',
        'intABiologicalRole',
        'intBBiologicalRole',
        'speciesA',
        'speciesA/mnemonic',
        'speciesA/scientificName',
        'speciesB',
        'speciesB/mnemonic',
        'speciesB/scientificName',
        'speciesB/taxonId',
        'evidences',
        'evidences[]',
        'evidences[]/hostOrganismTaxId',
        'evidences[]/interactionResources',
        'evidences[]/interactionResources/databaseVersion',
        'evidences[]/interactionResources/sourceDatabase',
    },
    'target_view': {
        'homologues',
        'homologues[]',
        'tractability',
        'tractability[]',
        'safetyLiabilities',
        'safetyLiabilities[]',
        'chemicalProbes',
        'chemicalProbes[]',
        'transcriptIds',
        'transcripts',
        'transcripts[]',
        'transcripts[]/uniprotId',
        'transcripts[]/isUniprotReviewed',
        'transcripts[]/alphafoldId',
        'transcripts[]/uniprotIsoformId',
        'canonicalTranscript',
        'canonicalExons',
        'canonicalExons[]',
        'alternativeGenes',
        'alternativeGenes[]',
        'credibleSetIds',
        'pharmacogenomicsIds',
    },
    'study_view': {'credibleSetIds'},
    'target_by_region_view': {'target'},
    'target_prioritisation_view': {'items', 'items[]', 'items[]/key', 'items[]/value'},
    'transcript_view': {
        'transcripts',
        'transcripts[]',
        'transcripts[]/flags',
        'transcripts[]/flags[]',
        'transcripts[]/flags[]/label',
        'transcripts[]/flags[]/value',
    },
    'variant_view': {'credibleSetIds', 'pharmacogenomicsIds'},
    'transcript_consequence_by_variant_view': {'idx'},
    'credible_set_view': {'leadPosition', 'locusSize', 'isTransQtl'},
    'credible_set_locus_view': {'locus', 'locus[]'},
    'study_credible_set_view': {'leadReferenceAllele', 'leadAlternateAllele', 'topL2GApprovedSymbol'},
    'target_credible_set_view': {'leadReferenceAllele', 'leadAlternateAllele', 'biosampleName'},
    'variant_credible_set_view': {
        'leadReferenceAllele',
        'leadAlternateAllele',
        'condition',
        'studyTargetApprovedSymbol',
        'biosampleName',
        'traitFromSource',
        'topL2GApprovedSymbol',
        *DISEASE_NAMES,
    },
}


def _under_derived(name: str, path: str) -> bool:
    return any(path.startswith((f'{p}/', f'{p}[]')) for n, p in DERIVED if n == name)


@pytest.mark.parametrize('name', sorted(VIEWS))
def test_every_view_value_is_derived_or_declared(name: str) -> None:
    derived = {p for n, p in DERIVED if n == name}
    paths = {
        p for p, _ in walk(dataset_spec(VIEWS[name])) if not _under_derived(name, p) and not _is_label(VIEWS[name], p)
    }

    assert not derived & DECLARED[name]
    assert paths == derived | DECLARED[name]


def test_declared_markers() -> None:
    declared = {
        (name, path)
        for name, model in VIEWS.items()
        for path in _low_cardinality(model)
        if not _is_label(model, path)
        and not any(path == p or path.startswith((f'{p}/', f'{p}[]')) for n, p in DERIVED if n == name)
    }
    assert declared == MARKERS


def test_discover_models_is_the_outputs_the_views_and_the_search_datasets() -> None:
    outputs, models = discover_datasets(), discover_models()
    views = VIEWS | COPY_VIEWS | SPLIT_VIEWS | {m.dataset_name: m for m in EVIDENCE_VIEWS}

    assert not set(outputs) & set(VIEWS)
    assert models == outputs | views | discover_datasets(SEARCH_PACKAGE)


def test_pharmacogenomics_id_leads_and_keys_the_output() -> None:
    spec = dataset_spec(Pharmacogenomics)
    assert spec.fields[0].name == 'pharmacogenomicsId'
    assert spec.primary_key == ('pharmacogenomicsId',)
    Pharmacogenomics.model_validate(Pharmacogenomics.example)


def test_drug_view_is_drug_molecule_plus_the_ids() -> None:
    drug = [f.name for f in dataset_spec(DrugMolecule).fields]
    assert [f.name for f in dataset_spec(DrugView).fields] == [*drug, 'pharmacogenomicsIds']
    assert discover_models()['drug_view'] is DrugView


def test_disease_view_is_the_served_disease_columns() -> None:
    assert [f.name for f in dataset_spec(DiseaseView).fields] == [
        'id',
        'name',
        'therapeuticAreas',
        'description',
        'dbXRefs',
        'obsoleteTerms',
        'synonyms',
        'parents',
        'children',
        'ancestors',
        'descendants',
        'isTherapeuticArea',
        'studyIds',
        'indirectStudyIds',
    ]
    assert discover_models()['disease_view'] is DiseaseView
    synonyms = _nodes(DiseaseView)
    assert synonyms['synonyms[]/relation'].dtype == pl.String()
    assert synonyms['synonyms[]/terms[]'].nullable


OTF_COMMON = ['rowId', 'A', 'B', 'datatypeId', 'datasourceId', 'rowScore', 'searchA', 'searchB']


def test_association_otf_views_are_the_served_columns() -> None:
    disease = [f.name for f in dataset_spec(AssociationOtfDiseaseView).fields]
    target = [f.name for f in dataset_spec(AssociationOtfTargetView).fields]
    assert disease == [*OTF_COMMON, 'noveltyDirect', 'noveltyIndirect', 'indirect']
    assert target == [*OTF_COMMON, 'isMeasurement', 'noveltyDirect', 'noveltyIndirect', 'indirect']
    models = discover_models()
    assert models['association_otf_disease_view'] is AssociationOtfDiseaseView
    assert models['association_otf_target_view'] is AssociationOtfTargetView


def test_association_otf_views_types() -> None:
    disease, target = _nodes(AssociationOtfDiseaseView), _nodes(AssociationOtfTargetView)
    assert disease['indirect'].dtype == pl.List(pl.String())
    assert target['indirect'].dtype == pl.List(pl.String())
    assert 'indirect[]' in _low_cardinality(AssociationOtfTargetView)
    assert 'indirect[]' not in _low_cardinality(AssociationOtfDiseaseView)
    assert target['isMeasurement'].dtype == pl.Boolean()
    assert not target['isMeasurement'].nullable
    for nodes in (disease, target):
        assert nodes['searchA'].nullable
        assert nodes['searchB'].nullable


INTERACTION_ROW = [
    'targetA',
    'idx',
    'intA',
    'targetB',
    'intB',
    'intABiologicalRole',
    'intBBiologicalRole',
    'scoring',
    'count',
    'sourceDatabase',
    'speciesA',
    'speciesB',
    'evidences',
]
INTERACTION_EVIDENCE = [
    'evidenceScore',
    'expansionMethodMiIdentifier',
    'expansionMethodShortName',
    'hostOrganismScientificName',
    'hostOrganismTaxId',
    'interactionDetectionMethodMiIdentifier',
    'interactionDetectionMethodShortName',
    'interactionIdentifier',
    'interactionResources',
    'interactionTypeMiIdentifier',
    'interactionTypeShortName',
    'participantDetectionMethodA',
    'participantDetectionMethodB',
    'pubmedId',
]


def test_interaction_by_target_view_is_the_served_interaction_columns() -> None:
    nodes = _nodes(InteractionByTargetView)

    assert [f.name for f in dataset_spec(InteractionByTargetView).fields] == INTERACTION_ROW
    for species in ('speciesA', 'speciesB'):
        assert [f.name for f in nodes[f'{species}'].fields] == ['mnemonic', 'scientificName', 'taxonId']
    assert [f.name for f in nodes['evidences[]'].fields] == INTERACTION_EVIDENCE
    resources = nodes['evidences[]/interactionResources']
    assert [f.name for f in resources.fields] == ['databaseVersion', 'sourceDatabase']
    assert nodes['evidences'].constraints.min_length == 1
    assert discover_models()['interaction_by_target_view'] is InteractionByTargetView


#: the values interaction_by_target_view declares in a served type, by the output value each serves
INTERACTION_SERVED_AS: dict[str, tuple[type[DatasetModel], str]] = {
    'intABiologicalRole': (Interaction, 'intABiologicalRole'),
    'intBBiologicalRole': (Interaction, 'intBBiologicalRole'),
    'speciesA/mnemonic': (Interaction, 'speciesA/mnemonic'),
    'speciesA/scientificName': (Interaction, 'speciesA/scientificName'),
    'speciesB/mnemonic': (Interaction, 'speciesB/mnemonic'),
    'speciesB/scientificName': (Interaction, 'speciesB/scientificName'),
    'speciesB/taxonId': (Interaction, 'speciesB/taxonId'),
    'evidences[]/hostOrganismTaxId': (InteractionEvidence, 'hostOrganismTaxId'),
    'evidences[]/interactionResources/databaseVersion': (
        InteractionEvidence,
        'interactionResources/databaseVersion',
    ),
    'evidences[]/interactionResources/sourceDatabase': (
        InteractionEvidence,
        'interactionResources/sourceDatabase',
    ),
}


@pytest.mark.parametrize('path', sorted(INTERACTION_SERVED_AS))
def test_interaction_by_target_view_declared_values_are_their_output_s_as_served(path: str) -> None:
    """The output value without LowCardinality and Enum (a String keeping the allowed values); taxon ids Nullable
    and in UInt32's range, IntAct's negative pseudo-taxids wrapped (David, 2026-11-24)."""
    output, output_path = INTERACTION_SERVED_AS[path]
    source = _nodes(output)[output_path]
    expected = source
    if isinstance(source.dtype, pl.Enum):
        expected = dataclasses.replace(expected, dtype=pl.String())
    if path.endswith(('/taxonId', '/hostOrganismTaxId')):
        expected = dataclasses.replace(expected, nullable=True, constraints=Constraints(ge=0, le=2**32 - 1))

    assert _nodes(InteractionByTargetView)[path] == expected
    assert path not in _low_cardinality(InteractionByTargetView)


def test_interaction_by_target_view_source_database_stays_the_enum() -> None:
    nodes = _nodes(InteractionByTargetView)
    assert nodes['sourceDatabase'].dtype == pl.Enum(list(get_args(v.InteractionSource)))
    assert nodes['evidences[]/interactionResources/sourceDatabase'].dtype == pl.String()


#: the served protein coding coordinate, in the tuple's field order
COORD_FIELDS = [
    'targetId',
    'uniprotAccessions',
    'aminoAcidPosition',
    'alternateAminoAcid',
    'referenceAminoAcid',
    'variantFunctionalConsequenceIds',
    'variantEffect',
    'variantId',
    'diseases',
    'datasources',
    'therapeuticAreas',
]


CODING_VARIANT_VIEWS = [(CodingVariantByVariantView, 'variantId'), (CodingVariantByTargetView, 'targetId')]


@pytest.mark.parametrize(('model', 'key'), CODING_VARIANT_VIEWS, ids=['variant', 'target'])
def test_coding_variant_views_are_the_served_columns(model: type[DatasetModel], key: str) -> None:
    assert [f.name for f in dataset_spec(model).fields] == [key, 'proteinCodingCoords']
    assert discover_models()[model.dataset_name] is model
    coord = to_polars_schema(model)['proteinCodingCoords']
    assert isinstance(coord, pl.List) and isinstance(coord.inner, pl.Struct)
    assert [f.name for f in coord.inner.fields] == COORD_FIELDS
    nodes = _nodes(model)
    assert not nodes['proteinCodingCoords[]'].nullable
    assert [p for p in COORD_FIELDS if nodes[f'proteinCodingCoords[]/{p}'].nullable] == ['variantEffect']
    assert nodes['proteinCodingCoords[]/aminoAcidPosition'].dtype == pl.Int32()
    datasources = {f.name: f.dtype for f in coord.inner.fields}['datasources']
    assert datasources == pl.List(
        pl.Struct({'datasourceCount': pl.Int32, 'datasourceId': pl.String, 'datasourceNiceName': pl.String})
    )


@pytest.mark.parametrize('model', [CodingVariantByVariantView, CodingVariantByTargetView], ids=['variant', 'target'])
def test_coding_variant_datasource_is_a_string_of_its_vocabulary(model: type[DatasetModel]) -> None:
    """Served as String, not Enum8: the API reads it as String by position."""
    nodes = _nodes(model)
    node = nodes['proteinCodingCoords[]/datasources[]/datasourceId']
    assert node.dtype == pl.String()
    assert set(node.constraints.allowed or ()) == set(get_args(v.CodingVariantDatasource))
    for path in (
        'datasources[]/datasourceId',
        'datasources[]/datasourceNiceName',
        'referenceAminoAcid',
        'alternateAminoAcid',
    ):
        assert f'proteinCodingCoords[]/{path}' not in _low_cardinality(model), path


#: the small compute views: (view, key, items column, items' output, output fields served in order)
SMALL_COMPUTE = [
    (DiseasePhenotypeByDiseaseView, 'disease', 'phenotypes', DiseasePhenotype, ['disease', 'phenotype', 'evidence']),
    (MousePhenotypeByTargetView, 'targetFromSourceId', 'mouse_phenotypes', MousePhenotype, None),
    (DrugWarningByDrugView, 'chemblId', 'drugWarnings', DrugWarning, None),
    (DrugMechanismOfActionByDrugView, 'chemblId', 'rows', DrugMechanismOfAction, MECHANISM_FIELDS),
]


@pytest.mark.parametrize(
    ('model', 'key', 'items', 'output', 'fields'), SMALL_COMPUTE, ids=[m[0].dataset_name for m in SMALL_COMPUTE]
)
def test_small_compute_items_are_output_rows(model, key, items, output, fields) -> None:
    """Each item is the output row (or the fields served), in output order and output types (David, 2026-11-24)."""
    nodes, source = _nodes(model), dataset_spec(output)
    order = [f.name for f in source.fields] if fields is None else fields

    assert [f.name for f in dataset_spec(model).fields][:2] == [key, items]
    assert [f.name for f in nodes[f'{items}[]'].fields if not _is_label(model, f'{items}[]/{f.name}')] == order
    assert [f.name for f in source.fields if f.name in order] == order
    assert nodes[items].constraints.min_length == 1
    assert discover_models()[model.dataset_name] is model


def test_disease_phenotype_evidence_keeps_qualifier_and_the_enums() -> None:
    evidence = _nodes(DiseasePhenotypeByDiseaseView)['phenotypes[]/evidence[]']
    assert 'qualifier' in [f.name for f in evidence.fields]
    for name in ('aspect', 'evidenceType', 'sex', 'resource'):
        assert isinstance(_nodes(DiseasePhenotypeByDiseaseView)[f'phenotypes[]/evidence[]/{name}'].dtype, pl.Enum), name


def test_mechanism_unique_types_are_the_vocabulary_enums() -> None:
    nodes = _nodes(DrugMechanismOfActionByDrugView)
    assert [f.name for f in dataset_spec(DrugMechanismOfActionByDrugView).fields] == [
        'chemblId',
        'rows',
        'uniqueTargetTypes',
        'uniqueActionTypes',
        'uniqueTargetIds',
    ]
    assert nodes['uniqueTargetTypes[]'].dtype == pl.Enum(list(get_args(v.ChemblTargetType)))
    assert nodes['uniqueActionTypes[]'].dtype == pl.Enum(list(get_args(v.ChemblActionType)))
    assert [f.name for f in nodes['rows[]/references[]'].fields] == ['source', 'ids', 'urls']


def test_pharmacovigilance_by_drug_is_the_served_shape() -> None:
    nodes = _nodes(PharmacovigilanceByDrugView)
    assert [f.name for f in dataset_spec(PharmacovigilanceByDrugView).fields] == [
        'chembl_id',
        'adverse_events',
        'criticalValue',
    ]
    assert [f.name for f in nodes['adverse_events[]'].fields] == ['name', 'count', 'logLR', 'critval', 'meddraCode']
    assert nodes['adverse_events'].constraints.min_length == 1


@pytest.mark.parametrize(('path', 'output_path'), [('name', 'event'), ('meddraCode', 'meddraCode')])
def test_pharmacovigilance_declared_values_are_their_output_s_without_low_cardinality(path, output_path) -> None:
    """groupArray stripped LowCardinality, and the served type keeps none (decision 4 changes no LowCardinality)."""
    source = _nodes(Pharmacovigilance)[output_path]
    derived = _nodes(PharmacovigilanceByDrugView)[f'adverse_events[]/{path}']
    assert derived == source
    assert f'adverse_events[]/{path}' not in _low_cardinality(PharmacovigilanceByDrugView)


def test_target_view_ends_with_the_served_id_lists() -> None:
    nodes = _nodes(TargetView)
    assert [f.name for f in dataset_spec(TargetView).fields][-2:] == ['credibleSetIds', 'pharmacogenomicsIds']
    for column in ('credibleSetIds', 'pharmacogenomicsIds'):
        assert not nodes[column].nullable, column
        assert not nodes[f'{column}[]'].nullable, column
    assert nodes['pharmacogenomicsIds[]'].constraints.ge == 0


def test_target_by_region_is_the_location_and_the_id() -> None:
    """`target` is `Tuple(id String)` (David, 2026-11-24): the API reads only its id."""
    nodes = _nodes(TargetByRegionView)
    assert [f.name for f in dataset_spec(TargetByRegionView).fields] == ['chromosome', 'start', 'end', 'target']
    assert [f.name for f in nodes['target'].fields] == ['id']
    assert not nodes['target'].nullable
    assert nodes['chromosome'].dtype == pl.Enum(list(get_args(v.Chromosome)))
    assert discover_models()['target_by_region_view'] is TargetByRegionView


#: the served `transcripts` tuple, in the CAST's field order (the landing's)
TRANSCRIPT_FIELDS = [f.name for f in dataset_spec(Transcript).fields if f.name != 'targetId']


def test_transcript_view_is_the_served_transcript() -> None:
    nodes = _nodes(TranscriptView)
    assert [f.name for f in dataset_spec(TranscriptView).fields] == ['targetId', 'transcripts']
    assert [f.name for f in nodes['transcripts[]'].fields] == TRANSCRIPT_FIELDS
    assert nodes['transcripts'].constraints.min_length == 1
    biotype = nodes['transcripts[]/biotype']
    assert biotype.dtype == pl.Enum(get_args(v.TranscriptBiotype))
    assert not biotype.nullable
    assert 'transcripts[]/biotype' not in _low_cardinality(TranscriptView)
    for field, vocabulary in (('label', v.TranscriptFlagLabel), ('value', v.TranscriptFlagValue)):
        node = nodes[f'transcripts[]/flags[]/{field}']
        assert (node.dtype, node.nullable) == (pl.String(), True), field
        assert f'transcripts[]/flags[]/{field}' not in _low_cardinality(TranscriptView), field
        assert node.constraints.allowed == get_args(vocabulary), field
    assert discover_models()['transcript_view'] is TranscriptView


#: the target_prioritisation columns in the order the served items list them
PRIORITISATION_ORDER = [
    'geneticConstraint',
    'hasHighQualityChemicalProbes',
    'hasLigand',
    'hasPocket',
    'hasSafetyEvent',
    'hasSmallMoleculeBinder',
    'isCancerDriverGene',
    'isInMembrane',
    'isSecreted',
    'maxClinicalStage',
    'mouseKOScore',
    'mouseOrthologMaxIdentityPercentage',
    'paralogMaxIdentityPercentage',
    'tissueDistribution',
    'tissueSpecificity',
    'celltypeSpecificity',
    'celltypeDistribution',
]


def test_target_prioritisation_view_items_are_strings() -> None:
    nodes = _nodes(TargetPrioritisationView)
    assert [f.name for f in dataset_spec(TargetPrioritisationView).fields] == ['targetId', 'items']
    assert [f.name for f in nodes['items[]'].fields] == ['key', 'value']
    key, value = nodes['items[]/key'], nodes['items[]/value']
    assert (key.dtype, value.dtype) == (pl.String(), pl.String())
    assert not {'items[]/key', 'items[]/value'} & _low_cardinality(TargetPrioritisationView)
    assert key.constraints.allowed == (*PRIORITISATION_ORDER, 'geneEssentiality')
    columns = {f.name for f in dataset_spec(TargetPrioritisation).fields} - {'targetId'}
    assert set(PRIORITISATION_ORDER) == columns
    assert nodes['items'].constraints.min_length is None
    assert discover_models()['target_prioritisation_view'] is TargetPrioritisationView


@pytest.mark.parametrize(
    ('view', 'output', 'dropped', 'lists'),
    [
        (StudyView, Study, [], ['credibleSetIds']),
        (VariantView, Variant, ['transcriptConsequences'], ['credibleSetIds', 'pharmacogenomicsIds']),
    ],
    ids=['study', 'variant'],
)
def test_genetics_views_are_their_output_then_the_id_lists(view, output, dropped, lists) -> None:
    """`studies` without the script's `credible_sets_by_study.studyId` (David, 2026-11-25); `variants` as served,
    their transcript consequences in `transcript_consequence_by_variant_view`."""
    kept = [f for f in dataset_spec(output).fields if f.name not in dropped]
    copied = [f for f in dataset_spec(view).fields[: len(kept)] if not _holds_label(view, f.name)]
    assert copied == [f for f in kept if not _holds_label(view, f.name)]
    assert [f.name for f in dataset_spec(view).fields] == [
        *(f.name for f in kept),
        *lists,
        *(label for label in view.labels if '/' not in label),
    ]
    nodes = _nodes(view)
    for column in lists:
        assert not nodes[column].nullable, column
        assert not nodes[f'{column}[]'].nullable, column
    assert nodes['credibleSetIds[]'].constraints.pattern == _nodes(CredibleSet)['id'].constraints.pattern
    assert discover_models()[view.dataset_name] is view


def test_transcript_consequence_by_variant_is_a_consequence_per_row() -> None:
    """The variant id and position, then each `transcriptConsequences[]` field as in `variant`, then the labels."""
    view = TranscriptConsequenceByVariantView
    fields = dataset_spec(view).fields
    consequence = _nodes(Variant)['transcriptConsequences[]'].fields
    assert [f.name for f in fields] == [
        'variantId',
        'idx',
        *(f.name for f in consequence),
        'variantFunctionalConsequenceLabels',
        'targetApprovedSymbol',
    ]
    assert list(fields[2 : 2 + len(consequence)]) == list(consequence)
    assert view.clickhouse is not None
    assert view.clickhouse.order_by == ('variantId', 'idx')
    assert discover_models()[view.dataset_name] is view


def test_colocalisation_by_credible_set_is_a_colocalisation_per_row() -> None:
    view = ColocalisationByCredibleSetView
    nodes = _nodes(view)
    assert [f.name for f in dataset_spec(view).fields] == [
        'credibleSetId',
        'idx',
        'otherCredibleSetId',
        *[f.name for f in dataset_spec(Colocalisation).fields][2:],
        *view.labels,
    ]
    assert nodes['rightStudyType'].dtype == pl.Enum(list(get_args(v.StudyType)))
    assert nodes['chromosome'].dtype == pl.Enum(list(get_args(v.Chromosome)))
    assert view.clickhouse is not None
    assert view.clickhouse.order_by == ('credibleSetId', 'idx')
    # chained: the other set gives the study and lead variant, the study the target and biosample
    assert {c: label.key for c, label in view.labels.items() if label.key != 'otherCredibleSetId'} == {
        **dict.fromkeys(
            ('projectId', 'traitFromSource', 'publicationFirstAuthor', 'condition', 'targetId', 'biosampleId'),
            'studyId',
        ),
        'targetApprovedSymbol': 'targetId',
        'biosampleName': 'biosampleId',
        'biosampleDescription': 'biosampleId',
        'leadReferenceAllele': 'leadVariantId',
        'leadAlternateAllele': 'leadVariantId',
    }
    assert discover_models()['colocalisation_by_credible_set_view'] is view


def test_colocalisation_zstd_names_its_near_unique_columns() -> None:
    serving = ColocalisationByCredibleSetView.clickhouse
    assert serving is not None
    assert serving.zstd <= {f.name for f in dataset_spec(ColocalisationByCredibleSetView).fields}
    assert not serving.zstd & serving.low_cardinality
    assert {'credibleSetId', 'otherCredibleSetId', 'studyId', 'leadVariantId'} <= serving.zstd


def test_colocalisation_method_is_served_as_a_string() -> None:
    """The API decodes a String: never an Enum8; LowCardinality now it is a column."""
    source = _nodes(Colocalisation)['colocalisationMethod']
    node = _nodes(ColocalisationByCredibleSetView)['colocalisationMethod']
    assert source.dtype == pl.Enum(list(get_args(v.ColocalisationMethod)))
    assert (node.dtype, node.nullable) == (pl.String(), False)
    assert 'colocalisationMethod' in _low_cardinality(ColocalisationByCredibleSetView)
    assert node.constraints.allowed == get_args(v.ColocalisationMethod)


def test_l2g_prediction_by_credible_set_is_the_served_shape() -> None:
    nodes = _nodes(L2gPredictionByCredibleSetView)
    assert [f.name for f in dataset_spec(L2gPredictionByCredibleSetView).fields] == ['credibleSetId', 'l2g_predictions']
    assert [f.name for f in nodes['l2g_predictions[]'].fields] == [f.name for f in dataset_spec(L2gPrediction).fields]
    assert [f.name for f in nodes['l2g_predictions[]/features[]'].fields] == ['name', 'value', 'shapValue']
    assert nodes['l2g_predictions'].constraints.min_length == 1
    assert discover_models()['l2g_prediction_by_credible_set_view'] is L2gPredictionByCredibleSetView


def test_l2g_feature_name_is_the_output_s_without_low_cardinality() -> None:
    source = _nodes(L2gPrediction)['features[]/name']
    node = _nodes(L2gPredictionByCredibleSetView)['l2g_predictions[]/features[]/name']
    assert node == source
    assert 'l2g_predictions[]/features[]/name' not in _low_cardinality(L2gPredictionByCredibleSetView)


#: the served columns of the credible-set views, in served order (design "Served DDL"; the API decodes the read
#: models by position)
CREDIBLE_SET_SERVED: dict[type[DatasetModel], list[str]] = {
    CredibleSetView: [
        'credibleSetId', 'studyId', 'studyType', 'chromosome', 'leadVariantId', 'leadPosition', 'leadPValueMantissa',
        'leadPValueExponent', 'leadBeta', 'leadStandardError', 'leadEffectAlleleFrequency', 'leadSampleSize',
        'locusStart', 'locusEnd', 'locusSize', 'fineMappingMethod', 'logBayesFactor', 'confidence', 'purityMeanR2',
        'purityMinR2', 'qualityControls', 'isTransQtl',
    ],
    CredibleSetLocusView: ['credibleSetId', 'locus'],
    StudyCredibleSetView: [
        'studyId', 'credibleSetId', 'leadVariantId', 'leadChromosome', 'leadPosition', 'leadReferenceAllele',
        'leadAlternateAllele', 'pValueMantissa', 'pValueExponent', 'beta', 'fineMappingMethod', 'confidence',
        'locusSize', 'topL2GGeneId', 'topL2GApprovedSymbol', 'topL2GScore',
    ],
    TargetCredibleSetView: [
        'targetId', 'credibleSetId', 'pValueMantissa', 'pValueExponent', 'beta', 'fineMappingMethod', 'confidence',
        'isTransQtl', 'leadVariantId', 'leadChromosome', 'leadPosition', 'leadReferenceAllele', 'leadAlternateAllele',
        'studyId', 'studyType', 'condition', 'biosampleId', 'biosampleName', 'locusSize',
    ],
    VariantCredibleSetView: [
        'studyType', 'variantId', 'credibleSetId', 'posteriorProbability', 'locusSize', 'pValueMantissa',
        'pValueExponent', 'beta', 'fineMappingMethod', 'confidence', 'isTransQtl', 'leadVariantId', 'leadChromosome',
        'leadPosition', 'leadReferenceAllele', 'leadAlternateAllele', 'studyId', 'condition', 'studyTargetId',
        'studyTargetApprovedSymbol', 'biosampleId', 'biosampleName', 'traitFromSource', 'diseases',
        'diseaseTherapeuticAreas', 'topL2GGeneId', 'topL2GApprovedSymbol', 'topL2GScore',
    ],
}  # fmt: skip


@pytest.mark.parametrize('model', list(CREDIBLE_SET_SERVED), ids=lambda m: m.dataset_name)
def test_credible_set_views_are_the_served_columns(model: type[DatasetModel]) -> None:
    assert [f.name for f in dataset_spec(model).fields] == CREDIBLE_SET_SERVED[model]
    assert discover_models()[model.dataset_name] is model


def test_credible_set_view_computed_types() -> None:
    """`isTransQtl` is served UInt8 (has()), `leadPosition` and `locusSize` UInt32."""
    nodes = _nodes(CredibleSetView)
    assert [nodes[c].dtype for c in ('leadPosition', 'locusSize', 'isTransQtl')] == [pl.UInt32, pl.UInt32, pl.UInt8]
    assert (nodes['isTransQtl'].constraints.ge, nodes['isTransQtl'].constraints.le) == (0, 1)
    assert nodes['locusSize'].constraints.ge == 1


def test_locus_rows_are_credible_set_variants() -> None:
    nodes = _nodes(CredibleSetLocusView)
    assert [f.name for f in nodes['locus[]'].fields] == LOCUS_FIELDS
    assert nodes['locus'].constraints.min_length == 1
    element = nodes['locus[]/qualityControls[]']
    assert element.dtype == pl.Enum(get_args(v.VariantQualityControl))
    assert 'locus[]/qualityControls[]' not in _low_cardinality(CredibleSetLocusView)


def test_read_model_defaults_and_low_cardinality() -> None:
    """The scripts' LEFT JOIN defaults: alleles and the target page's biosample name '' (non-null); the variant
    page's biosample name, the symbols and the top L2G null; `any()` stripped LowCardinality from the variant page's
    condition."""
    study, target, variant = _nodes(StudyCredibleSetView), _nodes(TargetCredibleSetView), _nodes(VariantCredibleSetView)
    for nodes in (study, target, variant):
        for allele in ('leadReferenceAllele', 'leadAlternateAllele'):
            assert (nodes[allele].nullable, nodes[allele].constraints.pattern) == (False, None), allele
    assert (target['biosampleName'].nullable, target['biosampleName'].constraints.min_length) == (False, None)
    assert variant['biosampleName'].nullable
    assert 'condition' in _low_cardinality(TargetCredibleSetView)
    assert 'condition' not in _low_cardinality(VariantCredibleSetView)
    assert not variant['traitFromSource'].nullable
    for nodes in (study, variant):
        assert all(nodes[c].nullable for c in ('topL2GGeneId', 'topL2GApprovedSymbol', 'topL2GScore'))


@pytest.mark.parametrize('name', sorted(discover_datasets(VIEWS_PACKAGE)))
def test_a_view_is_named_view(name):
    """A view's `dataset_name` ends in `_view`, its module is named after it and its class ends in `View`."""
    model = discover_datasets(VIEWS_PACKAGE)[name]
    assert name.endswith('_view')
    module = 'evidence_views' if model in EVIDENCE_VIEWS else name
    assert model.__module__ == f'{VIEWS_PACKAGE}.{module}'
    assert model.__name__.endswith('View')
