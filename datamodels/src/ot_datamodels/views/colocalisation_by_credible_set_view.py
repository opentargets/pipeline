"""Colocalisation by credible set: the `colocalisation_by_credible_set_view` view (pts `colocalisation_view`).

One row per colocalisation a credible set takes part in, from either side: an output row as is (`leftLocusId` as
`credibleSetId`) and swapped (`rightLocusId` as `credibleSetId`, `rightStudyType` `gwas`, the left set's type).
Repeated tuples are served once. `idx` numbers a credible set's rows from 1 in the order of their fields
(`otherCredibleSetId`, `rightStudyType` and `chromosome` in vocabulary order, `colocalisationMethod`, then the
statistics, nulls last). The labels describe the other credible set: its lead variant and study, the study's target
and biosample, and the lead variant's alleles.
"""

from collections.abc import Mapping
from typing import Annotated, ClassVar

import polars as pl
from pydantic import Field

from ot_datamodels import DatasetModel, Label, PolarsDtype, PrimaryKey
from ot_datamodels.derive import from_output, label_annotation, labelled_example
from ot_datamodels.outputs.biosample import Biosample
from ot_datamodels.outputs.colocalisation import Colocalisation
from ot_datamodels.outputs.study import Study
from ot_datamodels.outputs.target import Target
from ot_datamodels.outputs.variant import Variant
from ot_datamodels.serving import Serving
from ot_datamodels.views.credible_set_view import CredibleSetView
from ot_datamodels.vocabularies import ColocalisationMethod

LABELS: Mapping[str, Label] = {
    **{
        column: Label(CredibleSetView, field, 'otherCredibleSetId', low_cardinality=False)
        for column, field in (
            ('studyId', 'studyId'),
            ('isTransQtl', 'isTransQtl'),
            ('leadVariantId', 'leadVariantId'),
            ('leadChromosome', 'chromosome'),
            ('leadPosition', 'leadPosition'),
            ('pValueMantissa', 'leadPValueMantissa'),
            ('pValueExponent', 'leadPValueExponent'),
        )
    },
    **{
        column: Label(Study, field, 'studyId')
        for column, field in (
            ('projectId', 'projectId'),
            ('traitFromSource', 'traitFromSource'),
            ('publicationFirstAuthor', 'publicationFirstAuthor'),
            ('condition', 'condition'),
            ('targetId', 'geneId'),
            ('biosampleId', 'biosampleFromSourceId'),
        )
    },
    'targetApprovedSymbol': Label(Target, 'approvedSymbol', 'targetId'),
    'biosampleName': Label(Biosample, 'biosampleName', 'biosampleId'),
    'biosampleDescription': Label(Biosample, 'description', 'biosampleId'),
    'leadReferenceAllele': Label(Variant, 'referenceAllele', 'leadVariantId'),
    'leadAlternateAllele': Label(Variant, 'alternateAllele', 'leadVariantId'),
}
#: the near-unique columns, ZSTD-compressed: LowCardinality does not shrink them
ZSTD = frozenset({
    'credibleSetId',
    'idx',
    'otherCredibleSetId',
    'numberColocalisingVariants',
    'h3',
    'h4',
    'clpp',
    'betaRatioSignAverage',
    'studyId',
    'leadVariantId',
    'leadPosition',
    'pValueMantissa',
    'pValueExponent',
})

CredibleSetId = from_output(Colocalisation, 'leftLocusId', primary_key=True)
OtherCredibleSetId = from_output(Colocalisation, 'rightLocusId')
RightStudyType = from_output(Colocalisation, 'rightStudyType')
ColocChromosome = from_output(Colocalisation, 'chromosome')
NumberColocalisingVariants = from_output(Colocalisation, 'numberColocalisingVariants')
H3 = from_output(Colocalisation, 'h3')
H4 = from_output(Colocalisation, 'h4')
Clpp = from_output(Colocalisation, 'clpp')
BetaRatioSignAverage = from_output(Colocalisation, 'betaRatioSignAverage')
StudyId = label_annotation(LABELS['studyId'])
IsTransQtl = label_annotation(LABELS['isTransQtl'])
LeadVariantId = label_annotation(LABELS['leadVariantId'])
LeadChromosome = label_annotation(LABELS['leadChromosome'])
LeadPosition = label_annotation(LABELS['leadPosition'])
PValueMantissa = label_annotation(LABELS['pValueMantissa'])
PValueExponent = label_annotation(LABELS['pValueExponent'])
ProjectId = label_annotation(LABELS['projectId'])
TraitFromSource = label_annotation(LABELS['traitFromSource'])
PublicationFirstAuthor = label_annotation(LABELS['publicationFirstAuthor'])
Condition = label_annotation(LABELS['condition'])
TargetId = label_annotation(LABELS['targetId'])
BiosampleId = label_annotation(LABELS['biosampleId'])
TargetApprovedSymbol = label_annotation(LABELS['targetApprovedSymbol'])
BiosampleName = label_annotation(LABELS['biosampleName'])
BiosampleDescription = label_annotation(LABELS['biosampleDescription'])
LeadReferenceAllele = label_annotation(LABELS['leadReferenceAllele'])
LeadAlternateAllele = label_annotation(LABELS['leadAlternateAllele'])

_EXAMPLE = Colocalisation.example
_METHOD = Colocalisation.model_fields['colocalisationMethod'].description


class ColocalisationByCredibleSetView(DatasetModel):
    """Colocalisation by credible set."""

    dataset_name: ClassVar[str] = 'colocalisation_by_credible_set_view'
    dataset_title: ClassVar[str] = 'Colocalisation by credible set'
    dataset_description: ClassVar[str] = (
        'The colocalisations of each credible set, from either side, one row per colocalisation with the other set'
    )
    dataset_tags: ClassVar[tuple[str, ...]] = ('Genetics',)
    clickhouse: ClassVar[Serving | None] = Serving(
        engine='mergetree',
        order_by=('credibleSetId', 'idx'),
        low_cardinality=frozenset({'colocalisationMethod', *(c for c, lb in LABELS.items() if lb.low_cardinality)}),
        zstd=ZSTD,
    )
    example: ClassVar[dict] = labelled_example(
        {
            'credibleSetId': _EXAMPLE['leftLocusId'],
            'idx': 1,
            'otherCredibleSetId': _EXAMPLE['rightLocusId'],
            **{k: _EXAMPLE[k] for k in list(_EXAMPLE)[2:]},
        },
        LABELS,
    )
    labels: ClassVar[Mapping[str, Label]] = LABELS

    credibleSetId: CredibleSetId
    idx: Annotated[int, PrimaryKey(), PolarsDtype(pl.UInt32)] = Field(
        ge=1, description="Position of the colocalisation among the credible set's, in the order of its fields, from 1"
    )
    otherCredibleSetId: OtherCredibleSetId
    rightStudyType: RightStudyType
    chromosome: ColocChromosome
    colocalisationMethod: ColocalisationMethod = Field(description=_METHOD)
    numberColocalisingVariants: NumberColocalisingVariants
    h3: H3
    h4: H4
    clpp: Clpp
    betaRatioSignAverage: BetaRatioSignAverage
    studyId: StudyId
    isTransQtl: IsTransQtl
    leadVariantId: LeadVariantId
    leadChromosome: LeadChromosome
    leadPosition: LeadPosition
    pValueMantissa: PValueMantissa
    pValueExponent: PValueExponent
    projectId: ProjectId
    traitFromSource: TraitFromSource
    publicationFirstAuthor: PublicationFirstAuthor
    condition: Condition
    targetId: TargetId
    biosampleId: BiosampleId
    targetApprovedSymbol: TargetApprovedSymbol
    biosampleName: BiosampleName
    biosampleDescription: BiosampleDescription
    leadReferenceAllele: LeadReferenceAllele
    leadAlternateAllele: LeadAlternateAllele
