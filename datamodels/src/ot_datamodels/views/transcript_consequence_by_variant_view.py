"""Transcript consequences by variant: the `transcript_consequence_by_variant_view` view (pts `variant_view`).

One row per transcript consequence, by `variantId` then `idx`, its position in the variant's `transcriptConsequences`,
with the labels of its consequences and its target's symbol.
"""

from collections.abc import Mapping
from typing import Annotated, ClassVar

import polars as pl
from pydantic import Field

from ot_datamodels import DatasetModel, Label, PolarsDtype, PrimaryKey
from ot_datamodels.derive import from_output, label_annotation, labelled_example
from ot_datamodels.outputs.so import So
from ot_datamodels.outputs.target import Target
from ot_datamodels.outputs.variant import TranscriptConsequences, Variant
from ot_datamodels.serving import Serving

LABELS: Mapping[str, Label] = {
    'variantFunctionalConsequenceLabels': Label(So, 'label', 'variantFunctionalConsequenceIds[]'),
    'targetApprovedSymbol': Label(Target, 'approvedSymbol', 'targetId'),
}
VariantFunctionalConsequenceLabels = label_annotation(
    LABELS['variantFunctionalConsequenceLabels'], 'variantFunctionalConsequenceLabels'
)
TargetApprovedSymbol = label_annotation(LABELS['targetApprovedSymbol'], 'targetApprovedSymbol')

VariantId = from_output(Variant, 'variantId', primary_key=True)
VariantFunctionalConsequenceIds = from_output(TranscriptConsequences, 'variantFunctionalConsequenceIds')
AminoAcidChange = from_output(TranscriptConsequences, 'aminoAcidChange')
UniprotAccessions = from_output(TranscriptConsequences, 'uniprotAccessions')
IsEnsemblCanonical = from_output(TranscriptConsequences, 'isEnsemblCanonical')
Codons = from_output(TranscriptConsequences, 'codons')
DistanceFromFootprint = from_output(TranscriptConsequences, 'distanceFromFootprint')
DistanceFromTss = from_output(TranscriptConsequences, 'distanceFromTss')
Appris = from_output(TranscriptConsequences, 'appris')
ManeSelect = from_output(TranscriptConsequences, 'maneSelect')
TargetId = from_output(TranscriptConsequences, 'targetId')
Impact = from_output(TranscriptConsequences, 'impact')
LofteePrediction = from_output(TranscriptConsequences, 'lofteePrediction')
ConsequenceScore = from_output(TranscriptConsequences, 'consequenceScore')
TranscriptIndex = from_output(TranscriptConsequences, 'transcriptIndex')
ApprovedSymbol = from_output(TranscriptConsequences, 'approvedSymbol')
Biotype = from_output(TranscriptConsequences, 'biotype')
TranscriptId = from_output(TranscriptConsequences, 'transcriptId')


class TranscriptConsequenceByVariantView(DatasetModel):
    """Transcript consequences by variant."""

    dataset_name: ClassVar[str] = 'transcript_consequence_by_variant_view'
    dataset_title: ClassVar[str] = 'Transcript consequences by variant'
    dataset_description: ClassVar[str] = (
        'Predicted consequences of each variant on its transcripts, one row per transcript consequence by variant'
    )
    clickhouse: ClassVar[Serving | None] = Serving(
        engine='mergetree',
        order_by=('variantId', 'idx'),
        low_cardinality=frozenset({'variantFunctionalConsequenceLabels[]', 'targetApprovedSymbol'}),
    )
    example: ClassVar[dict] = labelled_example(
        {'variantId': Variant.example['variantId'], 'idx': 1, **Variant.example['transcriptConsequences'][0]}, LABELS
    )
    labels: ClassVar[Mapping[str, Label]] = LABELS

    variantId: VariantId
    idx: Annotated[int, PrimaryKey(), PolarsDtype(pl.UInt32)] = Field(
        ge=1, description="Position of the transcript consequence in the variant's, from 1"
    )
    variantFunctionalConsequenceIds: VariantFunctionalConsequenceIds
    aminoAcidChange: AminoAcidChange
    uniprotAccessions: UniprotAccessions
    isEnsemblCanonical: IsEnsemblCanonical
    codons: Codons
    distanceFromFootprint: DistanceFromFootprint
    distanceFromTss: DistanceFromTss
    appris: Appris
    maneSelect: ManeSelect
    targetId: TargetId
    impact: Impact
    lofteePrediction: LofteePrediction
    consequenceScore: ConsequenceScore
    transcriptIndex: TranscriptIndex
    approvedSymbol: ApprovedSymbol
    biotype: Biotype
    transcriptId: TranscriptId
    variantFunctionalConsequenceLabels: VariantFunctionalConsequenceLabels
    targetApprovedSymbol: TargetApprovedSymbol
