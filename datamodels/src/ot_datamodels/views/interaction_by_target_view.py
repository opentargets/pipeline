"""Interactions by target: the `interaction_by_target_view` view (pts `interaction_by_target`).

One row per interaction, by `targetA` then `idx`, its position in `interaction` order among the target's interactions,
each with its evidence in `interaction_evidence` order, in the served column order and types.
"""

from typing import Annotated, ClassVar

import polars as pl
from pydantic import Field

from ot_datamodels import DatasetModel, PolarsDtype, PrimaryKey, StructModel
from ot_datamodels.derive import from_output
from ot_datamodels.outputs.interaction import Interaction, SpeciesA, SpeciesB
from ot_datamodels.outputs.interaction_evidence import InteractionEvidence, InteractionResources
from ot_datamodels.serving import Serving
from ot_datamodels.vocabularies import InteractionSource, SpeciesMnemonic, SpeciesScientificName

# IntAct's negative pseudo-taxids (-1 in vitro ... -4 in vivo) are served wrapped, x mod 2^32
_TaxonId = int
_UINT32_MAX = 4294967295

TargetA = from_output(Interaction, 'targetA', primary_key=True)
IntA = from_output(Interaction, 'intA')
TargetB = from_output(Interaction, 'targetB')
IntB = from_output(Interaction, 'intB')
Scoring = from_output(Interaction, 'scoring')
Count = from_output(Interaction, 'count')
SourceDatabase = from_output(Interaction, 'sourceDatabase')
SpeciesATaxonId = from_output(SpeciesA, 'taxonId')
EvidenceScore = from_output(InteractionEvidence, 'evidenceScore')
ExpansionMethodMiIdentifier = from_output(InteractionEvidence, 'expansionMethodMiIdentifier')
ExpansionMethodShortName = from_output(InteractionEvidence, 'expansionMethodShortName')
HostOrganismScientificName = from_output(InteractionEvidence, 'hostOrganismScientificName')
InteractionDetectionMethodMiIdentifier = from_output(InteractionEvidence, 'interactionDetectionMethodMiIdentifier')
InteractionDetectionMethodShortName = from_output(InteractionEvidence, 'interactionDetectionMethodShortName')
InteractionIdentifier = from_output(InteractionEvidence, 'interactionIdentifier')
InteractionTypeMiIdentifier = from_output(InteractionEvidence, 'interactionTypeMiIdentifier')
InteractionTypeShortName = from_output(InteractionEvidence, 'interactionTypeShortName')
ParticipantDetectionMethodA = from_output(InteractionEvidence, 'participantDetectionMethodA')
ParticipantDetectionMethodB = from_output(InteractionEvidence, 'participantDetectionMethodB')
PubmedId = from_output(InteractionEvidence, 'pubmedId')


def _description(model: type[StructModel | DatasetModel], field: str) -> str:
    description = model.model_fields[field].description
    assert description is not None
    return description


class InteractionByTargetResources(StructModel):
    """`evidences[].interactionResources`."""

    databaseVersion: str = Field(min_length=1, description=_description(InteractionResources, 'databaseVersion'))
    sourceDatabase: InteractionSource = Field(description=_description(InteractionResources, 'sourceDatabase'))


class InteractionByTargetEvidence(StructModel):
    """`evidences[]`."""

    evidenceScore: EvidenceScore
    expansionMethodMiIdentifier: ExpansionMethodMiIdentifier
    expansionMethodShortName: ExpansionMethodShortName
    hostOrganismScientificName: HostOrganismScientificName
    hostOrganismTaxId: _TaxonId | None = Field(
        ge=0, le=_UINT32_MAX, description=_description(InteractionEvidence, 'hostOrganismTaxId')
    )
    interactionDetectionMethodMiIdentifier: InteractionDetectionMethodMiIdentifier
    interactionDetectionMethodShortName: InteractionDetectionMethodShortName
    interactionIdentifier: InteractionIdentifier
    interactionResources: InteractionByTargetResources = Field(
        description=_description(InteractionEvidence, 'interactionResources')
    )
    interactionTypeMiIdentifier: InteractionTypeMiIdentifier
    interactionTypeShortName: InteractionTypeShortName
    participantDetectionMethodA: ParticipantDetectionMethodA
    participantDetectionMethodB: ParticipantDetectionMethodB
    pubmedId: PubmedId


class InteractionByTargetSpeciesA(StructModel):
    """`speciesA`."""

    mnemonic: SpeciesMnemonic = Field(description=_description(SpeciesA, 'mnemonic'))
    scientificName: SpeciesScientificName = Field(description=_description(SpeciesA, 'scientificName'))
    taxonId: SpeciesATaxonId


class InteractionByTargetSpeciesB(StructModel):
    """`speciesB`."""

    mnemonic: str = Field(min_length=1, description=_description(SpeciesB, 'mnemonic'))
    scientificName: str | None = Field(min_length=1, description=_description(SpeciesB, 'scientificName'))
    taxonId: _TaxonId | None = Field(ge=0, le=_UINT32_MAX, description=_description(SpeciesB, 'taxonId'))


_INTERACTION = Interaction.example
_EVIDENCE = InteractionEvidence.example


class InteractionByTargetView(DatasetModel):
    """Interactions by target."""

    dataset_name: ClassVar[str] = 'interaction_by_target_view'
    dataset_title: ClassVar[str] = 'Interactions by target'
    dataset_description: ClassVar[str] = (
        'Molecular interactions as served, one row per interaction by target A, with its evidence nested in'
    )
    clickhouse: ClassVar[Serving | None] = Serving(engine='mergetree', order_by=('targetA', 'idx'))
    example: ClassVar[dict] = {
        'targetA': _INTERACTION['targetA'],
        'idx': 1,
        **{c: _INTERACTION[c] for c in ('intA', 'targetB', 'intB', 'intABiologicalRole', 'intBBiologicalRole')},
        **{c: _INTERACTION[c] for c in ('scoring', 'count', 'sourceDatabase', 'speciesA', 'speciesB')},
        'evidences': [{c: _EVIDENCE[c] for c in InteractionByTargetEvidence.model_fields}],
    }

    targetA: TargetA
    idx: Annotated[int, PrimaryKey(), PolarsDtype(pl.UInt32)] = Field(
        ge=1, description="Position of the interaction among target A's, in interaction dataset order, from 1"
    )
    intA: IntA
    targetB: TargetB
    intB: IntB
    intABiologicalRole: str = Field(min_length=1, description=_description(Interaction, 'intABiologicalRole'))
    intBBiologicalRole: str = Field(min_length=1, description=_description(Interaction, 'intBBiologicalRole'))
    scoring: Scoring
    count: Count
    sourceDatabase: SourceDatabase
    speciesA: InteractionByTargetSpeciesA = Field(description=_description(Interaction, 'speciesA'))
    speciesB: InteractionByTargetSpeciesB = Field(description=_description(Interaction, 'speciesB'))
    evidences: list[InteractionByTargetEvidence] = Field(
        min_length=1, description='Evidence supporting the interaction'
    )
