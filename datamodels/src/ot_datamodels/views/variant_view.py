"""Variant view: the `variant_view` view (pts `variant_view`).

Every variant row without its transcript consequences, served in `transcript_consequence_by_variant_view`, with the
ids of the credible sets it is in and of the pharmacogenomics records naming it, then the label of its most severe
consequence.
"""

from collections.abc import Mapping
from typing import Annotated, ClassVar

from pydantic import Field

from ot_datamodels import DatasetModel, Label
from ot_datamodels.derive import from_output, label_annotation, labelled_example
from ot_datamodels.outputs.patterns import MD5_HEX
from ot_datamodels.outputs.so import So
from ot_datamodels.outputs.variant import Variant
from ot_datamodels.serving import Serving

LABELS: Mapping[str, Label] = {'mostSevereConsequenceLabel': Label(So, 'label', 'mostSevereConsequenceId')}
MostSevereConsequenceLabel = label_annotation(LABELS['mostSevereConsequenceLabel'], 'mostSevereConsequenceLabel')

VariantId = from_output(Variant, 'variantId', primary_key=True)
Chromosome = from_output(Variant, 'chromosome')
Position = from_output(Variant, 'position')
ReferenceAllele = from_output(Variant, 'referenceAllele')
AlternateAllele = from_output(Variant, 'alternateAllele')
VariantEffect = from_output(Variant, 'variantEffect')
MostSevereConsequenceId = from_output(Variant, 'mostSevereConsequenceId')
RsIds = from_output(Variant, 'rsIds')
HgvsId = from_output(Variant, 'hgvsId')
AlleleFrequencies = from_output(Variant, 'alleleFrequencies')
DbXrefs = from_output(Variant, 'dbXrefs')
VariantDescription = from_output(Variant, 'variantDescription')

# list elements, so not `from_output`; tests/test_views.py checks them against credible_set.id and
# pharmacogenomics.pharmacogenomicsId
_CredibleSetId = Annotated[str, Field(pattern=MD5_HEX)]
_PharmacogenomicsId = Annotated[int, Field(ge=0)]


class VariantView(DatasetModel):
    """Variant view."""

    dataset_name: ClassVar[str] = 'variant_view'
    dataset_title: ClassVar[str] = 'Variant view'
    dataset_description: ClassVar[str] = (
        'Variants with the identifiers of their credible sets and pharmacogenomics records nested in, '
        'without their transcript consequences'
    )
    clickhouse: ClassVar[Serving | None] = Serving(
        engine='rocksdb', low_cardinality=frozenset({'mostSevereConsequenceLabel'})
    )
    example: ClassVar[dict] = labelled_example(
        {k: v for k, v in Variant.example.items() if k != 'transcriptConsequences'}
        | {'credibleSetIds': ['0002c80bb07a1c4ab11e5b6d2c9e0d6c'], 'pharmacogenomicsIds': [1]},
        LABELS,
    )
    labels: ClassVar[Mapping[str, Label]] = LABELS

    variantId: VariantId
    chromosome: Chromosome
    position: Position
    referenceAllele: ReferenceAllele
    alternateAllele: AlternateAllele
    variantEffect: VariantEffect
    mostSevereConsequenceId: MostSevereConsequenceId
    rsIds: RsIds
    hgvsId: HgvsId
    alleleFrequencies: AlleleFrequencies
    dbXrefs: DbXrefs
    variantDescription: VariantDescription
    credibleSetIds: list[_CredibleSetId] = Field(description='Credible sets the variant is in, sorted')
    pharmacogenomicsIds: list[_PharmacogenomicsId] = Field(
        description='pharmacogenomicsId of the pharmacogenomics records naming the variant, ascending'
    )
    mostSevereConsequenceLabel: MostSevereConsequenceLabel
