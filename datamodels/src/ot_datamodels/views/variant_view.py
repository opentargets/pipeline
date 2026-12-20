"""Variant view: the `variant_view` view (pts `variant_view`).

Every variant row with the ids of the credible sets it is in and of the pharmacogenomics records naming it, then the
label of its most severe consequence; each transcript consequence holds its consequence labels and its target's
symbol.
"""

from collections.abc import Mapping
from typing import Annotated, ClassVar

from pydantic import Field

from ot_datamodels import Label
from ot_datamodels.derive import label_annotation, labelled, labelled_example
from ot_datamodels.outputs.patterns import MD5_HEX
from ot_datamodels.outputs.so import So
from ot_datamodels.outputs.target import Target
from ot_datamodels.outputs.variant import Variant
from ot_datamodels.serving import Serving

LABELS: Mapping[str, Label] = {
    'mostSevereConsequenceLabel': Label(So, 'label', 'mostSevereConsequenceId'),
    'transcriptConsequences[]/variantFunctionalConsequenceLabels': Label(
        So, 'label', 'transcriptConsequences[]/variantFunctionalConsequenceIds[]'
    ),
    'transcriptConsequences[]/targetApprovedSymbol': Label(
        Target, 'approvedSymbol', 'transcriptConsequences[]/targetId'
    ),
}
MostSevereConsequenceLabel = label_annotation(LABELS['mostSevereConsequenceLabel'], 'mostSevereConsequenceLabel')
TranscriptConsequences = labelled(Variant, 'transcriptConsequences', LABELS)

# list elements, so not `from_output`; tests/test_views.py checks them against credible_set.id and
# pharmacogenomics.pharmacogenomicsId
_CredibleSetId = Annotated[str, Field(pattern=MD5_HEX)]
_PharmacogenomicsId = Annotated[int, Field(ge=0)]


class VariantView(Variant):
    """Variant view."""

    dataset_name: ClassVar[str] = 'variant_view'
    dataset_title: ClassVar[str] = 'Variant view'
    dataset_description: ClassVar[str] = (
        'Variants with the identifiers of their credible sets and pharmacogenomics records nested in'
    )
    clickhouse: ClassVar[Serving | None] = Serving(
        engine='rocksdb', low_cardinality=frozenset({
            'mostSevereConsequenceLabel',
            'transcriptConsequences[]/variantFunctionalConsequenceLabels[]',
            'transcriptConsequences[]/targetApprovedSymbol',
        })
    )
    example: ClassVar[dict] = labelled_example(
        Variant.example | {'credibleSetIds': ['0002c80bb07a1c4ab11e5b6d2c9e0d6c'], 'pharmacogenomicsIds': [1]}, LABELS
    )
    labels: ClassVar[Mapping[str, Label]] = LABELS

    credibleSetIds: list[_CredibleSetId] = Field(description='Credible sets the variant is in, sorted')
    pharmacogenomicsIds: list[_PharmacogenomicsId] = Field(
        description='pharmacogenomicsId of the pharmacogenomics records naming the variant, ascending'
    )
    transcriptConsequences: TranscriptConsequences
    mostSevereConsequenceLabel: MostSevereConsequenceLabel
