"""Enhancer to gene view: the `enhancer_to_gene_view` view (pts `copy_view`).

A copy of `enhancer_to_gene`, then each row's target symbol and biosample name, served from ClickHouse.
"""

from collections.abc import Mapping
from typing import ClassVar

from ot_datamodels import Label
from ot_datamodels.derive import label_annotation
from ot_datamodels.outputs.biosample import Biosample
from ot_datamodels.outputs.enhancer_to_gene import EnhancerToGene
from ot_datamodels.outputs.target import Target
from ot_datamodels.serving import Serving

LABELS: Mapping[str, Label] = {
    'targetApprovedSymbol': Label(Target, 'approvedSymbol', 'geneId'),
    'biosampleDisplayName': Label(Biosample, 'biosampleName', 'biosampleId'),
}
TargetApprovedSymbol = label_annotation(LABELS['targetApprovedSymbol'])
BiosampleDisplayName = label_annotation(LABELS['biosampleDisplayName'])


class EnhancerToGeneView(EnhancerToGene):
    """Enhancer to gene view."""

    dataset_name: ClassVar[str] = 'enhancer_to_gene_view'
    dataset_title: ClassVar[str] = 'Enhancer to gene view'
    dataset_description: ClassVar[str] = EnhancerToGene.dataset_description
    clickhouse: ClassVar[Serving | None] = Serving(
        engine='mergetree',
        order_by=('chromosome', 'start', 'end'),
        low_cardinality=frozenset({
            'resourceScore[]/name',
            'biosampleName',
            'biosampleId',
            'targetApprovedSymbol',
            'biosampleDisplayName',
        }),
    )
    example: ClassVar[dict] = EnhancerToGene.example | {
        'targetApprovedSymbol': Target.example['approvedSymbol'],
        'biosampleDisplayName': Biosample.example['biosampleName'],
    }
    labels: ClassVar[Mapping[str, Label]] = LABELS

    targetApprovedSymbol: TargetApprovedSymbol
    biosampleDisplayName: BiosampleDisplayName
