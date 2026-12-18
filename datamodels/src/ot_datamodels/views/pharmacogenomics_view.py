"""Drug/Target - pharmacogenetics view: the `pharmacogenomics_view` view (pts `copy_view`).

A copy of `pharmacogenomics`, then each row's target symbol and variant consequence label, served from ClickHouse.
"""

from collections.abc import Mapping
from typing import ClassVar

from ot_datamodels import Label, from_output
from ot_datamodels.outputs.pharmacogenomics import Pharmacogenomics
from ot_datamodels.outputs.so import So
from ot_datamodels.outputs.target import Target
from ot_datamodels.serving import Serving

TargetApprovedSymbol = from_output(Target, 'approvedSymbol', nullable=True)
VariantFunctionalConsequenceLabel = from_output(So, 'label', nullable=True)


class PharmacogenomicsView(Pharmacogenomics):
    """Drug/Target - pharmacogenetics view."""

    dataset_name: ClassVar[str] = 'pharmacogenomics_view'
    dataset_title: ClassVar[str] = 'Drug/Target - pharmacogenetics view'
    dataset_description: ClassVar[str] = Pharmacogenomics.dataset_description
    clickhouse: ClassVar[Serving | None] = Serving(
        engine='rocksdb',
        low_cardinality=frozenset({
            'drugs[]/drugFromSource',
            'drugs[]/drugId',
            'targetApprovedSymbol',
            'variantFunctionalConsequenceLabel',
        }),
    )
    example: ClassVar[dict] = Pharmacogenomics.example | {
        'targetApprovedSymbol': Target.example['approvedSymbol'],
        'variantFunctionalConsequenceLabel': So.example['label'],
    }
    labels: ClassVar[Mapping[str, Label]] = {
        'targetApprovedSymbol': Label(Target, 'approvedSymbol', 'targetFromSourceId'),
        'variantFunctionalConsequenceLabel': Label(So, 'label', 'variantFunctionalConsequenceId'),
    }

    targetApprovedSymbol: TargetApprovedSymbol
    variantFunctionalConsequenceLabel: VariantFunctionalConsequenceLabel
