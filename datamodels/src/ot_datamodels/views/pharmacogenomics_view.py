"""Drug/Target - pharmacogenetics view: the `pharmacogenomics_view` view (pts `copy_view`).

A copy of `pharmacogenomics`, then the label of each row's variant consequence, served from ClickHouse.
"""

from collections.abc import Mapping
from typing import ClassVar

from ot_datamodels import Label, from_output
from ot_datamodels.outputs.pharmacogenomics import Pharmacogenomics
from ot_datamodels.outputs.so import So
from ot_datamodels.serving import Serving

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
            'variantFunctionalConsequenceLabel',
        }),
    )
    example: ClassVar[dict] = Pharmacogenomics.example | {'variantFunctionalConsequenceLabel': So.example['label']}
    labels: ClassVar[Mapping[str, Label]] = {
        'variantFunctionalConsequenceLabel': Label(So, 'label', 'variantFunctionalConsequenceId'),
    }

    variantFunctionalConsequenceLabel: VariantFunctionalConsequenceLabel
