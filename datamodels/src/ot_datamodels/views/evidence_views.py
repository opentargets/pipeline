"""The evidence views, one per source, generated from the `evidence_*` outputs (pts `evidence_view`).

For each output `evidence_<source>`, `evidence_<source>_view` is the whole output (a subclass of it) followed by
`LABELS`, the disease name and target symbol of each row, MergeTree on `(diseaseId, targetId, score)`. An output with
a `variantId` column also has the projection `by_variant`, its rows by `(variantId, score)`.

A query filtering, sorting and paging on the sort key reads the other columns for the page's rows only, so one
table serves both the paging and the rows. Each table holds one source, so `datasourceId` is in no sort key. Each
class is bound to a module global of its own name, which discovery finds; the classes are listed in
`EVIDENCE_VIEWS`.
"""

from collections.abc import Mapping
from typing import Any

from ot_datamodels.base import DatasetModel
from ot_datamodels.derive import from_output
from ot_datamodels.discovery import discover_datasets
from ot_datamodels.outputs.disease import Disease
from ot_datamodels.outputs.target import Target
from ot_datamodels.serving import Serving

#: the label columns, after the output's: column -> (the output, its field, the evidence column it labels); null when
#: the label's output has no row for the id
LABELS: Mapping[str, tuple[type[DatasetModel], str, str]] = {
    'diseaseName': (Disease, 'name', 'diseaseId'),
    'targetApprovedSymbol': (Target, 'approvedSymbol', 'targetId'),
}

#: the sort order of every evidence view
ORDER_BY = ('diseaseId', 'targetId', 'score')

#: the projection of an output with a `variantId` column
BY_VARIANT = ('by_variant', ('variantId', 'score'))

#: the strings served as LowCardinality: the ids and the labels
LOW_CARDINALITY = frozenset({'diseaseId', 'targetId', *LABELS})


def _class_name(dataset_name: str) -> str:
    return ''.join(part.capitalize() for part in dataset_name.split('_'))


def _view(output: type[DatasetModel]) -> type[DatasetModel]:
    name = f'{output.dataset_name}_view'
    annotations: dict[str, Any] = {
        label: from_output(model, field, nullable=True) for label, (model, field, _) in LABELS.items()
    }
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
            'example': output.example | {label: model.example[field] for label, (model, field, _) in LABELS.items()},
            'clickhouse': Serving(
                engine='mergetree', order_by=ORDER_BY, projections=projections, low_cardinality=LOW_CARDINALITY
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
