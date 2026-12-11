"""Generate one `open_search_load` per index of the product.

The indices come from `pos.opensearch_indices`: the search models', croissant's and the metadata's.
"""

from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report

from pos.opensearch_indices import indices
from pos.tasks.open_search_load import OpenSearchLoadSpec


class OpenSearchLoadIndicesSpec(Spec):
    """Configuration fields for the load indices task: those of `open_search_load` but `dataset`, and the product."""

    json_parent: str
    prefix: str
    product: str
    es_host: str = 'localhost'
    es_port: int = 9200


def load_spec(spec: OpenSearchLoadIndicesSpec, dataset: str) -> OpenSearchLoadSpec:
    """The `open_search_load` of one dataset's index."""
    fields = spec.model_dump(include=set(OpenSearchLoadSpec.model_fields) - {'name', 'requires', 'dataset'})
    return OpenSearchLoadSpec(name=f'open_search_load dataset {dataset}', dataset=dataset, **fields)


class OpenSearchLoadIndices(Task):
    def __init__(self, spec: OpenSearchLoadIndicesSpec, context: TaskContext) -> None:
        super().__init__(spec, context)
        self.spec: OpenSearchLoadIndicesSpec
        self._datasets = list(indices(self.spec.product))

    @report
    def run(self) -> Task:
        self.context.add_specs([load_spec(self.spec, dataset) for dataset in self._datasets])
        return self
