"""Generate an `open_search_create_index` and an `open_search_load` per index of the product.

The indices come from `pos.opensearch_indices`: the export models', and croissant's.
"""

from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report

from pos.opensearch_indices import indices
from pos.tasks.open_search_create_index import OpenSearchCreateIndexSpec
from pos.tasks.open_search_load import OpenSearchLoadSpec


class OpenSearchLoadIndicesSpec(Spec):
    """Configuration fields for the load indices task: those of `open_search_load` but `dataset`, and the product."""

    json_parent: str
    prefix: str
    product: str
    es_host: str = 'localhost'
    es_port: int = 9200


def index_specs(spec: OpenSearchLoadIndicesSpec, dataset: str) -> list[Spec]:
    """The create-index and load tasks of one dataset's index, the load after the create."""
    create = OpenSearchCreateIndexSpec(
        name=f'open_search_create_index {dataset}',
        dataset=dataset,
        prefix=spec.prefix,
        es_host=spec.es_host,
        es_port=spec.es_port,
    )
    load = OpenSearchLoadSpec(
        name=f'open_search_load dataset {dataset}',
        requires=[create.name],
        dataset=dataset,
        json_parent=spec.json_parent,
        prefix=spec.prefix,
        es_host=spec.es_host,
        es_port=spec.es_port,
    )
    return [create, load]


class OpenSearchLoadIndices(Task):
    def __init__(self, spec: OpenSearchLoadIndicesSpec, context: TaskContext) -> None:
        super().__init__(spec, context)
        self.spec: OpenSearchLoadIndicesSpec
        self._datasets = list(indices(self.spec.product))

    @report
    def run(self) -> Task:
        self.context.add_specs([s for dataset in self._datasets for s in index_specs(self.spec, dataset)])
        return self
