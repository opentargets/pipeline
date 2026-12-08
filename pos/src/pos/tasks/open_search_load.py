"""Load one OpenSearch index (`pos.opensearch_load.load_index`) from its folder of the synced release data."""

from pathlib import Path

from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report

from pos.opensearch_indices import indices
from pos.opensearch_load import OpenSearchLoadError, load_index
from pos.services.opensearch import connect


class OpenSearchLoadSpec(Spec):
    """Configuration fields for the OpenSearch load task."""

    dataset: str
    """An index, by dataset (`pos.opensearch_indices.indices`)."""
    json_parent: str
    prefix: str
    es_host: str = 'localhost'
    es_port: int = 9200


class OpenSearchLoad(Task):
    def __init__(self, spec: OpenSearchLoadSpec, context: TaskContext) -> None:
        super().__init__(spec, context)
        self.spec: OpenSearchLoadSpec
        index = indices().get(self.spec.dataset)
        if index is None:
            raise OpenSearchLoadError(f'{self.spec.dataset} is not an OpenSearch index')
        self._index = index

    @report
    def run(self) -> Task:
        folder = self._json_dir()
        files = sorted(folder.glob('*.json'))
        if not files:
            raise OpenSearchLoadError(f'no .json files for dataset {self.spec.dataset} in {folder}')
        load_index(connect(self.spec.es_host, self.spec.es_port), self._index, self.spec.prefix, files)
        return self

    def _json_dir(self) -> Path:
        return Path(f'{self.context.config.work_path}/{self.spec.json_parent}/{self._index.input_dir}')
