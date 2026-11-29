# OpenSearch load task

from collections.abc import Generator
from itertools import chain
from pathlib import Path
from typing import Any

from loguru import logger
from opensearchpy import helpers
from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report
from otter.util.errors import OtterError

from pos.opensearch_indices import indices
from pos.services.opensearch import connect, refresh_interval


class OpenSearchLoadError(OtterError):
    """Base class for exceptions in this module."""


class OpenSearchLoadSpec(Spec):
    """Configuration fields for the create index OpenSearch task."""

    dataset: str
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
        self._index_name = index.prefixed(self.spec.prefix)
        self._document_id = index.document_id
        self._input_dir = index.input_dir
        self._mappings = index.mappings

    @report
    def run(self) -> Task:
        logger.debug(f'loading data into index {self._index_name}')
        json_files = self._get_json_files()
        if not json_files:
            raise OpenSearchLoadError(f'no .json files for dataset {self.spec.dataset} in {self._get_json_dir()}')
        opensearch = connect(self.spec.es_host, self.spec.es_port)
        failed = 0
        for success, info in helpers.parallel_bulk(
            opensearch,
            index=self._index_name,
            actions=chain.from_iterable(self._generate_data(f) for f in json_files),
            thread_count=4,
            chunk_size=2000,
            queue_size=-1,
        ):
            if not success:
                failed += 1
                logger.error(f'Failed to index document into {self._index_name}: {info}')
        if failed:
            raise OpenSearchLoadError(f'{failed} documents failed to index into {self._index_name}')
        # create_index turned refresh off for the load
        interval = refresh_interval(self._mappings)
        opensearch.indices.put_settings(index=self._index_name, body={'index': {'refresh_interval': interval}})
        opensearch.indices.refresh(index=self._index_name)
        logger.info(f'index {self._index_name} loaded, refresh_interval {interval or "default"}')
        return self

    def _generate_data(self, json_file: str | Path) -> Generator[dict[str, Any]] | Generator[str]:
        with open(json_file) as rows:
            if self._document_id:
                logger.info(f'Using {self._document_id} as the document id')
                for row in rows:
                    yield {'_source': row, '_id': self._document_id}
            else:
                yield from rows

    def _get_json_dir(self) -> Path:
        return Path(f'{self.context.config.work_path}/{self.spec.json_parent}/{self._input_dir}')

    def _get_json_files(self) -> list[Path]:
        return sorted(self._get_json_dir().glob('*.json'))
