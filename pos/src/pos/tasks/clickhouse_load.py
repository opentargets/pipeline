"""Load one served view: its parquet in `view/<dataset_name>` into ClickHouse, then its table and dictionaries."""

from pathlib import Path

from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report

from pos.clickhouse_ddl import input_dir, served_views
from pos.clickhouse_serving import ClickhouseLoadError, load_view
from pos.services.clickhouse import connect


class ClickhouseLoadSpec(Spec):
    """Configuration fields for the Load Clickhouse task."""

    dataset: str
    """A served view."""
    clickhouse_host: str = 'localhost'
    clickhouse_username: str = 'default'
    clickhouse_password: str = ''
    clickhouse_database: str = 'ot'
    clickhouse_port: int = 8123
    data_dir_parent: str
    product: str


class ClickhouseLoad(Task):
    """Load a served view (`pos.clickhouse_serving.load_view`) from its folder of the synced release data."""

    def __init__(self, spec: ClickhouseLoadSpec, context: TaskContext) -> None:
        super().__init__(spec, context)
        self.spec: ClickhouseLoadSpec
        try:
            self._model = served_views()[self.spec.dataset]
        except (KeyError, ValueError) as e:
            raise ClickhouseLoadError(f'unable to load config for {self.spec.dataset}: {e}') from e
        if self.spec.product not in self._model.products:
            raise ClickhouseLoadError(f'{self.spec.dataset}: is not served for {self.spec.product}')

    @report
    def run(self) -> Task:
        folder = Path(self.context.config.work_path) / self.spec.data_dir_parent / input_dir(self._model)
        files = sorted(folder.glob('*.parquet'))
        if not files:
            raise ClickhouseLoadError(f'no parquet files for dataset {self.spec.dataset} in {folder}/*.parquet')
        client = connect(
            host=self.spec.clickhouse_host,
            port=self.spec.clickhouse_port,
            username=self.spec.clickhouse_username,
            password=self.spec.clickhouse_password,
            database=self.spec.clickhouse_database,
        )
        load_view(client, self._model, files)
        return self
