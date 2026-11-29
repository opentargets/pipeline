"""Generate one `clickhouse_load` per served view of the product: the models declare them (`pos.clickhouse_ddl`)."""

from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report

from pos.clickhouse_ddl import served_views
from pos.tasks.clickhouse_load import ClickhouseLoadSpec


class ClickhouseLoadViewsSpec(Spec):
    """Configuration fields for the load served views task: those of `clickhouse_load` but `dataset`."""

    clickhouse_host: str = 'localhost'
    clickhouse_username: str = 'default'
    clickhouse_password: str = ''
    clickhouse_database: str = 'ot'
    clickhouse_port: int = 8123
    data_dir_parent: str
    product: str


def load_spec(spec: ClickhouseLoadViewsSpec, dataset: str) -> ClickhouseLoadSpec:
    """The `clickhouse_load` of one served view."""
    fields = spec.model_dump(include=set(ClickhouseLoadSpec.model_fields) - {'name', 'requires', 'dataset'})
    return ClickhouseLoadSpec(name=f'clickhouse_load clickhouse load {dataset}', dataset=dataset, **fields)


class ClickhouseLoadViews(Task):
    def __init__(self, spec: ClickhouseLoadViewsSpec, context: TaskContext) -> None:
        super().__init__(spec, context)
        self.spec: ClickhouseLoadViewsSpec
        self._loads = list(served_views(self.spec.product))

    @report
    def run(self) -> Task:
        self.context.add_specs([load_spec(self.spec, name) for name in self._loads])
        return self
