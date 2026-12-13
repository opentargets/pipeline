# Sync a directory to a bucket with rclone: the destination ends up holding what the source holds

from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report

from pos import rclone


class RcloneSyncSpec(Spec):
    """Configuration fields for the rclone sync task.

    source: the `gs://` or `s3://` URI of the directory to sync from
    destination: the `gs://` or `s3://` URI to sync to
    include: an rclone include list, relative to the package root: only the files it lists are synced
    exclude: directories, relative to `source`, to leave out when there is no `include`
    max_delete: fail after deleting this many files at the destination
    """

    source: str
    destination: str
    include: str | None = None
    exclude: list[str] = []
    max_delete: int | None = None


class RcloneSync(Task):
    def __init__(self, spec: RcloneSyncSpec, context: TaskContext) -> None:
        super().__init__(spec, context)
        self.spec: RcloneSyncSpec
        self.context: TaskContext

    @report
    def run(self) -> Task:
        rclone.sync(
            self.spec.source,
            self.spec.destination,
            transfers=self.context.config.pool_size,
            include_from=self.spec.include,
            exclude=self.spec.exclude,
            max_delete=self.spec.max_delete,
        )
        return self
