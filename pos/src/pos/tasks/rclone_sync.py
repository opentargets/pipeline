# Sync from GCS to AWS using rclone

from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report

from pos import rclone


class RcloneSyncSpec(Spec):
    """Configuration fields for the rclone sync task.

    source: the `gs://` or `s3://` URI of the directory to sync from
    destination: the `gs://` or `s3://` URI to sync to
    include: the rclone include list, relative to the package root
    """

    source: str
    destination: str
    include: str = 'config/aws_sync.txt'


class RcloneSync(Task):
    def __init__(self, spec: RcloneSyncSpec, context: TaskContext) -> None:
        super().__init__(spec, context)
        self.spec: RcloneSyncSpec
        self.context: TaskContext

    @report
    def run(self) -> Task:
        rclone.sync(self.spec.source, self.spec.destination, include_from=self.spec.include)
        return self
