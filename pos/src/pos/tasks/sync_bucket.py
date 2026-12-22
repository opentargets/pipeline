# Sync bucket

from loguru import logger
from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report
from otter.util.fs import check_dir
from pydantic import field_validator

from pos import rclone


class SyncBucketSpec(Spec):
    """Configuration fields for the sync bucket task, which copies a run's folder into the work dir.

    This task has the following custom configuration fields:
        - source (str): The `gs://` URL of the directory to copy.
        - destination (str): The path, relative to `work_path`, to download the
            outputs to; a bucket is refused (publishing is `rclone_sync`).
        - exclude (list[str]): Directories, relative to `source`, to leave out.
    """

    source: str
    destination: str
    exclude: list[str] = []

    @field_validator('destination')
    @classmethod
    def _local(cls, destination: str) -> str:
        if destination.startswith(tuple(rclone.REMOTES)):
            raise ValueError(f'sync_bucket copies into the work dir, not to {destination}: use rclone_sync')
        return destination


class SyncBucket(Task):
    def __init__(self, spec: SyncBucketSpec, context: TaskContext) -> None:
        super().__init__(spec, context)
        self.spec: SyncBucketSpec
        self.context: TaskContext

    @report
    def run(self) -> Task:
        destination_folder = self.context.config.work_path.joinpath(self.spec.destination)
        check_dir(destination_folder)
        logger.debug(f'copying {self.spec.source} to {destination_folder}')
        # copy, never sync: nothing is deleted at the destination
        rclone.copy(
            self.spec.source, destination_folder, transfers=self.context.config.pool_size, exclude=self.spec.exclude
        )
        return self
