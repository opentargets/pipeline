"""The release metadata document, next to the Croissant descriptor it is meant to replace."""

from datetime import date
from pathlib import Path

from loguru import logger
from otter.manifest.model import Artifact
from otter.storage.synchronous.handle import StorageHandle
from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report
from otter.util.errors import ScratchpadError

from pos.metadata.document import Release, build, write
from pos.run import parse_release_uri, scratch_enabled


class OtMetadataSpec(Spec):
    """Configuration fields for the OT metadata task.

    The release (product, version, addresses) comes from the run. This task has the following custom fields:
        - dataset_path (Path): The folder holding the release's dataset folders, relative to `work_path`.
        - output (str): Path (relative to `work_path` and `release_uri`) to store the metadata at.
        - prepared_data_parent (Path): The parent path where the prepared data \
          is stored. This is the path where OpenSearch will load from.
    """

    dataset_path: Path
    output: str
    prepared_data_parent: Path


class OtMetadata(Task):
    def __init__(self, spec: OtMetadataSpec, context: TaskContext) -> None:
        super().__init__(spec, context)
        self.spec: OtMetadataSpec
        self.local_path: Path = self.context.config.work_path / self.spec.output
        self.prepared_data_path: Path = (
            self.context.config.work_path / self.spec.prepared_data_parent / 'metadata' / self.spec.output
        )
        self.remote_uri: str | None = None
        if context.config.release_uri:
            self.remote_uri = f'{context.config.release_uri}/{self.spec.output}'

    @report
    def run(self) -> Task:
        # the run's own release_uri: config.release_uri is the scratch location in scratch mode
        data_source = self.context.scratchpad.sentinel_dict.get('data_source')
        if not data_source:
            raise ScratchpadError('"data_source" not found in the scratchpad')
        release = Release.of_run(parse_release_uri(data_source), scratch_enabled(), date.today())
        logger.debug(f'generating metadata for {release}')
        metadata = build(release, self.context.config.work_path / self.spec.dataset_path)

        write(metadata, self.local_path)
        write(metadata, self.prepared_data_path, ndjson=True)
        if self.remote_uri:
            logger.info(f'uploading {self.local_path} to {self.remote_uri}')
            StorageHandle(self.local_path).copy_to(StorageHandle(self.remote_uri))

        self.artifacts = [Artifact(source=release.gcp_address, destination=self.remote_uri or str(self.local_path))]
        return self
