"""Fetch the public studies of the PEG Data Registry (PEGASUS) with their PEG lists and matrices."""

import json
from typing import Self

from loguru import logger
from otter.manifest.model import Artifact
from otter.storage.synchronous.handle import StorageHandle
from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report

FILE_TYPES = ('peg_list', 'peg_matrix')
"""The study files fetched, saved as `<accession>/<file type>.tsv`."""


class PegasusSpec(Spec):
    """Configuration for the PEGASUS fetch task.

    Custom fields:
        - api_url (str): base URL of the PEG Data Registry API.
        - destination (str): folder for `studies.jsonl` and one subfolder per study.
    """

    api_url: str
    destination: str


class Pegasus(Task):
    """Fetch the public PEGASUS studies, one JSON line each, and their PEG list and matrix files."""

    def __init__(self, spec: PegasusSpec, context: TaskContext) -> None:
        super().__init__(spec, context)
        self.spec: PegasusSpec

    def _handle(self, location: str) -> StorageHandle:
        return StorageHandle(location, self.context.config)

    @report
    def run(self) -> Self:
        """Run the PEGASUS fetch task."""
        api_url = self.spec.api_url.rstrip('/')
        destination = self.spec.destination.rstrip('/')
        studies_url = f'{api_url}/api/peg/public/studies'
        text, _ = self._handle(studies_url).read_text()
        studies = json.loads(text)
        logger.info(f'{len(studies)} public studies at {studies_url}')

        sources = [studies_url]
        for study in studies:
            accession = study['accession_id']
            files = {f['file_type']: f['download_url'] for f in study.get('files', [])}
            for file_type in FILE_TYPES:
                if file_type not in files:
                    logger.warning(f'study {accession} has no {file_type}')
                    continue
                url = f'{api_url}{files[file_type]}'
                data, _ = self._handle(url).read()
                self._handle(f'{destination}/{accession}/{file_type}.tsv').write(data)
                sources.append(url)

        d = self._handle(f'{destination}/studies.jsonl')
        d.write_text(''.join(json.dumps(study) + '\n' for study in studies))
        self.artifacts = [Artifact(source=sources, destination=d.absolute)]
        logger.info(f'saved {len(studies)} studies to {destination}')
        return self
