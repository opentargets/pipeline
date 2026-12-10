"""Setup of the staging DAGs: what a run prepares before its steps.

A setup entry either copies a file into the `bin/` folder of the run (`SetupCopy`), or
builds a container image from a folder of the repository at a fixed ref (`SetupBuild`).
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

COMMIT_OR_RELEASE_TAG = re.compile(r'[0-9a-f]{7,40}|[a-z0-9][a-z0-9-]*@v[0-9][0-9A-Za-z.]*')
"""A commit SHA, or a release tag of the repository such as `pep-ukb-ppp@v2026.12.10` or `pts@v27.3.0rc10`."""
ARTIFACT_REGISTRY_IMAGE = re.compile(
    r'[a-z0-9-]+-docker\.pkg\.dev/[a-z0-9-]+/[a-z0-9_-]+/[a-z0-9._/-]+:(?!latest$)[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}'
)
"""An image `<region>-docker.pkg.dev/<project>/<repository>/<image>:<tag>`, tagged other than latest."""


class SetupCopy(BaseModel):
    """A file copied from a URL into the `bin/` folder of a run, before the steps.

    Examples of such files are a cluster init action, or the main python file of a
    Dataproc job.

    Examples:
        >>> from pydantic import ValidationError
        >>> copy = SetupCopy.model_validate({
        ...     'from': 'https://raw.githubusercontent.com/opentargets/gentropy/v4.0.0-dev.1/src/gentropy/cli.py',
        ...     'to': 'gs://gwas_catalog_top_hits/prod/20261026T153052/bin/cli.py',
        ... })
        >>> copy.file_name
        'cli.py'

        The source is an http(s) URL:

        >>> try:
        ...     SetupCopy.model_validate({'from': 'gs://bucket/cli.py', 'to': 'gs://bucket/prod/20261026T153052/bin/cli.py'})
        ... except ValidationError as e:
        ...     print(e.errors()[0]['msg'])
        Value error, the setup source is not an http(s) URL: 'gs://bucket/cli.py'
    """

    model_config = ConfigDict(extra='forbid', populate_by_name=True)

    source: str = Field(alias='from')
    """The URL of the file."""
    to: str
    """The destination, a file of the `bin/` folder of the run."""

    @model_validator(mode='after')
    def _validate(self) -> Self:
        if not re.fullmatch(r'https?://\S+', self.source):
            raise ValueError(f'the setup source is not an http(s) URL: {self.source!r}')
        return self

    @property
    def file_name(self) -> str:
        """The name of the file in `bin/`."""
        return self.to.rsplit('/', 1)[-1]


class ImageBuild(BaseModel):
    """A container image built from the Dockerfile of a repository folder, at a fixed ref.

    The ref is a commit or a release tag, so an image already in the registry is the image
    of that ref, and the build is skipped.

    Examples:
        >>> build = ImageBuild(
        ...     ref='pep-ukb-ppp@v2026.12.10',
        ...     folder='pep/pipelines/ukb_ppp',
        ...     image='europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:2026.12.10',
        ... )
        >>> build.folder
        'pep/pipelines/ukb_ppp'
    """

    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

    ref: str
    """The commit SHA or release tag of the repository to build, e.g. `3f9c2a1`."""
    folder: str
    """The folder of the repository holding the Dockerfile, the build context."""
    image: str
    """The image to push, with its tag, e.g. `europe-west1-docker.pkg.dev/<project>/pep/pep-ukb-ppp:3f9c2a1`."""

    @model_validator(mode='after')
    def _validate(self) -> Self:
        if not COMMIT_OR_RELEASE_TAG.fullmatch(self.ref):
            raise ValueError(
                f'ref {self.ref!r} is not a commit SHA or a release tag: a branch moves, so its image would go stale'
            )
        path = PurePosixPath(self.folder)
        if not self.folder or path.is_absolute() or '..' in path.parts:
            raise ValueError(f'folder {self.folder!r} is not a relative folder of the repository')
        if not ARTIFACT_REGISTRY_IMAGE.fullmatch(self.image):
            raise ValueError(f'image {self.image!r} is not an Artifact Registry image with a tag other than latest')
        return self

    @property
    def name(self) -> str:
        """The name of the image, without its registry path and tag, e.g. `pep-ukb-ppp`."""
        return self.image.rsplit(':', 1)[0].rsplit('/', 1)[-1]


class SetupBuild(BaseModel):
    """A setup entry that builds a container image before the steps, unless the image exists.

    Examples:
        >>> SetupBuild.model_validate({'build': {
        ...     'ref': '3f9c2a1',
        ...     'folder': 'pep/pipelines/ukb_ppp',
        ...     'image': 'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:3f9c2a1',
        ... }}).build.name
        'pep-ukb-ppp'
    """

    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

    build: ImageBuild
    """The image to build."""
