"""Setup of the staging DAGs: what a run prepares before its steps.

A setup entry either copies a file into the `bin/` folder of the run (`SetupCopy`), or
builds a container image from a folder of the repository at a fixed ref (`SetupBuild`).
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, model_validator

COMMIT = re.compile(r'[0-9a-f]{40}')
"""A full commit SHA: Cloud Build fetches a commit only by its full SHA."""
MIN_SHA_TAG = 7
"""The shortest commit SHA prefix an image tag may be: shorter ones are shared by commits."""
MEMBER_FOLDER = re.compile(r'pep/pipelines/([a-z][a-z0-9_]*)(/.*)?')
"""The folder of a pep member, or a folder inside it, whose image is named after the member."""
RELEASE_TAG = re.compile(r'[a-z0-9][a-z0-9-]*@v[0-9][0-9A-Za-z.]*')
"""A release tag of the repository, such as `pep-ukb-ppp@v2026.12.10` or `pts@v27.3.0rc10`."""
ARTIFACT_REGISTRY_IMAGE = re.compile(
    r'[a-z0-9-]+-docker\.pkg\.dev/[a-z][a-z0-9-]*[a-z0-9]/[a-z][a-z0-9-]*'
    r'(/[a-z0-9]+([._-][a-z0-9]+)*)+:(?!latest$)[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}'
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
        """The copy, if its source is an http(s) URL."""
        if not re.fullmatch(r'https?://\S+', self.source):
            raise ValueError(f'the setup source is not an http(s) URL: {self.source!r}')
        return self

    @property
    def file_name(self) -> str:
        """The name of the file in `bin/`."""
        return self.to.rsplit('/', 1)[-1]


class ImageBuild(BaseModel):
    """A container image built from the Dockerfile of a repository folder, at a fixed ref.

    The ref is a full commit SHA or a release tag, so it cannot move, and the image names it:
    `<package>:<version>` for a release, a prefix of the SHA for a commit, and the member's
    name for a pep member's folder. An image already in the registry is therefore the image of
    that ref, and the build is skipped. The build context is the
    folder alone.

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
    """The full commit SHA or the release tag of the repository to build, e.g. `pep-ukb-ppp@v2026.12.10`."""
    folder: str
    """The folder of the repository holding the Dockerfile, the build context."""
    image: str
    """The image to push, with its tag, e.g. `europe-west1-docker.pkg.dev/<project>/pep/pep-ukb-ppp:2026.12.10`."""

    @model_validator(mode='after')
    def _validate(self) -> Self:
        """The build, if its ref cannot move, its folder is inside the repository and its image is tagged."""
        if not (COMMIT.fullmatch(self.ref) or RELEASE_TAG.fullmatch(self.ref)):
            raise ValueError(
                f'ref {self.ref!r} is not a full commit SHA or a release tag: a branch moves, so its image goes stale'
            )
        parts = self.folder.split('/')
        if PurePosixPath(self.folder).is_absolute() or any(part in {'', '.', '..'} for part in parts):
            raise ValueError(f'folder {self.folder!r} is not a relative folder of the repository')
        if '@' in self.image.rsplit(':', 1)[-1]:
            raise ValueError(f'image {self.image!r} has a tag with @, which a docker tag cannot hold: use the version')
        if not ARTIFACT_REGISTRY_IMAGE.fullmatch(self.image):
            raise ValueError(f'image {self.image!r} is not an Artifact Registry image with a tag other than latest')
        self._check_image_names_ref()
        return self

    def _check_image_names_ref(self) -> None:
        """Check the image names the ref it is built from, so a reused image is the image of this ref.

        1. A release ref `<package>@v<version>`: the image is `<package>:<version>`.
        2. A commit ref: the image tag is a prefix of the SHA, at least `MIN_SHA_TAG` long.
        3. A pep member folder `pep/pipelines/<member>`, or one inside it: the image is `pep-<member in kebab case>`.
        """
        tag = self.image.rsplit(':', 1)[-1]
        package, _, version = self.ref.partition('@v')
        if COMMIT.fullmatch(self.ref):
            if len(tag) < MIN_SHA_TAG or not self.ref.startswith(tag):
                raise ValueError(
                    f'image tag {tag!r} is not a prefix of commit {self.ref}, {MIN_SHA_TAG} characters or more'
                )
        elif (self.name, tag) != (package, version):
            raise ValueError(f'image {self.name}:{tag} does not name ref {self.ref!r}: use {package}:{version}')
        if (member := MEMBER_FOLDER.fullmatch(self.folder)) and self.name != f'pep-{member[1].replace("_", "-")}':
            raise ValueError(f'image {self.name!r} is not the image of member folder {self.folder!r}')

    @property
    def revision(self) -> str:
        """The revision Cloud Build fetches: the commit SHA, or the tag as `refs/tags/<tag>`.

        >>> ImageBuild(
        ...     ref='pts@v27.3.0rc10',
        ...     folder='pts',
        ...     image='europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pts:27.3.0rc10',
        ... ).revision
        'refs/tags/pts@v27.3.0rc10'
        """
        return self.ref if COMMIT.fullmatch(self.ref) else f'refs/tags/{self.ref}'

    @property
    def name(self) -> str:
        """The name of the image, without its registry path and tag.

        >>> ImageBuild(
        ...     ref='pep-ukb-ppp@v2026.12.10',
        ...     folder='pep/pipelines/ukb_ppp',
        ...     image='europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:2026.12.10',
        ... ).name
        'pep-ukb-ppp'
        """
        return self.image.rsplit(':', 1)[0].rsplit('/', 1)[-1]


class SetupBuild(BaseModel):
    """A setup entry that builds a container image before the steps, unless the image exists.

    Examples:
        >>> SetupBuild.model_validate({'build': {
        ...     'ref': '3f9c2a1d8e7b6c5a4f3e2d1c0b9a8f7e6d5c4b3a',
        ...     'folder': 'pep/pipelines/ukb_ppp',
        ...     'image': 'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:3f9c2a1',
        ... }}).build.name
        'pep-ukb-ppp'
    """

    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

    build: ImageBuild
    """The image to build."""


def setup_kind(entry: Any) -> str:
    """The kind of a setup entry, `build` or `copy`, so validation reports the errors of that kind only.

    >>> setup_kind({'build': {}}), setup_kind({'from': 'https://example.com/cli.py', 'to': 'gs://b/bin/cli.py'})
    ('build', 'copy')
    """
    return 'build' if isinstance(entry, SetupBuild) or (isinstance(entry, dict) and 'build' in entry) else 'copy'


SetupEntry = Annotated[
    Annotated[SetupCopy, Tag('copy')] | Annotated[SetupBuild, Tag('build')], Discriminator(setup_kind)
]
"""A setup entry: a file copy, or an image build."""
